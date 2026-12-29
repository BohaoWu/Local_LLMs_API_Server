"""导入 hf: 和 local: 条目。

- 共享盘（LOCAL_MODELS_DIR）上的 GGUF：Ollama 直接读共享盘上的文件，不复制到本地盘（见 share_blobs.py）。
- HF 权重（hf: 条目，或共享盘上只有 safetensors / pytorch_model*.bin 的目录）：用 llama.cpp 转成 GGUF 再 ollama create，
  转换结果和导入后的模型都在本地盘，所以只在 ALLOW_LOCAL_MODELS=1 时才做。
  Ollama 0.34 起直接导入 safetensors 会生成 MLX 格式，Linux 上无法加载，所以必须先转 GGUF。
"""
import hashlib
import json
import logging
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from model_config import ModelConfig

from . import share_blobs
from .config_sync import _api
from .share_blobs import LOCAL_MODELS_DIR

log = logging.getLogger(__name__)

HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
HF_TOKEN = os.environ.get("HF_TOKEN", "")
HF_IMPORT_DIR = Path(os.environ.get("HF_IMPORT_DIR", "/root/.ollama/hf-import"))
CONVERT_PYTHON = os.environ.get("CONVERT_PYTHON", "/opt/convert-venv/bin/python")
CONVERT_SCRIPT = os.environ.get("CONVERT_SCRIPT", "/opt/llama.cpp/convert_hf_to_gguf.py")
# GGUF 精度，f16 与原始精度基本无损；可选 f32 / bf16 / q8_0 等，见 convert_hf_to_gguf.py --outtype
GGUF_OUTTYPE = os.environ.get("GGUF_OUTTYPE", "f16")
# 为 1 时才允许把模型下载、转换到本地盘（Ollama 官方库、hf: 条目、只有 HF 权重的 local: 条目）
ALLOW_LOCAL_MODELS = os.environ.get("ALLOW_LOCAL_MODELS") == "1"

# llama.cpp 脚本的扩展，支持 OPT
CONVERT_EXTRA_SCRIPT = str(Path(__file__).resolve().parent / "convert_extra.py")

# 除权重外导入所需的文件：配置、tokenizer（老仓库只有 vocab.txt 或 vocab.json + merges.txt）
CONFIG_SUFFIXES = (".json", ".model")
CONFIG_NAMES = ("vocab.txt", "merges.txt")
# 其他框架的权重索引
IGNORED_SUFFIXES = (".msgpack.index.json", ".h5.index.json")
_BIN_WEIGHTS = re.compile(r"pytorch_model[^/]*\.bin")
# 共享盘上每个模型目录里的清单，记录各文件的大小和 sha256
MANIFEST_NAME = ".lab-data-manifest.json"
# 分片的 GGUF：<前缀>-00001-of-00003.gguf
_SPLIT = re.compile(r"^(.*)-(\d{5})-of-(\d{5})\.gguf$")
RETRIES = 3
CHUNK_SIZE = 1 << 20


def _request(url: str, headers: dict[str, str] | None = None) -> urllib.request.Request:
    headers = dict(headers or {})
    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"
    return urllib.request.Request(url, headers=headers)


def _list_files(repo: str, rev: str) -> list[str]:
    url = f"{HF_ENDPOINT}/api/models/{repo}/revision/{urllib.parse.quote(rev, safe='')}"
    with urllib.request.urlopen(_request(url), timeout=30) as resp:
        siblings = json.load(resp).get("siblings", [])
    names = [s["rfilename"] for s in siblings if s.get("rfilename")]
    # 优先用 safetensors，没有时才用旧式的 pytorch_model*.bin
    weights = [n for n in names if n.endswith(".safetensors")] or [n for n in names if _BIN_WEIGHTS.fullmatch(n)]
    configs = [
        n for n in names
        if (n.endswith(CONFIG_SUFFIXES) or n in CONFIG_NAMES) and not n.endswith(IGNORED_SUFFIXES)
    ]
    return weights + configs


def _download(url: str, dest: Path) -> None:
    """断点续传下载：已有部分文件时从末尾接着下，中断后下一轮继续。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, RETRIES + 1):
        offset = dest.stat().st_size if dest.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with urllib.request.urlopen(_request(url, headers), timeout=60) as resp:
                # 服务器不支持 Range 时返回 200，需要从头写
                mode = "ab" if resp.status == 206 else "wb"
                with open(dest, mode) as f:
                    shutil.copyfileobj(resp, f, CHUNK_SIZE)
            return
        except urllib.error.HTTPError as e:
            if e.code == 416 and offset:  # 已下载完整
                return
            if attempt == RETRIES or e.code < 500:
                raise
        except (urllib.error.URLError, OSError):
            if attempt == RETRIES:
                raise
        log.warning("下载中断，%ds 后重试（%d/%d）：%s", attempt * 2, attempt, RETRIES, dest.name)
        time.sleep(attempt * 2)


def download_repo(repo: str, rev: str, dest: Path) -> bool:
    """下载仓库的权重（safetensors 或 pytorch_model*.bin）、配置和 tokenizer 到 dest（支持断点续传）。微调模块也用它下载基座。"""
    try:
        files = _list_files(repo, rev)
    except (urllib.error.URLError, OSError, ValueError) as e:
        log.error("获取文件列表失败：%s@%s（%s）", repo, rev, e)
        return False
    if not any(f.endswith((".safetensors", ".bin")) for f in files):
        log.error("%s@%s 中没有 safetensors 或 pytorch_model*.bin 权重，无法导入", repo, rev)
        return False

    rev_enc = urllib.parse.quote(rev, safe="")
    for f in files:
        log.info("下载 %s/%s", repo, f)
        try:
            _download(f"{HF_ENDPOINT}/{repo}/resolve/{rev_enc}/{f}", dest / f)
        except (urllib.error.URLError, OSError) as e:
            log.error("下载失败：%s/%s（%s）", repo, f, e)
            return False
    return True


def _prefetch(files: list[Path], stop: threading.Event) -> None:
    """按转换顺序把权重读进页缓存，供转换进程从缓存读取。

    共享盘（CIFS）单连接约 275MB/s，转换脚本边读边算只能跑到约 180MB/s；后台连续预读让读盘和计算重叠，
    整体接近网络上限（实测 16GB：90s -> 57s）。文件读完后保持打开到转换结束：这个共享盘关闭文件后页缓存即失效。
    """
    handles = []
    try:
        for p in files:
            f = open(p, "rb")
            handles.append(f)
            while not stop.is_set() and f.read(16 << 20):
                pass
            if stop.is_set():
                break
        stop.wait()
    except OSError as e:
        log.warning("预读失败（不影响转换，只是变慢）：%s", e)
    finally:
        for f in handles:
            f.close()


def _converter(src: Path) -> str:
    """按 config.json 中的架构选择转换脚本。"""
    try:
        archs = json.loads((src / "config.json").read_text()).get("architectures") or []
    except (OSError, ValueError):
        archs = []
    return CONVERT_EXTRA_SCRIPT if "OPTForCausalLM" in archs else CONVERT_SCRIPT


def _convert(src: Path, gguf: Path) -> bool:
    """把 HF 权重目录 src 转换为 gguf（只读 src，可直接用只读的共享目录）。"""
    log.info("转换为 GGUF（%s）：%s", GGUF_OUTTYPE, gguf.name)
    gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp = gguf.with_suffix(".gguf.part")
    cmd = [CONVERT_PYTHON, _converter(src), str(src), "--outtype", GGUF_OUTTYPE, "--outfile", str(tmp)]
    stop = threading.Event()
    if src.resolve().is_relative_to(LOCAL_MODELS_DIR.resolve()):
        # 与转换脚本相同的顺序（按文件名排序）；只有一种格式时脚本只读那一种
        weights = sorted(src.glob("*.safetensors")) or sorted(src.glob("pytorch_model*.bin"))
        threading.Thread(target=_prefetch, args=(weights, stop), daemon=True).start()
    try:
        returncode = subprocess.run(cmd).returncode
    finally:
        stop.set()
    if returncode != 0:
        log.error("GGUF 转换失败：%s", src)
        tmp.unlink(missing_ok=True)
        return False
    tmp.rename(gguf)
    return True


def _download_and_convert(repo: str, rev: str, workdir: Path, gguf: Path) -> bool:
    """下载仓库到 workdir 并转换为 gguf，成功后删除 workdir。"""
    if not download_repo(repo, rev, workdir):
        return False
    if not _convert(workdir, gguf):
        return False
    # 转换完成后原始权重不再需要，先删掉腾出磁盘
    shutil.rmtree(workdir, ignore_errors=True)
    return True


def import_hf(entry: str, name: str) -> bool:
    """entry 形如 hf:<repo>[@<revision>]，name 为导入后的本地模型名。"""
    repo, _, rev = entry.removeprefix("hf:").partition("@")
    rev = rev or "main"
    base = name.rsplit(":", 1)[0]
    workdir = HF_IMPORT_DIR / base
    gguf = HF_IMPORT_DIR / f"{base}.{GGUF_OUTTYPE}.gguf"

    # GGUF 已转好（如上次导入失败）就不用重新下载和转换
    if not gguf.is_file() and not _download_and_convert(repo, rev, workdir, gguf):
        return False
    if not _create(name, gguf):
        return False
    gguf.unlink(missing_ok=True)
    return True


def _create(name: str, gguf: Path) -> bool:
    """用 gguf 文件 ollama create 出模型 name，并追加模型配置文件（见 model_config.py）中的设置。"""
    base = name.rsplit(":", 1)[0]
    HF_IMPORT_DIR.mkdir(parents=True, exist_ok=True)
    modelfile = HF_IMPORT_DIR / f"{base}.Modelfile"
    content = f"FROM {gguf}\n"
    try:
        config = ModelConfig.load(name)
    except (OSError, ValueError) as e:
        log.error("%s 的配置文件有误，暂不导入：%s", name, e)
        return False
    if config is not None:
        content += config.modelfile
    modelfile.write_text(content)

    log.info("导入 %s", name)
    ok = subprocess.run(["ollama", "create", name, "-f", str(modelfile)]).returncode == 0
    modelfile.unlink(missing_ok=True)
    return ok


def has_weights(d: Path) -> bool:
    """d 中是否有完整模型的 HF 权重：safetensors，或旧式的 pytorch_model*.bin（转换和训练都支持）。"""
    return any(d.glob("*.safetensors")) or any(d.glob("pytorch_model*.bin"))


def local_pending(entry: str) -> str | None:
    """local: 条目还不能导入时返回原因，可以导入返回 None。

    允许先把条目写进 config.yaml、再往共享盘上下载：共享盘的下载工具（lab-data-manager）完成后才会写
    .lab-data-manifest.json，这里核对其中每个文件的大小，避免导入下载或复制到一半的模型。
    """
    src = LOCAL_MODELS_DIR / entry.removeprefix("local:").strip("/")
    try:
        if not src.exists():
            return f"共享盘上还没有 {src}"
        manifest = src / MANIFEST_NAME
        if not src.is_dir() or not manifest.is_file():
            return None  # 单个 .gguf 或没有清单的目录：无从核对，按原来的方式导入
        for f in json.loads(manifest.read_text())["files"]:
            path = src / f["path"]
            if not path.is_file() or path.stat().st_size != f["size"]:
                return f"{src} 不完整：{f['path']} 缺失或大小与清单不符"
    except (OSError, ValueError, KeyError, TypeError) as e:
        return f"无法读取 {src}（{e}）"
    return None


def _local_src(entry: str) -> Path:
    return (LOCAL_MODELS_DIR / entry.removeprefix("local:").strip("/")).resolve()


def needs_local_disk(entry: str) -> bool:
    """导入这个条目是否要往本地盘放模型：Ollama 官方库、hf: 条目，以及共享盘上没有 GGUF、只有 HF 权重的 local: 条目。"""
    if not entry.startswith("local:"):
        return True
    src = _local_src(entry)
    try:
        return src.is_dir() and not any(src.rglob("*.gguf")) and has_weights(src)
    except OSError:
        return False


def _gguf_files(src: Path) -> list[Path]:
    """要导入的 GGUF：一个模型文件（或它的全部分片），加上可选的视觉投影文件（文件名含 mmproj）。

    src 为目录时在其中（含子目录）查找，目录里只能有一个模型；src 为 .gguf 文件时只在它所在的目录找分片和 mmproj。
    """
    folder = src.parent if src.is_file() else src
    found = sorted(p for p in folder.rglob("*.gguf") if p.is_file())
    projectors = [p for p in found if "mmproj" in p.name.lower()]
    groups: dict[str, list[Path]] = {}
    for p in found:
        if p not in projectors:
            m = _SPLIT.match(p.name)
            groups.setdefault(f"{p.parent / m[1]}-of-{m[3]}" if m else str(p), []).append(p)
    if src.is_file():
        groups = {k: v for k, v in groups.items() if src in v}
    if len(groups) != 1:
        names = "、".join(str(Path(k).relative_to(folder)) for k in sorted(groups)) or "无"
        raise ValueError(f"{src} 中应只有一个模型 GGUF（分片算一个），实际：{names}。请在条目中写到具体文件")
    model = next(iter(groups.values()))
    if (m := _SPLIT.match(model[0].name)) and len(model) != int(m[3]):
        raise ValueError(f"{model[0].parent} 中 {m[1]} 的分片不全：应有 {int(m[3])} 个，只有 {len(model)} 个")
    if len(projectors) > 1:
        raise ValueError(f"{folder} 中有多个视觉投影文件（mmproj），只能留一个：{'、'.join(p.name for p in projectors)}")
    return model + projectors


def _recorded(src: Path) -> dict[Path, tuple[int, str]]:
    """src 所在模型目录的清单中记录的 {文件: (大小, sha256)}，没有清单时为空。"""
    root = LOCAL_MODELS_DIR.resolve()
    for d in (src, *src.parents):
        if (d / MANIFEST_NAME).is_file():
            files = json.loads((d / MANIFEST_NAME).read_text())["files"]
            return {d / f["path"]: (f["size"], f["sha256"]) for f in files}
        if d == root:
            break
    return {}


def _import_share_gguf(name: str, src: Path) -> bool:
    """把共享盘上的 GGUF 导入为 Ollama 模型 name：blobs 里只放指向共享盘的链接，不复制。"""
    try:
        files = _gguf_files(src)
        recorded = _recorded(src)
    except (OSError, ValueError, KeyError, TypeError) as e:
        log.error("无法导入 %s：%s", src, e)
        return False
    layers = {}
    for path in files:
        size, sha = recorded.get(path, (None, None))
        if size is not None and size != path.stat().st_size:
            log.error("%s 的大小与清单不符，暂不导入", path)
            return False
        if sha is None:
            log.info("清单里没有 %s，读一遍算 sha256（只需一次）", path)
            with open(path, "rb") as f:
                sha = hashlib.file_digest(f, "sha256").hexdigest()
        share_blobs.link(path, f"sha256:{sha}")
        layers[path.name] = f"sha256:{sha}"
    log.info("导入 %s：直接使用共享盘上的 %s，不复制到本地", name, "、".join(layers))
    try:
        with share_blobs.writable():
            _api("/api/create", {"model": name, "files": layers, "stream": False})
    except urllib.error.HTTPError as e:
        log.error("导入 %s 失败：%s", name, e.read().decode(errors="replace").strip() or e)
        return False
    except (OSError, ValueError) as e:
        log.error("导入 %s 失败：%s", name, e)
        return False
    return True


def import_local(entry: str, name: str) -> bool:
    """entry 形如 local:<组织>/<仓库>/<版本>[/<文件>.gguf]，指向 LOCAL_MODELS_DIR 下的目录或 .gguf 文件。

    有 GGUF 时直接使用共享盘上的文件（不复制）；只有 HF 权重（safetensors 或 pytorch_model*.bin）时先转成 GGUF，
    这会在本地盘上生成模型，只在 ALLOW_LOCAL_MODELS=1 时进行（调用方检查）。
    """
    root = LOCAL_MODELS_DIR.resolve()
    src = _local_src(entry)
    if not src.is_relative_to(root):
        log.error("%s 不在 %s 之下，已忽略", entry, LOCAL_MODELS_DIR)
        return False
    if not src.exists():
        log.error("找不到 %s（%s 是否已挂载？）", src, LOCAL_MODELS_DIR)
        return False

    if src.is_file():
        if src.suffix != ".gguf":
            log.error("%s 不是 .gguf 文件，无法导入", src)
            return False
        return _import_share_gguf(name, src)

    if (src / "adapter_config.json").is_file():
        log.error("%s 是 LoRA adapter，不是完整模型，无法单独导入", src)
        return False

    if any(src.rglob("*.gguf")):
        return _import_share_gguf(name, src)

    if has_weights(src):
        base = name.rsplit(":", 1)[0]
        gguf = HF_IMPORT_DIR / f"{base}.{GGUF_OUTTYPE}.gguf"
        if not gguf.is_file() and not _convert(src, gguf):
            return False
        if not _create(name, gguf):
            return False
        gguf.unlink(missing_ok=True)
        return True

    log.error("%s 中没有 .gguf、safetensors 或 pytorch_model*.bin 文件，无法导入", src)
    return False
