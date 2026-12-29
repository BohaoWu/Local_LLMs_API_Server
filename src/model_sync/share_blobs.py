"""让 Ollama 直接使用共享盘（LOCAL_MODELS_DIR）上的 GGUF，不往本地盘复制。

Ollama 按内容的 sha256 在 blobs 目录里找权重文件。这里在 blobs 目录放一个同名的符号链接，指向共享盘上的文件，
加载时 llama-server 直接读共享盘（约 275 MB/s，每次冷加载都从共享盘读）。

麻烦在 ollama create：它会更新每个用到的层文件的时间戳（manifest.touchLayer → os.Chtimes，会跟随符号链接），
共享盘只读，直接 create 会报 read-only file system。所以 create 期间（不到一秒）把这些链接临时指向本地的替身：
同样大小的稀疏文件，只写入 GGUF 文件头（几 MB），create 只读文件头；create 结束立即指回共享盘。
加载、ollama list / show 不改时间戳，不受影响。

替身期间如果有 llama-server 恰好打开这个文件，读到的权重全是 0。所以有 llama-server 刚启动、还可能在打开
共享盘上的文件时先不换（抛出 Busy，下一轮再试）；换回后如果发现有 llama-server 打开了替身，就结束它，
Ollama 下次请求时会重新加载。
"""
import logging
import os
import shutil
import signal
import struct
import tempfile
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)

# 实验室共享模型目录（只读），local: 条目相对于它
LOCAL_MODELS_DIR = Path(os.environ.get("LOCAL_MODELS_DIR", "/mnt/lab-data/models"))
BLOBS_DIR = Path(os.environ.get("OLLAMA_MODELS", "/root/.ollama/models")) / "blobs"
STUB_DIR = Path(os.environ.get("HF_IMPORT_DIR", "/root/.ollama/hf-import"))
# llama-server 启动后多久内可能还在打开模型文件（启动 CUDA 通常要 1~3 秒，这里留足余量）
START_GRACE = 60


class Busy(ValueError):
    """有 llama-server 正在加载共享盘上的模型，现在不能 create。"""


def blob_path(digest: str) -> Path:
    """sha256:<hex> -> blobs/sha256-<hex>"""
    return BLOBS_DIR / digest.replace(":", "-", 1)


def share_target(blob: Path) -> Path | None:
    """blob 是指向共享盘的符号链接时返回共享盘上的路径，否则返回 None。"""
    if not blob.is_symlink():
        return None
    target = Path(os.readlink(blob))
    return target if target.is_absolute() and target.is_relative_to(LOCAL_MODELS_DIR.resolve()) else None


def _point(blob: Path, target: Path) -> None:
    """原子地把 blob 换成指向 target 的符号链接。"""
    tmp = blob.with_name(f".{blob.name}.{os.getpid()}.link")
    tmp.unlink(missing_ok=True)
    os.symlink(target, tmp)
    os.replace(tmp, blob)


def link(src: Path, digest: str) -> None:
    """在 blobs 目录里放一个指向共享盘文件 src 的链接，名字是它的 sha256。本地已有同一份时不动。"""
    blob = blob_path(digest)
    if blob.exists() and not blob.is_symlink():
        return
    if share_target(blob) != src:
        BLOBS_DIR.mkdir(parents=True, exist_ok=True)
        _point(blob, src)


_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_STRING, _ARRAY = 8, 9


def data_offset(f) -> int:
    """GGUF 文件头（元数据和张量信息）的长度，即张量数据开始的位置。f 为从头读的二进制文件。"""
    def read(n: int) -> bytes:
        b = f.read(n)
        if len(b) != n:
            raise ValueError("GGUF 文件头不完整")
        return b

    def u32() -> int:
        return struct.unpack("<I", read(4))[0]

    def u64() -> int:
        return struct.unpack("<Q", read(8))[0]

    def skip_value(kind: int) -> bytes | None:
        if kind == _STRING:
            return read(u64())
        if kind == _ARRAY:
            item, count = u32(), u64()
            if item == _STRING:
                for _ in range(count):
                    read(u64())
            elif item in _SCALAR_SIZE:
                read(_SCALAR_SIZE[item] * count)
            else:
                raise ValueError(f"GGUF 元数据里有不认识的数组类型 {item}")
            return None
        if kind not in _SCALAR_SIZE:
            raise ValueError(f"GGUF 元数据里有不认识的类型 {kind}")
        return read(_SCALAR_SIZE[kind])

    if read(4) != b"GGUF":
        raise ValueError("不是 GGUF 文件")
    if u32() < 2:
        raise ValueError("GGUF 版本太旧")
    tensors, kvs = u64(), u64()
    alignment = 32
    for _ in range(kvs):
        key = read(u64())
        kind = u32()
        value = skip_value(kind)
        if key == b"general.alignment" and kind == 4:
            alignment = struct.unpack("<I", value)[0]
    for _ in range(tensors):
        read(u64())  # 名字
        read(8 * u32() + 4 + 8)  # 各维大小、类型、数据偏移
    return -(-f.tell() // alignment) * alignment


def _make_stub(target: Path, stub: Path) -> None:
    with open(target, "rb", buffering=1 << 20) as src:
        n = data_offset(src)
        src.seek(0)
        head = src.read(n)
    with open(stub, "wb") as out:
        out.write(head)
        out.truncate(target.stat().st_size)  # 其余部分是空洞，不占磁盘


def _share_links() -> dict[Path, Path]:
    """blobs 目录里所有指向共享盘的链接：{链接: 共享盘上的文件}。"""
    try:
        entries = list(os.scandir(BLOBS_DIR))
    except FileNotFoundError:
        return {}
    return {Path(e.path): t for e in entries if e.is_symlink() and (t := share_target(Path(e.path)))}


def _llama_servers() -> list[int]:
    pids = []
    for p in Path("/proc").iterdir():
        if p.name.isdigit():
            try:
                argv0 = (p / "cmdline").read_bytes().split(b"\0", 1)[0]
            except OSError:
                continue
            if argv0.endswith(b"llama-server"):
                pids.append(int(p.name))
    return pids


def _age(pid: int) -> float:
    """进程已运行的秒数。"""
    start = int((Path("/proc") / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()[19])
    uptime = float(Path("/proc/uptime").read_text().split()[0])
    return uptime - start / os.sysconf("SC_CLK_TCK")


def _models_of(pid: int) -> set[Path]:
    """llama-server 命令行里 --model / --mmproj 等参数指向的真实文件。"""
    argv = (Path("/proc") / str(pid) / "cmdline").read_bytes().decode(errors="replace").split("\0")
    return {Path(os.path.realpath(v)) for k, v in zip(argv, argv[1:]) if k in ("--model", "-m", "--mmproj", "--model-draft", "-md")}


def _opened(pid: int) -> set[str]:
    """进程打开或映射着的文件。"""
    proc = Path("/proc") / str(pid)
    paths = set()
    try:
        for fd in (proc / "fd").iterdir():
            try:
                paths.add(os.readlink(fd))
            except OSError:
                pass
        for line in (proc / "maps").read_text().splitlines():
            parts = line.split(None, 5)
            if len(parts) == 6:
                paths.add(parts[5].removesuffix(" (deleted)"))
    except OSError:
        pass
    return paths


@contextmanager
def writable():
    """在这段时间内 ollama create 能用到共享盘上的权重（见模块说明）。没有共享盘上的模型时什么也不做。"""
    links = _share_links()
    if not links:
        yield
        return
    targets = set(links.values())
    for pid in _llama_servers():
        try:
            if _models_of(pid) & targets and _age(pid) < START_GRACE:
                raise Busy("有共享盘上的模型正在加载，稍后再试")
        except OSError:
            continue  # 进程刚好退出

    STUB_DIR.mkdir(parents=True, exist_ok=True)
    stub_dir = Path(tempfile.mkdtemp(prefix="share-stub-", dir=STUB_DIR))
    try:
        # 先把替身都做好（要从共享盘读文件头），再一起换，替换的时间只有 create 本身那么长
        for blob, target in links.items():
            _make_stub(target, stub_dir / blob.name)
        for blob in links:
            _point(blob, stub_dir / blob.name)
        yield
    finally:
        for blob, target in links.items():
            _point(blob, target)
        for pid in _llama_servers():
            if any(p.startswith(str(stub_dir)) for p in _opened(pid)):
                log.warning("llama-server（pid %d）在替换期间读到了替身文件，结束它，下次请求会重新加载", pid)
                try:
                    os.kill(pid, signal.SIGKILL)
                except OSError:
                    pass
        shutil.rmtree(stub_dir, ignore_errors=True)
