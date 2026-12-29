"""YaRN 上下文扩展：配置文件里写 YARN on <上下文> 时，另外生成一个带 -yarn 后缀、上下文更长的模型。

YaRN 不需要重新训练，推理时缩放位置编码即可。llama.cpp 按 GGUF 元数据启用它，Ollama 没有对应的 PARAMETER，
所以这里生成一份只改了元数据的 GGUF：权重部分用 reflink 与原文件共享数据块，几乎不占磁盘（文件系统不支持时才真正复制）。
YaRN 会轻微改变短文本的输出，因此不改原模型，而是另起一个名字；YARN off 时删除 -yarn 模型。

- 只支持用旋转位置编码（RoPE）的纯文本模型（qwen2、llama 架构），最多扩展到 4 倍（Qwen2.5 官方给出的倍数）。
- 显存按 上下文 × OLLAMA_NUM_PARALLEL 预留，一张卡放不下时拒绝生成：否则 Ollama 会把一部分放到 CPU 上，非常慢。
"""
import fcntl
import hashlib
import logging
import os
import re
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

from model_config import ModelConfig, yarn_name

from . import share_blobs
from .config_sync import apply_once, load_state, model_id, ollama_create, save_state, show

log = logging.getLogger(__name__)

ARCHITECTURES = ("qwen2", "llama")
MAX_FACTOR = 4
NUM_PARALLEL = int(os.environ.get("OLLAMA_NUM_PARALLEL") or 1)
GPU_RESERVE = 2 << 30  # 计算缓冲区等
BLOCK = 4096
FICLONERANGE = 0x4020940D
_SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_U32, _F32, _STRING, _ARRAY = 4, 6, 8, 9


def _read_string(f) -> bytes:
    return f.read(struct.unpack("<Q", f.read(8))[0])


def _skip_value(f, kind: int) -> None:
    if kind == _STRING:
        _read_string(f)
    elif kind == _ARRAY:
        item, count = struct.unpack("<IQ", f.read(12))
        if item in _SCALAR_SIZE:
            f.seek(_SCALAR_SIZE[item] * count, os.SEEK_CUR)
        else:
            for _ in range(count):
                _skip_value(f, item)
    else:
        f.seek(_SCALAR_SIZE[kind], os.SEEK_CUR)


def _kv(key: str, kind: int, value) -> bytes:
    name = key.encode()
    head = struct.pack("<Q", len(name)) + name + struct.pack("<I", kind)
    if kind == _STRING:
        return head + struct.pack("<Q", len(value)) + value
    return head + struct.pack({_U32: "<I", _F32: "<f"}[kind], value)


def write_yarn_gguf(src: Path, dst: Path, context: int) -> None:
    """复制 src 到 dst，并在元数据中写入 YaRN 参数，把上下文上限改为 context。"""
    with open(src, "rb") as f:
        magic, version, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        if magic != b"GGUF" or version < 2:
            raise ValueError(f"不是 GGUF 文件：{src}")
        kvs, alignment, arch, native = {}, 32, "", 0
        for _ in range(n_kv):
            start = f.tell()
            key = _read_string(f).decode()
            kind = struct.unpack("<I", f.read(4))[0]
            value_at = f.tell()
            _skip_value(f, kind)
            end = f.tell()
            f.seek(start)
            kvs[key] = f.read(end - start)
            value = kvs[key][value_at - start:]
            if key == "general.architecture":
                arch = value[8:].decode()
            elif key == "general.alignment":
                alignment = struct.unpack("<I", value)[0]
            elif key.endswith(".context_length") and kind == _U32:
                native = struct.unpack("<I", value)[0]
        tensors_at = f.tell()
        for _ in range(n_tensors):
            _read_string(f)
            f.seek(8 * struct.unpack("<I", f.read(4))[0] + 12, os.SEEK_CUR)
        tensors_end = f.tell()
        f.seek(tensors_at)
        tensors = f.read(tensors_end - tensors_at)
        data_at = -(-tensors_end // alignment) * alignment
        size = os.fstat(f.fileno()).st_size

        if f"{arch}.context_length" not in kvs or not native:
            raise ValueError("GGUF 中没有上下文长度")
        for key, kind, value in (
            (f"{arch}.context_length", _U32, context),
            (f"{arch}.rope.scaling.type", _STRING, b"yarn"),
            (f"{arch}.rope.scaling.factor", _F32, context / native),
            (f"{arch}.rope.scaling.original_context_length", _U32, native),
        ):
            kvs[key] = _kv(key, kind, value)

        # 用一个占位字段调整长度，让权重在新旧文件中相对磁盘块的偏移相同，才能共享数据块
        pad_key = "general.padding"
        head = struct.pack("<4sIQQ", magic, version, n_tensors, len(kvs) + 1)
        fixed = len(head) + sum(map(len, kvs.values())) + len(_kv(pad_key, _STRING, b"")) + len(tensors)
        pad = (data_at - fixed) % BLOCK
        new_data_at = fixed + pad
        header = head + b"".join(kvs.values()) + _kv(pad_key, _STRING, b"x" * pad) + tensors
        assert len(header) == new_data_at and (new_data_at - data_at) % BLOCK == 0

        with open(dst, "wb") as out:
            out.write(header)
            f.seek(data_at)
            partial = -data_at % BLOCK
            out.write(f.read(partial))
            out.flush()
            src_at, dst_at = data_at + partial, new_data_at + partial
            try:
                fcntl.ioctl(out, FICLONERANGE, struct.pack("<qQQQ", f.fileno(), src_at, 0, dst_at))
            except OSError:
                if shutil.disk_usage(dst.parent).free < size + (20 << 30):
                    raise ValueError(f"磁盘空间不足，需要约 {size >> 30} GB") from None
                log.info("文件系统不支持共享数据块，复制 %d GB", size >> 30)
                f.seek(src_at)
                out.seek(dst_at)
                shutil.copyfileobj(f, out, 16 << 20)


def _gpu_memory() -> int | None:
    """最小的一张卡的显存（字节），查不到时返回 None。"""
    proc = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True
    )
    sizes = [int(x) for x in proc.stdout.split() if x.isdigit()]
    return min(sizes) << 20 if proc.returncode == 0 and sizes else None


def _check(info: dict, context: int, weights: int) -> None:
    """不能扩展到 context 时抛出 ValueError，说明原因。"""
    arch = info.get("general.architecture")
    if arch not in ARCHITECTURES:
        raise ValueError(f"{arch} 架构不支持 YaRN，只支持 {'、'.join(ARCHITECTURES)}")
    get = lambda key: info.get(f"{arch}.{key}")  # noqa: E731
    native = get("context_length")
    if context <= native:
        raise ValueError(f"YARN 的上下文 {context} 没有超过模型自身的 {native}，不需要扩展")
    if context > native * MAX_FACTOR:
        raise ValueError(f"YARN 最多扩展到 {MAX_FACTOR} 倍，即 {native * MAX_FACTOR}")
    heads = get("attention.head_count")
    head_dim = get("attention.key_length") or get("embedding_length") // heads
    per_token = 4 * get("block_count") * (get("attention.head_count_kv") or heads) * head_dim  # K 和 V 各为 f16
    memory = _gpu_memory()
    if memory is None:
        return
    available = memory - weights - GPU_RESERVE
    if context * NUM_PARALLEL * per_token > available:
        need = (weights + context * NUM_PARALLEL * per_token + GPU_RESERVE) >> 30
        limit = max(available // (NUM_PARALLEL * per_token), 0) // 1024 * 1024
        raise ValueError(
            f"显存不够：上下文 {context} × {NUM_PARALLEL} 路并行约需 {need} GB，单卡 {memory >> 30} GB，"
            f"这个并行数下最多约 {limit}"
        )


def _build(config: ModelConfig, variant: str) -> None:
    info = show(config.name)
    blobs = re.findall(r"^FROM (/.+)$", info["modelfile"], re.M)
    if len(blobs) != 1:
        raise ValueError("只支持纯文本模型，不支持带视觉等附加权重的模型")
    src = Path(blobs[0])
    if share_blobs.share_target(src):
        raise ValueError("权重在共享盘上：YaRN 要在本地盘另存一份改过的权重，本地盘不再存放模型，所以不支持")
    _check(info["model_info"], config.yarn, src.stat().st_size)

    log.info("生成 YaRN 模型 %s（上下文 %d）", variant, config.yarn)
    # 直接放进 Ollama 的 blobs 目录（文件名就是内容的 sha256），ollama create 时就不用再复制一遍
    with tempfile.NamedTemporaryFile(dir=src.parent.parent, prefix="yarn-", suffix=".gguf", delete=False) as t:
        tmp = Path(t.name)
    try:
        write_yarn_gguf(src, tmp, config.yarn)
        with open(tmp, "rb") as f:
            blob = src.parent / f"sha256-{hashlib.file_digest(f, 'sha256').hexdigest()}"
        tmp.chmod(0o644)
        tmp.rename(blob)
    finally:
        tmp.unlink(missing_ok=True)
    # 模板、system 提示、停止符等沿用原模型，只换权重文件和上下文长度
    text = re.sub(r"^PARAMETER num_ctx .*$", "", info["modelfile"].split(f"FROM {src}\n", 1)[1], flags=re.M)
    ollama_create(variant, f"FROM {blob}\n{text}\nPARAMETER num_ctx {config.yarn}\n")


def sync_yarn(name: str, installed: dict[str, str]) -> None:
    """按配置文件里的 YARN 开关生成、更新或删除 name 的 -yarn 模型。"""
    variant = yarn_name(name)

    def run() -> None:
        config = ModelConfig.load(name)
        state = load_state()
        if config is None or config.yarn is None:
            # 只删自己生成的
            if variant in installed and variant in state:
                subprocess.run(["ollama", "rm", variant], capture_output=True, check=False)
                state.pop(variant)
                save_state(state)
                log.info("YARN 已关闭，删除 %s", variant)
            return
        digest = f"{config.yarn}:{installed.get(name)}"
        if variant in installed and state.get(variant) == [digest, installed[variant]]:
            return
        _build(config, variant)
        save_state({**load_state(), variant: [digest, model_id(variant)]})
        log.info("已生成 %s，上下文 %d", variant, config.yarn)

    apply_once(variant, run)
