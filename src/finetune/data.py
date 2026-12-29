"""训练文件校验。每行一个 JSON 对象，整个文件只能用一种格式：

  chat：       {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}, ...]}
               至少一条 assistant 消息；只对 assistant 的回复计算 loss；推理时用基座的对话模板。
  completion： {"prompt": "...", "completion": "..."}
               只对 completion 计算 loss；推理时原样使用 prompt（模板为 {{ .Prompt }}），适合 GoLLIE 这类固定格式任务。
"""
import json

ROLES = {"system", "user", "assistant"}


class DataError(ValueError):
    pass


def _check_line(obj: object, lineno: int) -> str:
    if not isinstance(obj, dict):
        raise DataError(f"第 {lineno} 行不是 JSON 对象")
    if "messages" in obj:
        msgs = obj["messages"]
        if not isinstance(msgs, list) or not msgs:
            raise DataError(f"第 {lineno} 行：messages 必须是非空列表")
        for m in msgs:
            if not isinstance(m, dict) or m.get("role") not in ROLES or not isinstance(m.get("content"), str):
                raise DataError(f"第 {lineno} 行：每条消息需要 role（system/user/assistant）和字符串 content")
        if not any(m["role"] == "assistant" for m in msgs):
            raise DataError(f"第 {lineno} 行：至少需要一条 assistant 消息")
        return "chat"
    if "prompt" in obj or "completion" in obj:
        if not isinstance(obj.get("prompt"), str) or not isinstance(obj.get("completion"), str):
            raise DataError(f"第 {lineno} 行：prompt 和 completion 都必须是字符串")
        if not obj["completion"]:
            raise DataError(f"第 {lineno} 行：completion 不能为空")
        return "completion"
    raise DataError(f"第 {lineno} 行：需要 messages 字段，或 prompt + completion 字段")


def validate_jsonl(data: bytes) -> tuple[str, int]:
    """返回 (格式, 样本数)，不合法时抛出 DataError。"""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise DataError("文件必须是 UTF-8 编码")
    fmt, n = None, 0
    for lineno, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
        except ValueError as e:
            raise DataError(f"第 {lineno} 行不是合法 JSON：{e}")
        line_fmt = _check_line(obj, lineno)
        if fmt is None:
            fmt = line_fmt
        elif line_fmt != fmt:
            raise DataError(f"第 {lineno} 行格式为 {line_fmt}，与前面的 {fmt} 不一致，一个文件只能用一种格式")
        n += 1
    if n == 0:
        raise DataError("文件中没有样本")
    return fmt, n


def first_sample(path) -> dict | None:
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                return json.loads(line)
    return None
