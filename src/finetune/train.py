"""LoRA 微调训练脚本，由 manager 在 train-venv 中以子进程运行（只能看到被预留的那张 GPU）。

用法：python train.py --gateway-finetune-job <任务ID> --job-dir <任务目录>
  --gateway-finetune-job 同时是进程标记，gpus.py 据此把本进程算作“自己的”。

输入 <任务目录>/job.json：base_dir, train_file, val_file, format, hyperparameters
输出：
  progress.jsonl   每行一个事件：start / log / done / error，manager 读取后更新任务进度
  checkpoints/     定期保存，任务中断（如容器重启）后自动从最近的 checkpoint 继续
  adapter/         PEFT LoRA 权重（体积小，长期保留）
  merged/          LoRA 合并进基座后的完整权重（bf16），manager 转成 GGUF 导入 ollama 后删除
                   （ollama 0.40 起不再支持 ADAPTER，只能合并后导入）

不使用 trust_remote_code：基座只能是 transformers 原生支持的架构。
"""
import argparse
import json
import math
import shutil
import sys
import time
import traceback
from pathlib import Path

PROGRESS: Path


def emit(event: str, **data) -> None:
    with open(PROGRESS, "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": event, "time": time.time(), **data}, ensure_ascii=False) + "\n")


def load_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def encode_completion(tok, sample: dict) -> tuple[list[int], list[int]]:
    """prompt + completion 整体分词（与常见做法一致），只有 completion 部分计算 loss，末尾补 EOS 让模型学会停止。"""
    prompt, completion = sample["prompt"], sample["completion"]
    enc = tok(prompt + completion, add_special_tokens=True, return_offsets_mapping=True)
    ids, offsets = enc["input_ids"], enc["offset_mapping"]
    boundary = len(prompt)
    labels = []
    for tid, (s, e) in zip(ids, offsets):
        is_special = s == e == 0 and tid in tok.all_special_ids
        labels.append(tid if not is_special and e > boundary else -100)
    # tokenizer 自己可能已追加 EOS（如 add_eos_token=True），统一去掉再补一个计入 loss 的 EOS
    while ids and ids[-1] == tok.eos_token_id:
        ids, labels = ids[:-1], labels[:-1]
    return ids + [tok.eos_token_id], labels + [tok.eos_token_id]


def encode_chat(tok, sample: dict) -> tuple[list[int], list[int]]:
    """用基座的 chat template 渲染整段对话，只有每条 assistant 回复（含结束符）计算 loss。"""
    msgs = sample["messages"]
    full = tok.apply_chat_template(msgs, tokenize=False)
    spans = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prefix = tok.apply_chat_template(msgs[:i], tokenize=False, add_generation_prompt=True) if i else ""
        upto = tok.apply_chat_template(msgs[: i + 1], tokenize=False)
        if not (full.startswith(upto) and upto.startswith(prefix)):
            raise ValueError("chat template 不是逐轮追加的，无法定位 assistant 回复")
        spans.append((len(prefix), len(upto)))
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, labels = enc["input_ids"], []
    for tid, (s, e) in zip(ids, enc["offset_mapping"]):
        labels.append(tid if any(e > a and s < b for a, b in spans) else -100)
    return ids, labels


def build_dataset(tok, samples: list[dict], fmt: str, max_len: int) -> tuple[list[dict], dict]:
    encode = encode_chat if fmt == "chat" else encode_completion
    data, stats = [], {"samples": len(samples), "truncated": 0, "skipped": 0, "tokens": 0}
    for sample in samples:
        try:
            ids, labels = encode(tok, sample)
        except ValueError:
            stats["skipped"] += 1
            continue
        if len(ids) > max_len:
            stats["truncated"] += 1
            ids, labels = ids[:max_len], labels[:max_len]
        if all(x == -100 for x in labels):
            stats["skipped"] += 1
            continue
        stats["tokens"] += len(ids)
        data.append({"input_ids": ids, "labels": labels})
    return data, stats


def main() -> int:
    global PROGRESS
    ap = argparse.ArgumentParser()
    ap.add_argument("--gateway-finetune-job", required=True)
    ap.add_argument("--job-dir", required=True)
    args = ap.parse_args()
    job_dir = Path(args.job_dir)
    PROGRESS = job_dir / "progress.jsonl"
    try:
        return train(job_dir, json.loads((job_dir / "job.json").read_text()))
    except Exception as e:
        traceback.print_exc()
        emit("error", message=f"{type(e).__name__}: {e}")
        return 1


def train(job_dir: Path, job: dict) -> int:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainerCallback, TrainingArguments

    hp = job["hyperparameters"]
    tok = AutoTokenizer.from_pretrained(job["base_dir"], use_fast=True)
    if not tok.is_fast:
        raise RuntimeError("需要 fast tokenizer（tokenizer.json）才能定位 loss 区间")
    if job["format"] == "chat" and not tok.chat_template:
        raise RuntimeError("基座没有 chat_template，只能使用 completion 格式的数据")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    train_data, train_stats = build_dataset(tok, load_jsonl(job["train_file"]), job["format"], hp["max_seq_length"])
    val_data = None
    if job.get("val_file"):
        val_data, _ = build_dataset(tok, load_jsonl(job["val_file"]), job["format"], hp["max_seq_length"])
    if not train_data:
        raise RuntimeError(f"没有可训练的样本：{train_stats}")
    emit("data", **train_stats, val_samples=len(val_data or []))

    model = AutoModelForCausalLM.from_pretrained(
        job["base_dir"], dtype=torch.bfloat16, device_map={"": 0}, attn_implementation="sdpa"
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=hp["lora_r"], lora_alpha=hp["lora_alpha"], lora_dropout=hp["lora_dropout"],
        target_modules="all-linear", task_type="CAUSAL_LM",
    ))

    pad_id = tok.pad_token_id

    def collate(batch: list[dict]) -> dict:
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        mask = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            k = len(b["input_ids"])
            ids[i, :k] = torch.tensor(b["input_ids"])
            labels[i, :k] = torch.tensor(b["labels"])
            mask[i, :k] = 1
        return {"input_ids": ids, "labels": labels, "attention_mask": mask}

    micro = min(hp["batch_size"], hp["micro_batch_size"])
    accum = math.ceil(hp["batch_size"] / micro)

    class Progress(TrainerCallback):
        def on_train_begin(self, args, state, control, **kw):
            emit("start", total_steps=state.max_steps, resumed_step=state.global_step)

        def on_log(self, args, state, control, logs=None, **kw):
            emit("log", **{"step": state.global_step, "total_steps": state.max_steps, "epoch": state.epoch, **(logs or {})})

    ckpt_dir = job_dir / "checkpoints"
    targs = TrainingArguments(
        output_dir=str(ckpt_dir),
        per_device_train_batch_size=micro,
        per_device_eval_batch_size=micro,
        gradient_accumulation_steps=accum,
        num_train_epochs=hp["n_epochs"],
        learning_rate=hp["learning_rate"],
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        bf16=True,
        logging_steps=1,
        save_strategy="steps",
        save_steps=hp["save_steps"],
        save_total_limit=1,
        eval_strategy="epoch" if val_data else "no",
        report_to=[],
        remove_unused_columns=False,
        dataloader_num_workers=0,
        seed=42,
    )
    trainer = Trainer(
        model=model, args=targs, train_dataset=train_data, eval_dataset=val_data,
        data_collator=collate, callbacks=[Progress()],
    )
    result = trainer.train(resume_from_checkpoint=last_complete_checkpoint(ckpt_dir))
    model.save_pretrained(str(job_dir / "adapter"))

    emit("merge")
    merged_dir = job_dir / "merged"
    shutil.rmtree(merged_dir, ignore_errors=True)
    merged = model.merge_and_unload()
    merged.config.use_cache = True
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    # tokenizer 文件直接从基座复制，不经 save_pretrained 重新生成，避免 add_eos_token 等设置被改动
    for f in Path(job["base_dir"]).iterdir():
        if f.is_file() and f.name in TOKENIZER_FILES:
            shutil.copy(f, merged_dir / f.name)
    if job["format"] == "completion":
        drop_chat_template(merged_dir)
    emit("done", train_loss=result.training_loss, steps=result.global_step)
    return 0


def last_complete_checkpoint(ckpt_dir: Path) -> str | None:
    """最近一个完整的 checkpoint。保存过程中被终止（如网关重启）会留下不完整的目录，删掉它们，
    从上一个完整的继续。trainer_state.json 在保存 checkpoint 的最后才写入，以它作为完整的标志。"""
    if not ckpt_dir.is_dir():
        return None
    ckpts = sorted((d for d in ckpt_dir.glob("checkpoint-*") if d.name.split("-")[-1].isdigit()),
                   key=lambda d: int(d.name.split("-")[-1]))
    for d in reversed(ckpts):
        if (d / "trainer_state.json").is_file():
            return str(d)
        shutil.rmtree(d, ignore_errors=True)
    return None


def drop_chat_template(model_dir: Path) -> None:
    """completion 格式训练时没有对话模板。GGUF 里带有 chat template 时 ollama 会优先用它（Modelfile 的 TEMPLATE 不生效），
    所以转换前去掉，推理时才会原样使用 prompt。"""
    for name in ("chat_template.jinja", "chat_template.json"):
        (model_dir / name).unlink(missing_ok=True)
    cfg_path = model_dir / "tokenizer_config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        if cfg.pop("chat_template", None) is not None:
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


TOKENIZER_FILES = {
    "tokenizer.json", "tokenizer_config.json", "tokenizer.model", "special_tokens_map.json",
    "vocab.json", "merges.txt", "added_tokens.json", "chat_template.jinja", "chat_template.json",
}


if __name__ == "__main__":
    sys.exit(main())
