# 存储记录

## 磁盘

| 挂载点（容器内） | 主机 | 用途 |
|---|---|---|
| `/root/.ollama` | `/workspace/local_llm`（nvme0n1p4，900G，与主机其他目录共用分区） | 2026-12-24 以前导入的 Ollama 模型（GGUF）、微调数据、临时转换目录 |
| `/root/Local_LLMs_API_Server` | 仓库目录（sda1，3.5T，共用） | 代码、日志、`.claude-home` |
| `/mnt/lab-data/models` | 实验室共享盘（CIFS，只读） | HF 原始权重和 GGUF，`local:` 条目和微调基座直接读取；新模型推理时直接读这里的 GGUF |

## 2026-11-25〜27 改用共享盘后的变化

### 已经减少的空间

| 日期 | 内容 | 释放 |
|---|---|---|
| 2026-11-27 | 删除仓库里的 `nishiki 2/`（浮世绘数据，已移到其他机器） | 约 0.2 GB |

模型盘 `/root/.ollama`：改动前后都是已用约 615 GiB、可用约 286 GiB。现有 4 个模型（84G）早已导入，用不用共享盘对它们没有影响。

### 可以释放但还没做

| 内容 | 大小 | 说明 |
|---|---|---|
| `/root/.ollama/gollie-fix/out/` | 26 GB | GoLLIE-7B-TF 手工修补（补 lm_head）后的中间权重，修补结果已导入 Ollama（`gollie-7b-tf`）。两个原始模型共享盘上都有，可用 `gollie-fix/patch.py` 重新生成。删除前先把 `patch.py` 和 `Modelfile` 放进仓库，最好先验证能重现 |

### 以后能省的（相对以前从 HF 下载）

| 场景 | 以前 | 现在 | 节省 |
|---|---|---|---|
| 微调基座 | 每个基座在 `finetune/bases/` 长期缓存原始权重 | `local:` 基座直接读共享盘，不缓存 | 每个基座一份模型大小：7B 约 15G，32B 约 65G，72B 约 145G |
| 导入新模型 | 原始权重和 GGUF 同时在盘上，7B 峰值约 30G | 只写 GGUF，峰值约 15G | 峰值减半（导入完成后两种方式占用相同） |
| Ollama 模型本身 | 本地 GGUF | 2026-12-24 起新模型直接读共享盘上的 GGUF，见下节 | 每个新模型一份 GGUF 大小 |

## 2026-12-24 起本地盘不再存放新模型

模型盘 `/root/.ollama` 已用 90%（剩约 101 GB），Ollama 模型占 273 GB。新模型的 GGUF 放共享盘，Ollama 直接读共享盘，本地只放链接和几 KB 的元数据（做法见 README 和 `src/model_sync/share_blobs.py`）。

- 代价：每次冷加载都从共享盘读，约 275 MB/s（本地盘冷加载约 1.3 GB/s）。15 GB 的模型约 1 分钟，Mistral-Small-4（75 GB）约 4.5 分钟。
- 要往本地盘下载或转换的条目默认跳过，`scripts/gateway.env` 设 `ALLOW_LOCAL_MODELS=1` 才导入。
- 已有的本地模型没有动。

## 注意

- `gollie-7b-tf` 是手工修补后导入的，删掉后 model_sync 自动重新导入会得到缺少 lm_head 的错误模型。不要删这个 Ollama 模型。
