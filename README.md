# Local_LLMs_API_Server

实验室共用的本地大模型 API 服务：基于 Ollama，提供 OpenAI 兼容接口、按密钥级别的优先级调度、空闲 GPU 自动分配，以及 LoRA 微调。

对外地址：`http://<网关地址>:8000`。实际地址只写在仓库根目录 `.env` 的 `PUBLIC_URL`（不进仓库），由 `src/docker-compose.yml` 传给容器；网关返回的链接和用户手册里的地址都用它。下文示例都用 `<网关地址>` 代替

用户手册（中日英）：[中文](docs/api-manual.md) · [日本語](docs/api-manual.ja.md) · [English](docs/api-manual.en.md) · 三语网页版 `docs/api-manual.html` · PDF 版 `docs/api-manual.{zh,ja,en}.pdf` · 全部打包 `docs/api-manual.zip`。改完三个 `.md` 后在容器内运行 `scripts/manual/package.sh`，依次生成网页版（`build.py`）、PDF（`pdf.py`）和 zip；网关的 `GET /manual` 每次请求现读这些文件，不用重启。`.md` 和网页版里的地址写作占位符 `{{PUBLIC_URL}}`，网关返回时换成 `.env` 的 `PUBLIC_URL`；PDF 和 zip 填的是真实地址，不进仓库，克隆后要先运行一次打包

## 架构

```
客户端 ──:8000──> 网关（src/gateway，容器内 :11434）
                    ├─ 鉴权（users.yaml 中的密钥）+ 请求日志
                    ├─ 推理：按级别排队 -> 选一张别人没在用的 GPU -> 转发给该卡的 ollama 实例
                    └─ 微调（src/finetune）：排队 -> 预留空闲 GPU -> LoRA 训练 -> 导入 ollama 成为私有模型
                 ollama serve × GPU 数（127.0.0.1:11435、11436 …，每个实例只看到一张卡）
                 model_sync（src/model_sync）：持续同步 config.yaml 中的模型
```

- GPU 与其他人共用：别人占用显存 ≥ `GPU_MAX_MEMORY_OTHERS` 或利用率 ≥ `GPU_MAX_UTILIZATION` 的卡不分配；所有卡都不可用时请求先排队，最多等 `GPU_BUSY_WAIT` 秒（默认 60），卡空出来就执行，仍没有卡才返回 503。
- 每张卡最多并行 `MAX_CONCURRENCY` 个请求（需与 `OLLAMA_NUM_PARALLEL` 一致），且同一时刻只跑同一个模型；其余按密钥级别排队（高级别先执行，同级别先到先服务，只插队不打断）。
- 换模型要重新加载，所以一张卡换上新模型后，只要同模型的请求不断（间隔不超过 0.5 秒），就先连续服务它 `MODEL_MIN_DWELL` 秒（从第一个请求完成时算起，默认 60，在 `scripts/gateway.env` 中设置，0 为关闭），期间同级别和更低级别的其他模型请求要等；其他模型排队的请求更多时按比例缩短，级别更高的请求不受影响。

## 使用

### 密钥与级别

管理员在 `users.yaml` 中为每人分配密钥（格式见 `users.example.yaml`，修改后无需重启）。请求时携带 `Authorization: Bearer <key>` 或 `X-API-Key: <key>`。

| 级别 | 值 | 说明 | 可微调 |
|---|---|---|---|
| DAILY_RESEARCH | 1 | 日常研究 | |
| THESIS | 2 | 毕业论文 | |
| DOMESTIC_CONFERENCE | 3 | 国内学会 | ✓ |
| INTERNATIONAL_CONFERENCE | 4 | 国际学会 | ✓ |
| SPECIAL | 5 | 特殊级别 | ✓ |
| URGENT | 6 | 加急级别 | ✓ |

### 推理

兼容 OpenAI 和 Ollama 两套接口：

```python
from openai import OpenAI

client = OpenAI(base_url="http://<网关地址>:8000/v1", api_key="<密钥>")
resp = client.chat.completions.create(
    model="qwen2.5:7b-instruct-fp16",
    messages=[{"role": "user", "content": "你好"}],
)
print(resp.choices[0].message.content)
```

```bash
curl http://<网关地址>:8000/api/chat -H "Authorization: Bearer <密钥>" \
  -d '{"model": "qwen2.5:7b-instruct-fp16", "messages": [{"role": "user", "content": "你好"}], "stream": false}'
```

| 接口 | 说明 |
|---|---|
| `POST /v1/chat/completions`、`/v1/completions`、`/v1/embeddings` | OpenAI 兼容，排队执行 |
| `POST /api/chat`、`/api/generate`、`/api/embed` | Ollama 原生，排队执行 |
| `GET /v1/models`、`/api/tags`、`GET /llms_list` | 可用模型列表 |
| `GET /key_info` | 自己密钥的信息和使用次数 |
| `GET /manual` | 用户手册网页版；`?format=pdf`、`md`、`zip`，`&lang=zh`、`ja`、`en`。浏览器直接打开时，登录框的密码填密钥 |
| `GET /health` | 实际可用性检查（无需密钥）：GPU 状态查询失败时返回 503 |
| `GET /` | 只说明 ollama 进程还活着（无需密钥） |

输入超过上下文长度时返回 `400`，错误码 `context_length_exceeded`，并给出实际 token 数，不会悄悄截断（`src/gateway/context.py`）。embedding 接口（`/v1/embeddings`、`/api/embed`、`/api/embeddings`）同样返回 400，但 Ollama 只报超长、不给 token 数，错误里只有 `context_length`。

错误码：`503` 表示 GPU 忙或排队超过 `MAX_QUEUE_WAIT`（默认 300 秒），响应带 `Retry-After`；`500` 且 `code` 为 `gpu_error` 表示服务器无法访问 GPU，需要管理员处理。批量任务遇到这两种情况请用指数退避重试，不要立即重试。

模型下载、删除等管理接口（`/api/pull`、`/api/delete` 等）不对外开放。Ollama 的 `/v1/responses`、`/v1/messages` 等其他推理接口会绕过排队，也不开放，返回 404。客户端传的 `keep_alive` 会被忽略，模型空闲 `OLLAMA_KEEP_ALIVE` 后自动卸载，首次调用需要等待加载。

### 微调

密钥级别为国内学会（3）及以上才能使用。训练方式为 LoRA SFT，只使用空闲 GPU；训练期间那张卡不接推理请求。

**1. 准备训练数据**（JSONL，每行一条，整个文件只能用一种格式）

```jsonl
{"messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

- `chat` 格式：只对 assistant 回复计算 loss，推理时使用基座的对话模板，适合对话或指令任务。

```jsonl
{"prompt": "Text: Alice met Bob.\nEntities:", "completion": " [\"Alice\", \"Bob\"]"}
```

- `completion` 格式：只对 completion 计算 loss，推理时原样使用 prompt（不套对话模板），适合 GoLLIE、UniNER 这类固定格式任务。调用时请用 `/v1/completions` 或 `/api/generate`。

**2. 上传、创建任务、查看进度**

```python
from openai import OpenAI

URL = "http://<网关地址>:8000"
client = OpenAI(base_url=f"{URL}/v1", api_key="<密钥>")

print(client.get("/fine_tuning/bases", cast_to=object))   # 可微调的基座

f = client.files.create(file=open("train.jsonl", "rb"), purpose="fine-tune")
job = client.fine_tuning.jobs.create(
    model="<基座 id>",
    training_file=f.id,
    suffix="ner",                                   # 可选，会出现在模型名里
    hyperparameters={"n_epochs": 3},                # 可选，见下表
)
print(job.fine_tuned_model)   # 立即返回模型名，如 ft-qwen2.5-7b-instruct-alice-ner:20261105-1432

client.fine_tuning.jobs.retrieve(job.id)            # status / stage / progress（step、loss）
client.fine_tuning.jobs.list_events(job.id)         # 训练日志、冒烟测试输出
client.fine_tuning.jobs.cancel(job.id)
```

**3. 调用微调模型**（私有：只有创建者的密钥能看到和调用，其他人访问一律返回 404）

```python
ft = OpenAI(base_url=f"{URL}/ft/{job.fine_tuned_model}/v1", api_key="<密钥>")
ft.chat.completions.create(model="any", messages=[{"role": "user", "content": "..."}])  # model 会被忽略
```

也可以用普通接口加模型名调用：`/v1/chat/completions` 并传 `model=<微调模型名>`。

| 接口 | 说明 |
|---|---|
| `POST /v1/files`（multipart：`file`，`purpose=fine-tune`） | 上传训练文件（上限 `FINETUNE_MAX_FILE_MB`），上传时校验格式 |
| `GET /v1/files`、`GET/DELETE /v1/files/{id}` | 自己的文件 |
| `GET /v1/fine_tuning/bases` | 可微调的基座 |
| `POST /v1/fine_tuning/jobs` | 创建任务（每个密钥同时最多 `FINETUNE_MAX_ACTIVE_JOBS` 个排队/运行中） |
| `GET /v1/fine_tuning/jobs[/{id}]`、`/{id}/events`、`POST /{id}/cancel` | 任务状态、事件、取消 |
| `POST /ft/{模型名}/v1/chat/completions`、`/v1/completions`、`/api/chat`、`/api/generate` | 微调模型的专用调用接口 |
| `GET /ft` | 自己的微调模型列表 |
| `GET /ft/{模型名}`、`DELETE /ft/{模型名}` | 查看信息（超参、loss、调用地址）、删除 |

超参数（`hyperparameters`，均可省略）：

| 参数 | 默认 | 说明 |
|---|---|---|
| `n_epochs` | 3 | 训练轮数 |
| `batch_size` | 8 | 每步的有效 batch，超过 `micro_batch_size` 时用梯度累积 |
| `micro_batch_size` | 4 | 单次前向的 batch，显存不足时调小 |
| `learning_rate` | 2e-4 | 也接受 OpenAI 的 `learning_rate_multiplier`（乘以默认值） |
| `lora_r` / `lora_alpha` / `lora_dropout` | 16 / 32 / 0.05 | LoRA 设置，作用于所有线性层 |
| `max_seq_length` | 2048 | 超长样本会被截断（事件中会报告截断条数） |
| `save_steps` | 200 | checkpoint 间隔 |

任务阶段（`stage`）：`queued` → `downloading_base`（首次使用该基座）→ `waiting_base_import` → `preparing` → `training` → `merging` → `exporting` → `succeeded`。网关重启时，运行中的任务会回到排队状态，从最近的 checkpoint 继续；单任务超过 `FINETUNE_MAX_HOURS` 会被终止。

## 部署与管理

```bash
cd src
docker compose up -d --build     # 首次或修改 Dockerfile 后
docker restart local-llms-api-server
docker logs -f local-llms-api-server   # 网关、model_sync 的日志
```

改完代码不用重启容器，在容器内用 `scripts/manage.sh` 管理（有请求在跑或微调在训练时会拒绝执行，加 `-f` 强制）：

```bash
scripts/manage.sh status              # 查看各服务状态
scripts/manage.sh restart             # 重启网关，使代码和 scripts/gateway.env 生效
scripts/manage.sh restart ollama      # 重启全部 Ollama 实例，释放显存
scripts/manage.sh logs gateway        # 跟踪日志
```

改了网关代码后先跑测试（不需要 GPU，约 15 秒，不影响正在运行的服务）：

```bash
cd src && /opt/gateway-venv/bin/python -m unittest discover -s ../tests
```

单次推理的生成长度和执行时间由 `scripts/gateway.env` 中的 `MAX_OUTPUT_TOKENS`（默认 8192）和 `MAX_REQUEST_SECONDS`（默认 900）限制。

### 模型（`config.yaml`）

```yaml
models:
  - local:mistralai/Ministral-3-8B-Instruct-2512-GGUF/v1.0   # 共享盘 /mnt/lab-data/models 上的 GGUF，直接读共享盘，模型名为仓库名小写去掉 -GGUF
  - local:Universal-NER/UniNER-7B-type/v1.0     # 共享盘上的 HF 权重，转 GGUF 后导入本地盘（需 ALLOW_LOCAL_MODELS=1），模型名为仓库名小写
  - hf:Universal-NER/UniNER-7B-type@refs/pr/2   # HF 仓库，下载、转 GGUF 后导入本地盘（需 ALLOW_LOCAL_MODELS=1）
  - qwen2.5:7b-instruct-fp16                    # Ollama 仓库，ollama pull 到本地盘（需 ALLOW_LOCAL_MODELS=1）

finetune:
  bases:                                        # 可微调的基座，model_sync 会同时导入 ollama
    - hf:Qwen/Qwen2.5-7B-Instruct                # 首次使用时从 HF 下载权重
    - local:Qwen/Qwen2.5-7B-Instruct/v1.0        # 或：直接读共享目录中的权重，不下载（同一仓库二选一）
```

- model_sync 每 `SCAN_INTERVAL` 秒检查一次，只添加缺少的模型，不会删除。
- HF 模型的原始权重统一放实验室共享盘，用 `local:` 条目引用。可以先写条目再下载：模型在共享盘上下载完整后（按 `.lab-data-manifest.json` 核对）自动导入。
- 本地盘（`/root/.ollama`）不再存放新模型（2026-12-24 起）：新模型用共享盘上的 GGUF 仓库（如 `mistralai/...-GGUF`、`unsloth/...-GGUF`），用 fetch.py 的 exclude 只留要用的量化版本。
  - Ollama 的 blobs 目录里只放指向共享盘文件的链接，名字仍是 sha256（取自清单），见 `src/model_sync/share_blobs.py`。`ollama create` 会改层文件的时间戳，而共享盘只读，所以 create 的不到一秒里临时换成只含文件头的本地稀疏文件，结束后换回。
  - 目录里只能有一个模型（分片算一个），可带一个文件名含 `mmproj` 的视觉投影文件；有多个量化版本时把条目写到具体的 `.gguf` 文件。
  - 每次冷加载都从共享盘读（约 275 MB/s）：15 GB 约 1 分钟，75 GB 约 4.5 分钟。
  - 这类模型不支持 YaRN（要在本地另存一份改过的权重）。
  - 要往本地盘下载或转换的条目（Ollama 仓库、`hf:`、共享盘上只有 HF 权重的 `local:`）会被跳过，`sync.log` 里写明原因；确实需要时在 `scripts/gateway.env` 里设 `ALLOW_LOCAL_MODELS=1`。已经导入的模型不受影响。
- llama.cpp 不支持的 OPT（前置 LayerNorm 的各尺寸，不含 350m）由 `src/model_sync/convert_extra.py` 转换，原理见文件开头；暂不能作为微调基座。
- 每个模型有一个配置文件 `src/modelfiles/<模型名>.Modelfile`（模型名中的 `:` 换成 `-`），写上下文长度 `num_ctx`、停止符、采样参数、模板等：
  - 新模型下载后，model_sync 会按它现有的参数自动生成；也可以先写好文件再加模型。
  - 修改后约 30 秒内自动应用，不用重启或重新下载；模型下次加载到显卡时生效。写错时日志 `sync.log` 会报错，模型保持原样。
  - 删掉一行不会清除原有的值，要改请写出新值。文件里不能写 `FROM`。
  - `num_ctx` 超过模型自身上限不会生效；调大后显存按 `num_ctx` × `OLLAMA_NUM_PARALLEL` 增加。
  - `temperature` 和 `top_p` 只对 `/api/*` 有效，`/v1/*` 请求不传时固定按 1 处理。
  - 网关加载模型信息时会一起读取，`/llms_list` 返回 `context_length` 和 `parameters`。
- YaRN 上下文扩展（`src/model_sync/yarn.py`）：在配置文件里写 `YARN on 131072`，约 1～5 分钟后会多出一个 `<模型名>-yarn` 模型，上下文为 131072；改成 `YARN off 131072` 则自动删除。
  - 原模型不变。YaRN 会轻微改变短文本的输出，所以另起一个名字，不影响别人的实验。副本与原模型共享数据块，几乎不占磁盘。
  - 只支持 qwen2、llama 架构的纯文本模型，最多 4 倍；权重在共享盘上的模型不支持。Qwen2.5 官方支持 YaRN；GoLLIE、UniNER 能用，但没有官方验证，效果要自己确认。OPT 没有 RoPE，不支持。
  - 显存按 上下文 × `OLLAMA_NUM_PARALLEL` 预留，单卡放不下时会拒绝并在 `sync.log` 里写明最大值。现在 4 路并行时，`qwen2.5:72b` 最多约 4 万；要更长得减少并行数。
- 可微调的基座必须是 `hf:` 条目或指向完整模型权重目录（safetensors 或 `pytorch_model*.bin`）的 `local:` 条目，并且是 transformers 原生支持的架构（训练时不启用 `trust_remote_code`）。微调模型会沿用基座在 ollama 中的 SYSTEM / PARAMETER。

### 文件位置

| 路径 | 内容 |
|---|---|
| `users.yaml`、`api_key_stats.json` | 密钥、使用统计（不入库） |
| `log/YYYY-MM-DD.log` | 请求日志，每行一个 JSON（用户、模型、排队时间、GPU、耗时）。`blocked` 是排队期间每张卡没分给它的原因：`others_memory`/`others_util` 别人在用，`gpu_limit` 达到 `MAX_ACTIVE_GPUS`，`finetune` 在微调，`other_model` 加载着别的模型，`full` 名额已满，`yield` 让给前面等着换模型的请求，`unknown` nvidia-smi 的结果里没有这张卡 |
| `/root/.ollama/models` | ollama 模型（宿主机 `/workspace/local_llm`） |
| `/root/.ollama/finetune` | 微调数据：`finetune.db`、上传文件 `files/`、基座 HF 权重缓存 `bases/`、任务目录 `jobs/<任务>/`（`train.log`、`progress.jsonl`、`adapter/`） |

### 磁盘注意

- Ollama 0.40 起不再支持 `ADAPTER`，微调模型是 LoRA 合并后的完整权重（7B 用 f16 约 15GB，`FINETUNE_GGUF_OUTTYPE=q8_0` 约 8GB）。
- 基座的 HF 权重会长期缓存在 `finetune/bases/`（7B 约 15GB，72B bf16 约 145GB），不需要的基座可以手动删除目录。
- 用户删除微调模型请用 `DELETE /ft/{模型名}`。

### 环境变量

完整说明见 `src/docker-compose.yml` 和各模块开头的注释：网关见 `src/gateway/main.py`，模型同步见 `src/model_sync/__init__.py`，微调见 `src/finetune/__init__.py`。
