# 实验室本地大模型 API 使用手册

面向实验室成员。服务跑在实验室服务器的两张 GPU 上，请求和数据都不会发到外部。接口兼容 OpenAI，原来调用 ChatGPT 的代码只要改地址、密钥和模型名就能用。

| 项目 | 内容 |
|---|---|
| 地址 | `{{PUBLIC_URL}}` |
| OpenAI SDK 的 base_url | `{{PUBLIC_URL}}/v1` |
| 密钥 | 向管理员申请，每人一个。不要分享给别人，不要写进提交到 git 的代码 |
| 携带方式 | `Authorization: Bearer <密钥>` 或 `X-API-Key: <密钥>` |
| 最新版手册 | 浏览器打开 `{{PUBLIC_URL}}/manual`，登录框里密码填密钥，用户名随意；下载 PDF 等见“获取最新手册” |

## 快速开始

安装 `pip install openai`，然后：

```python
from openai import OpenAI

client = OpenAI(
    base_url="{{PUBLIC_URL}}/v1",
    api_key="<你的密钥>",
    max_retries=8,      # 服务器忙时自动退避重试，见“批量任务”
    timeout=960,
)

resp = client.chat.completions.create(
    model="qwen2.5:7b-instruct-fp16",
    messages=[{"role": "user", "content": "用一句话介绍你自己"}],
    temperature=0,
)
print(resp.choices[0].message.content)
```

不用 Python 时用 curl：

```bash
curl {{PUBLIC_URL}}/v1/chat/completions \
  -H "Authorization: Bearer <你的密钥>" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen2.5:7b-instruct-fp16",
       "messages": [{"role": "user", "content": "你好"}]}'
```

确认密钥有效：`curl {{PUBLIC_URL}}/key_info -H "Authorization: Bearer <你的密钥>"`，会返回你的名字、级别和使用次数。

## 获取最新手册

手册会随服务更新，以服务器上的为准。浏览器打开 `{{PUBLIC_URL}}/manual`，登录框里密码填密钥，用户名随意；页面上可以切换中文、日本語、English。

在命令行下载 PDF 或全部打包：

```bash
curl -H "Authorization: Bearer <你的密钥>" "{{PUBLIC_URL}}/manual?format=pdf&lang=zh" -o api-manual.zh.pdf
curl -H "Authorization: Bearer <你的密钥>" "{{PUBLIC_URL}}/manual?format=zip" -o api-manual.zip
```

`format` 可选 `html`（默认）、`pdf`、`md`、`zip`（三种语言的网页版、PDF 和 Markdown）；`lang` 可选 `zh`、`ja`、`en`，不写时网页版按浏览器的语言，PDF 和 Markdown 为中文。

## 可用模型

以 2026-12-25 为准，下表不会自动更新，实时列表用 `client.models.list()` 或 `GET /v1/models` 查看（模型增减后立即反映）。模型名要写全，包括冒号后面的部分。

| 模型名 | 类型 | 上下文 | 说明 |
|---|---|---|---|
| `qwen2.5:72b-instruct-q4_K_M` | 文本 | 32768 | 最强的文本模型，4-bit 量化 |
| `qwen2.5:7b-instruct-fp16` | 文本 | 32768 | 通用对话，速度快 |
| `uniner-7b-type` | NER | 2048 | UniNER，固定的问答格式，见下文 |
| `gollie-7b-tf` | 信息抽取 | 16384 | GoLLIE，按标注指南做抽取，只能用补全接口，见下文 |
| `opt-6.7b` | 基座（续写） | 2048 | OPT-6.7B，原始精度，没有做过指令微调，见下文 |
| `qwen2.5vl:7b-fp16` | 看图 | 32768 | Qwen2.5-VL-7B，原始精度 |
| `qwen2.5vl:72b` | 看图 | 32768 | Qwen2.5-VL-72B，4-bit 量化 |
| `qwen3-vl:8b-instruct-bf16` | 看图 | 32768 | Qwen3-VL-8B，原始精度 |
| `qwen3.5:27b` | 看图、思考 | 32768 | Qwen3.5-27B，4-bit 量化，默认先思考再回答 |
| `gemma4:31b` | 看图、思考 | 32768 | Gemma 4 31B，4-bit 量化，默认先思考再回答 |
| `llama3.2-vision:11b-instruct-fp16` | 看图 | 32768 | Llama-3.2-11B-Vision，原始精度 |
| `llava:13b-v1.6-vicuna-fp16` | 看图 | 4096 | LLaVA-1.6-13B，原始精度 |
| `minicpm-v:8b-2.6-fp16` | 看图 | 32768 | MiniCPM-V-2.6，原始精度 |
| `ministral-3-3b-instruct-2512` | 看图 | 32768 | Ministral 3 3B，官方 BF16 版 |
| `ministral-3-8b-instruct-2512` | 看图 | 32768 | Ministral 3 8B，官方 BF16 版 |
| `ministral-3-14b-instruct-2512` | 看图 | 32768 | Ministral 3 14B，4-bit 量化 |
| `mistral-small-3.2-24b-instruct-2506` | 看图 | 32768 | Mistral Small 3.2 24B，4-bit 量化 |
| `mistral-7b-instruct-v0.3` | 文本 | 32768 | Mistral-7B-Instruct-v0.3，原始精度，NER 论文常用的 baseline |

- “上下文”是输入加输出的 token 上限，图片也算在内。输入超长时返回 400，见“超长输入”。
- `GET /llms_list` 会返回每个模型的上下文长度和默认参数。
- 列表里如果有名字以 `-yarn` 结尾的模型，是管理员用 YaRN 把上下文扩展得更长的版本。它对短文本的输出和原模型会略有不同，同一个实验不要混用。
- Mistral 系列的 `ministral-3-*` 和 `mistral-small-3.2-*` 用官方对话模板：请求里没有 system 消息时，会自动加上一段约 550 token 的默认 system 提示（"You are Ministral…"）。做 baseline 时建议自己传 system 消息。
- Mistral 系列的权重放在实验室共享盘上，一段时间没人用之后，第一次请求要先加载约 0.5～1.5 分钟，比其他模型慢。
- 目前没有向量（embedding）模型，`/v1/embeddings` 暂时用不了。
- 写论文时请注明量化方式：标“4-bit 量化”的是 Ollama 的 Q4_K_M 版本，分数可能比原版权重略低。
- 需要新模型请联系管理员。

## 输入图片

看图模型用 OpenAI 的 `image_url` 格式，图片转成 base64 的 data URI 放进去。请传 base64，不要传图片网址。一条消息里可以放多张图。

```python
import base64

def image_part(path):
    data = base64.b64encode(open(path, "rb").read()).decode()
    mime = "image/png" if path.endswith(".png") else "image/jpeg"
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}

resp = client.chat.completions.create(
    model="qwen2.5vl:7b-fp16",
    temperature=0,
    messages=[{"role": "user", "content": [
        {"type": "text", "text": "Extract named entities (PER, LOC, ORG, MISC) from the tweet, "
                                 "using the image as context. Answer only JSON: "
                                 '[{"entity": ..., "type": ...}].\n'
                                 "Tweet: Finally got it running on my MacBook in Tokyo!"},
        image_part("tweet_image.jpg"),
    ]}],
)
print(resp.choices[0].message.content)
```

用 Ollama 原生接口时，图片放在消息的 `images` 里，是不带前缀的 base64 字符串列表：

```python
import base64, requests

img = base64.b64encode(open("tweet_image.jpg", "rb").read()).decode()
r = requests.post(
    "{{PUBLIC_URL}}/api/chat",
    headers={"Authorization": "Bearer <你的密钥>"},
    json={"model": "qwen2.5vl:7b-fp16", "stream": False,
          "options": {"temperature": 0},
          "messages": [{"role": "user", "content": "Describe this image.", "images": [img]}]},
    timeout=960,
)
print(r.json()["message"]["content"])
```

模型有时会用 Markdown 代码块把 JSON 包起来，解析前先去掉 `` ``` `` 和 `json` 标记。

## 关闭思考

`qwen3.5:27b` 和 `gemma4:31b` 默认会先输出一段思考过程再回答，更慢、生成的 token 也更多。做抽取、分类这类任务时一般关掉：

- OpenAI 接口：传 `reasoning_effort="none"`
- 原生接口（`/api/chat`、`/api/generate`）：传 `"think": false`

```python
resp = client.chat.completions.create(
    model="qwen3.5:27b",
    reasoning_effort="none",
    messages=[{"role": "user", "content": "1+1=? Answer with a number only."}],
)
```

不关时，答案在 `message.content`，思考过程在 `message.reasoning`。

## UniNER 和 GoLLIE

**UniNER（`uniner-7b-type`）** 用固定的两轮对话：先给文本，再问一个实体类型。每次只能问一种类型，输出是 JSON 列表。服务端已经配好对话模板。请传 `temperature=0`：`/v1` 接口不传时按 1 处理，结果会随机变化。

```python
resp = client.chat.completions.create(
    model="uniner-7b-type",
    messages=[
        {"role": "user", "content": "Text: Alice moved from Paris to Kyoto to work at Nintendo."},
        {"role": "assistant", "content": "I've read this text."},
        {"role": "user", "content": "What describes location in the text?"},
    ],
    temperature=0,
)
print(resp.choices[0].message.content)   # 例如 ["Paris", "Kyoto"]
```

上下文只有 2048 token，长文本请先切分。超长时返回 400，见“超长输入”。

**GoLLIE（`gollie-7b-tf`）** 的输入是 Python 代码形式的标注指南加文本，模型续写出结果。服务端不套任何模板，请用补全接口 `/v1/completions`（`client.completions.create`）或 `/api/generate`，把完整 prompt 原样传进去。prompt 的写法见 [GoLLIE 官方仓库](https://github.com/hitz-zentroa/GoLLIE)。

## OPT-6.7B

`opt-6.7b` 是基座模型，只会续写，不会按指令回答。请用补全接口，把任务写成续写的形式，通常要带几个示例（few-shot）：

```python
resp = client.completions.create(
    model="opt-6.7b",
    prompt="Text: Alice met Bob in Paris.\nLocations: Paris\n\n"
           "Text: Ken works in Kyoto.\nLocations:",
    max_tokens=20, temperature=0, stop=["\n"],
)
print(resp.choices[0].text)
```

上下文只有 2048 token，few-shot 示例放不下时请减少示例数，见“超长输入”。

## 超长输入

输入超过模型的上下文长度时，请求直接返回 400，不会生成，也不会截断。错误信息里有实际的 token 数和上限：

```json
{"error": {"message": "input too long: 2823 tokens, but the context length of 'uniner-7b-type' is 2048 tokens ...",
           "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded",
           "prompt_tokens": 2823, "context_length": 2048}}
```

OpenAI SDK 会抛出 `BadRequestError`，不会自动重试，可以这样处理：

```python
from openai import BadRequestError

try:
    resp = client.chat.completions.create(model="uniner-7b-type", messages=messages, temperature=0)
except BadRequestError as e:
    if e.code != "context_length_exceeded":
        raise
    print("输入超长：", e.body["prompt_tokens"], "上限：", e.body["context_length"])
```

原生接口 `/api/chat`、`/api/generate` 返回同样的信息，只是 `error` 是字符串，`code`、`prompt_tokens`、`context_length` 和它并列。

- **处理办法**：拆分文本，减少 few-shot 示例，或换上下文更长的模型。
- **给输出留位置**：上下文由输入和输出共用。输入放得下、但生成时写满了不会报错，而是丢掉前面的内容后继续生成。所以输入长度加 `max_tokens` 不要超过上下文长度。
- **对比多个模型时**，按其中最小的上下文来设计 prompt 和示例数，否则有的模型跑得了、有的报错，比较不公平。
- **检查旧结果**：2026-12-18 之前超长的输入会被悄悄截断，丢掉前面的内容，不报错。旧结果里 `usage.prompt_tokens` 比预期少很多的（上下文 32768 的模型通常正好是 16386）就是被截断过，建议重跑。

## 参数和限制

| 项目 | 规则 |
|---|---|
| 上下文长度 | 最多 32768 token，部分模型更短，见“可用模型”表 |
| 输出长度 | `max_tokens` 最大 8192，不传时按 8192 处理。建议按任务传一个合适的值 |
| 单次请求时长 | 最长 900 秒，超时返回 504 |
| 可复现 | 传 `temperature=0`，需要时再传 `seed` |
| 不传采样参数时 | `/v1` 接口的 `temperature` 和 `top_p` 都按 1 处理，结果每次不同；原生接口用模型自己的默认值（`/llms_list` 的 `parameters`）。做实验请始终明确传值 |
| 流式输出 | 支持，`stream=True` |
| 不要传的参数 | `num_ctx`、`num_batch` 这类加载参数：值和卡上的不一样时模型会重新加载，所有人都要等。`keep_alive` 会被忽略 |
| 不开放的接口 | 下载、删除模型等管理接口，返回 403 |

模型 2 分钟没人用就会自动卸载，下次调用要重新加载：7B 几秒，72B 约 10 秒。所以一批任务里第一个请求会慢一些，这是正常的。

## 排队和优先级

服务器有两张 GPU。每张卡同一时刻只跑一个模型，最多同时处理 4 个请求，其余请求排队。

- **按密钥级别排队**：级别高的先执行，同级别先到先执行。高级别只插队，不会打断正在跑的请求。
- **换模型要等**：一张卡要先把当前模型的请求跑完，才会换成别的模型。为了避免来回换，刚换上的模型会优先连续处理一段时间，通常不超过 1 分钟：这段时间里，同级别、用这个模型的请求可以先于更早到的其他模型请求执行。不同模型的请求交替发，会互相拖慢。
- **与别人共用**：服务器上的其他程序占着某张卡时，这张卡不会分给本服务。两张卡都被占着时，请求先排队，卡空出来就执行；等了 60 秒仍没有卡，返回 503。
- **排队上限**：排队超过 300 秒返回 503，带 `Retry-After: 30`。

| 级别 | 值 | 用途 | 可微调 |
|---|---|---|---|
| `DAILY_RESEARCH` | 1 | 日常研究 | |
| `THESIS` | 2 | 毕业论文 | |
| `DOMESTIC_CONFERENCE` | 3 | 国内学会 | ✓ |
| `INTERNATIONAL_CONFERENCE` | 4 | 国际学会 | ✓ |
| `SPECIAL` | 5 | 特殊级别 | ✓ |
| `URGENT` | 6 | 加急 | ✓ |

截稿等情况需要临时提高级别，请联系管理员。

## 批量任务

跑数据集时请按下面的方式写，对自己快，对别人也友好：

1. **一次只跑一个模型**：跑完一个模型的全部数据再换下一个。
2. **并发 4〜8**：两张卡一共 8 个并行位置，再多只会排队，不会更快。
3. **遇到 502、503、504 退避重试**：OpenAI SDK 设了 `max_retries` 就会自动重试，并遵守 `Retry-After`。自己写 HTTP 请求时请用指数退避，不要立即重试。
4. **边跑边存结果**：中断后从断点继续，不用从头再跑。

```python
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import BadRequestError, OpenAI

client = OpenAI(base_url="{{PUBLIC_URL}}/v1",
                api_key="<你的密钥>", max_retries=8, timeout=960)
out = Path("pred.jsonl")
done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()

def run(item):
    try:
        resp = client.chat.completions.create(
            model="qwen2.5vl:7b-fp16", temperature=0, max_tokens=512,
            messages=item["messages"],
        )
    except BadRequestError as e:   # 输入超长等，重试没用：记下来，继续跑后面的
        return {"id": item["id"], "error": e.code or str(e)}
    return {"id": item["id"], "output": resp.choices[0].message.content}

items = [x for x in map(json.loads, open("test.jsonl")) if x["id"] not in done]
with ThreadPoolExecutor(max_workers=6) as pool, out.open("a") as f:
    for result in pool.map(run, items):
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()
```

## 错误码

| 状态码 | 含义 | 怎么办 |
|---|---|---|
| 400，`code` 为 `context_length_exceeded` | 输入超过模型的上下文长度 | 缩短或拆分输入，见“超长输入” |
| 400，其他 | 参数有误 | 看返回的错误信息 |
| 401 | 没带密钥或密钥无效 | 检查密钥和请求头 |
| 403 | 调用了不开放的管理接口 | 不要调用 `/api/pull`、`/api/delete` 等 |
| 404 | 模型不存在（或是别人的微调模型） | 检查模型名，要写全 |
| 500，`code` 为 `gpu_error` | 服务器访问不了 GPU | 联系管理员 |
| 500，提示 `token repeat limit reached` | 模型一直重复同样的内容，被中止 | 修改 prompt，或减小 `max_tokens` |
| 502 | 后端出错 | 稍后重试 |
| 503 | GPU 都被服务器上的其他程序占用，等了 60 秒仍没空出来；或排队超过 300 秒 | 按 `Retry-After` 等待后重试 |
| 504 | 生成超过 900 秒 | 减小 `max_tokens` 或缩短输入 |

## 查看用量

`GET /key_info` 返回自己密钥的信息（示例数值）：

```json
{"id": "540f31dea3b17228", "name": "yourname", "level": "INTERNATIONAL_CONFERENCE",
 "level_label": "国际学会", "priority": 4, "registered_at": "2026-12-16T15:33:53+09:00",
 "request_count": 120, "llm_call_count": 98, "last_used_at": "2026-12-16T18:02:11+09:00"}
```

`request_count` 是所有请求数，`llm_call_count` 是其中实际调用了模型的次数。

## 微调

服务支持 LoRA 微调（级别 3 及以上），训练好的模型只有自己的密钥能调用。目前还没有开放可微调的基座模型（`GET /v1/fine_tuning/bases` 返回空列表），需要时请联系管理员。开放后的流程是：上传 JSONL 训练数据 → 创建任务 → 查看进度 → 用返回的模型名调用，接口与 OpenAI 的 fine-tuning API 相同。

## 接口一览

| 接口 | 说明 |
|---|---|
| `POST /v1/chat/completions` | 对话（OpenAI 兼容），排队执行 |
| `POST /v1/completions` | 补全（OpenAI 兼容），排队执行 |
| `POST /api/chat`、`/api/generate` | Ollama 原生接口，排队执行 |
| `GET /v1/models`、`/api/tags` | 可用模型列表 |
| `GET /llms_list` | 可用模型列表，带上下文长度和默认参数 |
| `GET /key_info` | 自己密钥的信息和用量 |
| `GET /manual` | 本手册。`?format=` 可选 `html`（默认）、`pdf`、`md`、`zip`，`&lang=` 可选 `zh`、`ja`、`en` |
| `GET /health` | 服务状态，不需要密钥 |
| `/v1/files`、`/v1/fine_tuning/...`、`/ft/...` | 微调相关，目前未开放基座 |
