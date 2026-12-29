# Lab local LLM API manual

For lab members. The service runs on the two GPUs of the lab server; requests and data never leave it. The API is OpenAI-compatible, so code that called ChatGPT works after changing the URL, the key and the model name.

| Item | Value |
|---|---|
| URL | `{{PUBLIC_URL}}` |
| OpenAI SDK base_url | `{{PUBLIC_URL}}/v1` |
| API key | Ask the administrator; one per person. Don't share it, and don't put it in code you commit to git |
| How to send it | `Authorization: Bearer <key>` or `X-API-Key: <key>` |
| Latest manual | Open `{{PUBLIC_URL}}/manual` in a browser and enter your key as the password; any username works. To download the PDF and more, see “Getting the latest manual” |

## Quick start

Run `pip install openai`, then:

```python
from openai import OpenAI

client = OpenAI(
    base_url="{{PUBLIC_URL}}/v1",
    api_key="<your key>",
    max_retries=8,      # back off and retry automatically when the server is busy (see "Batch jobs")
    timeout=960,
)

resp = client.chat.completions.create(
    model="qwen2.5:7b-instruct-fp16",
    messages=[{"role": "user", "content": "Introduce yourself in one sentence."}],
    temperature=0,
)
print(resp.choices[0].message.content)
```

Without Python, use curl:

```bash
curl {{PUBLIC_URL}}/v1/chat/completions \
  -H "Authorization: Bearer <your key>" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen2.5:7b-instruct-fp16",
       "messages": [{"role": "user", "content": "Hello"}]}'
```

To check your key, run `curl {{PUBLIC_URL}}/key_info -H "Authorization: Bearer <your key>"`. It returns your name, level and usage counts.

## Getting the latest manual

The manual changes as the service is updated, so treat the copy on the server as the current one. Open `{{PUBLIC_URL}}/manual` in a browser and enter your key as the password in the login prompt (any username works). You can switch between 中文, 日本語 and English on the page.

To download the PDF or everything as a zip from the command line:

```bash
curl -H "Authorization: Bearer <your key>" "{{PUBLIC_URL}}/manual?format=pdf&lang=en" -o api-manual.en.pdf
curl -H "Authorization: Bearer <your key>" "{{PUBLIC_URL}}/manual?format=zip" -o api-manual.zip
```

`format` is `html` (default), `pdf`, `md` or `zip` (the web page, PDFs and Markdown in all three languages). `lang` is `zh`, `ja` or `en`; without it the web page follows your browser's language, and the PDF and Markdown are in Chinese.

## Available models

As of 2026-12-25. This table isn't updated automatically. For the live list, use `client.models.list()` or `GET /v1/models`, which reflect added and removed models immediately. Write model names in full, including the part after the colon.

| Model | Kind | Context | Notes |
|---|---|---|---|
| `qwen2.5:72b-instruct-q4_K_M` | Text | 32768 | Strongest text model, 4-bit quantized |
| `qwen2.5:7b-instruct-fp16` | Text | 32768 | General chat, fast |
| `uniner-7b-type` | NER | 2048 | UniNER. Fixed question format (see below) |
| `gollie-7b-tf` | Information extraction | 16384 | GoLLIE. Extracts by annotation guidelines; completion API only (see below) |
| `opt-6.7b` | Base (continuation) | 2048 | OPT-6.7B, original precision. Not instruction-tuned (see below) |
| `qwen2.5vl:7b-fp16` | Vision | 32768 | Qwen2.5-VL-7B, original precision |
| `qwen2.5vl:72b` | Vision | 32768 | Qwen2.5-VL-72B, 4-bit quantized |
| `qwen3-vl:8b-instruct-bf16` | Vision | 32768 | Qwen3-VL-8B, original precision |
| `qwen3.5:27b` | Vision, thinking | 32768 | Qwen3.5-27B, 4-bit quantized; thinks before answering by default |
| `gemma4:31b` | Vision, thinking | 32768 | Gemma 4 31B, 4-bit quantized; thinks before answering by default |
| `llama3.2-vision:11b-instruct-fp16` | Vision | 32768 | Llama-3.2-11B-Vision, original precision |
| `llava:13b-v1.6-vicuna-fp16` | Vision | 4096 | LLaVA-1.6-13B, original precision |
| `minicpm-v:8b-2.6-fp16` | Vision | 32768 | MiniCPM-V-2.6, original precision |
| `ministral-3-3b-instruct-2512` | Vision | 32768 | Ministral 3 3B, official BF16 build |
| `ministral-3-8b-instruct-2512` | Vision | 32768 | Ministral 3 8B, official BF16 build |
| `ministral-3-14b-instruct-2512` | Vision | 32768 | Ministral 3 14B, 4-bit quantized |
| `mistral-small-3.2-24b-instruct-2506` | Vision | 32768 | Mistral Small 3.2 24B, 4-bit quantized |
| `mistral-7b-instruct-v0.3` | Text | 32768 | Mistral-7B-Instruct-v0.3, original precision; a common NER baseline |

- "Context" is the limit on input plus output tokens, images included. An input that is too long returns 400; see "Inputs that are too long".
- `GET /llms_list` also returns each model's context length and default parameters.
- A model whose name ends in `-yarn` is a version whose context the administrator has extended with YaRN. Its output differs slightly from the original even for short texts, so don't mix the two in one experiment.
- The Mistral models `ministral-3-*` and `mistral-small-3.2-*` use the official chat template: if a request has no system message, a default system prompt of about 550 tokens ("You are Ministral…") is added automatically. For baselines, pass your own system message.
- The Mistral weights live on the lab's shared disk, so after a period of no use the first request has to load the model first, which takes about 0.5–1.5 minutes, longer than for other models.
- There is no embedding model at the moment, so `/v1/embeddings` can't be used.
- In papers, state the quantization. "4-bit quantized" means Ollama's Q4_K_M build, which may score slightly below the original weights.
- Ask the administrator if you need another model.

## Sending images

Vision models take OpenAI's `image_url` format, with the image as a base64 data URI. Send base64, not an image URL. One message can hold several images.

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

With the native Ollama API, images go in the message's `images` field, as a list of base64 strings without the prefix:

```python
import base64, requests

img = base64.b64encode(open("tweet_image.jpg", "rb").read()).decode()
r = requests.post(
    "{{PUBLIC_URL}}/api/chat",
    headers={"Authorization": "Bearer <your key>"},
    json={"model": "qwen2.5vl:7b-fp16", "stream": False,
          "options": {"temperature": 0},
          "messages": [{"role": "user", "content": "Describe this image.", "images": [img]}]},
    timeout=960,
)
print(r.json()["message"]["content"])
```

Models sometimes wrap JSON in a Markdown code block. Strip the `` ``` `` and `json` markers before parsing.

## Turning off thinking

`qwen3.5:27b` and `gemma4:31b` write out their reasoning before answering by default, which is slower and generates more tokens. For tasks such as extraction or classification, you usually turn it off:

- OpenAI API: pass `reasoning_effort="none"`
- Native API (`/api/chat`, `/api/generate`): pass `"think": false`

```python
resp = client.chat.completions.create(
    model="qwen3.5:27b",
    reasoning_effort="none",
    messages=[{"role": "user", "content": "1+1=? Answer with a number only."}],
)
```

With thinking on, the answer is in `message.content` and the reasoning in `message.reasoning`.

## UniNER and GoLLIE

**UniNER (`uniner-7b-type`)** uses a fixed two-turn conversation: first give the text, then ask about one entity type. One type per question; the output is a JSON list. The chat template is already set on the server. Pass `temperature=0` yourself: the `/v1` API uses 1 if you omit it, and results vary from run to run.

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
print(resp.choices[0].message.content)   # e.g. ["Paris", "Kyoto"]
```

The context is only 2048 tokens; split long texts first. A text that is too long returns 400; see "Inputs that are too long".

**GoLLIE (`gollie-7b-tf`)** takes annotation guidelines written as Python code plus the text, and the model continues it with the result. The server applies no template, so send the full prompt unchanged to the completion API, `/v1/completions` (`client.completions.create`) or `/api/generate`. See the [GoLLIE repository](https://github.com/hitz-zentroa/GoLLIE) for how to write the prompt.

## OPT-6.7B

`opt-6.7b` is a base model: it continues text and doesn't follow instructions. Use the completion API and phrase the task as text to continue, usually with a few examples (few-shot):

```python
resp = client.completions.create(
    model="opt-6.7b",
    prompt="Text: Alice met Bob in Paris.\nLocations: Paris\n\n"
           "Text: Ken works in Kyoto.\nLocations:",
    max_tokens=20, temperature=0, stop=["\n"],
)
print(resp.choices[0].text)
```

The context is only 2048 tokens. If your few-shot examples don't fit, use fewer; see "Inputs that are too long".

## Inputs that are too long

If the input is longer than the model's context, the request returns 400. Nothing is generated and nothing is cut. The error gives the actual token count and the limit:

```json
{"error": {"message": "input too long: 2823 tokens, but the context length of 'uniner-7b-type' is 2048 tokens ...",
           "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded",
           "prompt_tokens": 2823, "context_length": 2048}}
```

The OpenAI SDK raises `BadRequestError` and doesn't retry. You can handle it like this:

```python
from openai import BadRequestError

try:
    resp = client.chat.completions.create(model="uniner-7b-type", messages=messages, temperature=0)
except BadRequestError as e:
    if e.code != "context_length_exceeded":
        raise
    print("Input too long:", e.body["prompt_tokens"], "limit:", e.body["context_length"])
```

The native API, `/api/chat` and `/api/generate`, returns the same information, but `error` is a string and `code`, `prompt_tokens` and `context_length` sit next to it.

- **What to do**: split the text, use fewer few-shot examples, or use a model with a longer context.
- **Leave room for the output**: input and output share the context. If the input fits but generation fills the context, there is no error: earlier content is dropped and generation continues. Keep the input length plus `max_tokens` within the context length.
- **When comparing models**, design the prompt and number of examples for the smallest context among them. Otherwise some models return errors and the comparison isn't fair.
- **Check older results**: before 2026-12-18, the beginning of an input that was too long was silently dropped with no error. In older results, a `usage.prompt_tokens` much lower than expected (usually exactly 16386 for a model with a context of 32768) means the input was cut, and we recommend rerunning it.

## Parameters and limits

| Item | Rule |
|---|---|
| Context length | Up to 32768 tokens, shorter for some models; see the table in "Available models" |
| Output length | `max_tokens` is capped at 8192 and treated as 8192 if omitted. Pass a value that fits the task |
| Request time | At most 900 seconds; after that you get 504 |
| Reproducibility | Pass `temperature=0`, and `seed` if needed |
| If you omit sampling parameters | The `/v1` API uses 1 for both `temperature` and `top_p`, so results vary; the native API uses the model's own defaults (`parameters` in `/llms_list`). Always set them explicitly in experiments |
| Streaming | Supported, `stream=True` |
| Parameters not to send | Load-time parameters such as `num_ctx` and `num_batch`: a value different from the one on the GPU reloads the model and makes everyone wait. `keep_alive` is ignored |
| Endpoints not available | Model management such as downloading and deleting models; returns 403 |

A model that nobody uses for 2 minutes is unloaded, and the next call loads it again: a few seconds for 7B, about 10 seconds for 72B. So it's normal for the first request of a batch to be slower.

## Queue and priority

The server has two GPUs. Each GPU runs one model at a time and handles up to 4 requests at once; the rest wait in the queue.

- **Ordered by key level**: higher levels run first, and requests at the same level run in arrival order. A higher level only moves ahead in the queue; it never interrupts a running request.
- **Switching models means waiting**: a GPU finishes all requests for its current model before switching to another. To avoid constant switching, a newly loaded model keeps the GPU for a while (usually up to a minute) as long as requests for it keep coming. During that time, requests for that model can run before earlier requests at the same level for other models. Alternating requests between different models slows both down.
- **Shared with others**: while another program on the server is using a GPU, that GPU isn't given to this service. If both GPUs are taken, your request waits in the queue and runs as soon as one is free; if none frees up within 60 seconds, you get 503.
- **Queue limit**: after 300 seconds in the queue you get 503 with `Retry-After: 30`.

| Level | Value | Use | Fine-tuning |
|---|---|---|---|
| `DAILY_RESEARCH` | 1 | Day-to-day research | |
| `THESIS` | 2 | Thesis | |
| `DOMESTIC_CONFERENCE` | 3 | Domestic conference | ✓ |
| `INTERNATIONAL_CONFERENCE` | 4 | International conference | ✓ |
| `SPECIAL` | 5 | Special | ✓ |
| `URGENT` | 6 | Urgent | ✓ |

To raise your level for a while, for example before a deadline, contact the administrator.

## Batch jobs

When running over a dataset, write your code like this. It's faster for you and fair to everyone else:

1. **One model at a time**: finish all the data with one model before moving to the next.
2. **4 to 8 concurrent requests**: the two GPUs have 8 slots in total; more only makes the queue longer, not faster.
3. **Back off and retry on 502, 503 and 504**: the OpenAI SDK retries automatically when `max_retries` is set, and honours `Retry-After`. If you write your own HTTP requests, use exponential backoff and don't retry immediately.
4. **Save results as you go**: after an interruption you can resume instead of starting over.

```python
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import BadRequestError, OpenAI

client = OpenAI(base_url="{{PUBLIC_URL}}/v1",
                api_key="<your key>", max_retries=8, timeout=960)
out = Path("pred.jsonl")
done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()

def run(item):
    try:
        resp = client.chat.completions.create(
            model="qwen2.5vl:7b-fp16", temperature=0, max_tokens=512,
            messages=item["messages"],
        )
    except BadRequestError as e:   # e.g. input too long; retrying won't help, so record it and go on
        return {"id": item["id"], "error": e.code or str(e)}
    return {"id": item["id"], "output": resp.choices[0].message.content}

items = [x for x in map(json.loads, open("test.jsonl")) if x["id"] not in done]
with ThreadPoolExecutor(max_workers=6) as pool, out.open("a") as f:
    for result in pool.map(run, items):
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()
```

## Error codes

| Status | Meaning | What to do |
|---|---|---|
| 400 with `code` `context_length_exceeded` | The input is longer than the model's context | Shorten or split the input; see "Inputs that are too long" |
| 400, other | Invalid parameters | Read the error message |
| 401 | Missing or invalid key | Check the key and the request header |
| 403 | Called a model management endpoint | Don't call `/api/pull`, `/api/delete` and similar |
| 404 | Model doesn't exist (or is someone else's fine-tuned model) | Check that the model name is complete |
| 500 with `code` `gpu_error` | The server can't access its GPUs | Contact the administrator |
| 500 with `token repeat limit reached` | The model kept repeating itself and was stopped | Change the prompt or lower `max_tokens` |
| 502 | Backend error | Retry later |
| 503 | Both GPUs taken by other programs on the server for 60 seconds, or queued for more than 300 seconds | Wait for `Retry-After` seconds, then retry |
| 504 | Generation took more than 900 seconds | Lower `max_tokens` or shorten the input |

## Checking your usage

`GET /key_info` returns information about your own key (example values):

```json
{"id": "540f31dea3b17228", "name": "yourname", "level": "INTERNATIONAL_CONFERENCE",
 "level_label": "国际学会", "priority": 4, "registered_at": "2026-12-16T15:33:53+09:00",
 "request_count": 120, "llm_call_count": 98, "last_used_at": "2026-12-16T18:02:11+09:00"}
```

`request_count` counts all requests; `llm_call_count` counts the ones that actually called a model. `level_label` is returned in Chinese.

## Fine-tuning

The service supports LoRA fine-tuning (level 3 and above), and a fine-tuned model can only be called with your own key. No base models are open for fine-tuning yet (`GET /v1/fine_tuning/bases` returns an empty list); contact the administrator if you need one. Once open, the flow is: upload JSONL training data → create a job → check progress → call the returned model name. The API is the same as OpenAI's fine-tuning API.

## Endpoints

| Endpoint | Description |
|---|---|
| `POST /v1/chat/completions` | Chat (OpenAI-compatible), queued |
| `POST /v1/completions` | Completion (OpenAI-compatible), queued |
| `POST /api/chat`, `/api/generate` | Native Ollama API, queued |
| `GET /v1/models`, `/api/tags` | Available models |
| `GET /llms_list` | Available models with context length and default parameters |
| `GET /key_info` | Your key's information and usage |
| `GET /manual` | This manual. `?format=` takes `html` (default), `pdf`, `md` or `zip`; `&lang=` takes `zh`, `ja` or `en` |
| `GET /health` | Service status, no key needed |
| `/v1/files`, `/v1/fine_tuning/...`, `/ft/...` | Fine-tuning (no base models open yet) |
