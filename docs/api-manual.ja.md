# 研究室ローカル LLM API 利用マニュアル

研究室メンバー向けです。サービスは研究室サーバーの GPU 2 枚で動いており、リクエストやデータが外部に送られることはありません。API は OpenAI 互換なので、ChatGPT を呼んでいたコードは URL・キー・モデル名を変えるだけで使えます。

| 項目 | 内容 |
|---|---|
| URL | `{{PUBLIC_URL}}` |
| OpenAI SDK の base_url | `{{PUBLIC_URL}}/v1` |
| API キー | 管理者に申請してください（1 人 1 つ）。他人と共有したり、git にコミットするコードに書いたりしないでください |
| キーの渡し方 | `Authorization: Bearer <キー>` または `X-API-Key: <キー>` |
| 最新版マニュアル | ブラウザで `{{PUBLIC_URL}}/manual` を開き、ログイン画面のパスワードにキーを入力（ユーザー名は任意）。PDF などのダウンロードは「最新マニュアルの入手」を参照 |

## クイックスタート

`pip install openai` を実行してから：

```python
from openai import OpenAI

client = OpenAI(
    base_url="{{PUBLIC_URL}}/v1",
    api_key="<あなたのキー>",
    max_retries=8,      # 混雑時は自動でバックオフ再試行（「大量処理」を参照）
    timeout=960,
)

resp = client.chat.completions.create(
    model="qwen2.5:7b-instruct-fp16",
    messages=[{"role": "user", "content": "一文で自己紹介してください"}],
    temperature=0,
)
print(resp.choices[0].message.content)
```

Python を使わない場合は curl で：

```bash
curl {{PUBLIC_URL}}/v1/chat/completions \
  -H "Authorization: Bearer <あなたのキー>" \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen2.5:7b-instruct-fp16",
       "messages": [{"role": "user", "content": "こんにちは"}]}'
```

キーの確認：`curl {{PUBLIC_URL}}/key_info -H "Authorization: Bearer <あなたのキー>"` を実行すると、名前・レベル・利用回数が返ります。

## 最新マニュアルの入手

マニュアルはサービスの更新に合わせて変わるので、サーバー上のものを最新版としてください。ブラウザで `{{PUBLIC_URL}}/manual` を開き、ログイン画面のパスワードにキーを入力します（ユーザー名は任意）。ページ上で中文・日本語・English を切り替えられます。

コマンドラインで PDF や一式をダウンロードする場合：

```bash
curl -H "Authorization: Bearer <あなたのキー>" "{{PUBLIC_URL}}/manual?format=pdf&lang=ja" -o api-manual.ja.pdf
curl -H "Authorization: Bearer <あなたのキー>" "{{PUBLIC_URL}}/manual?format=zip" -o api-manual.zip
```

`format` は `html`（既定）、`pdf`、`md`、`zip`（3 言語の Web 版・PDF・Markdown 一式）です。`lang` は `zh`、`ja`、`en` で、省略すると Web 版はブラウザの言語、PDF と Markdown は中国語になります。

## 利用できるモデル

2026-12-25 時点の一覧です。この表は自動更新されません。リアルタイムの一覧は `client.models.list()` または `GET /v1/models` で確認してください（モデルの追加・削除がすぐに反映されます）。モデル名はコロン以降も含めて正確に書いてください。

| モデル名 | 種類 | コンテキスト | 説明 |
|---|---|---|---|
| `qwen2.5:72b-instruct-q4_K_M` | テキスト | 32768 | 最も高性能なテキストモデル、4-bit 量子化 |
| `qwen2.5:7b-instruct-fp16` | テキスト | 32768 | 汎用チャット、高速 |
| `uniner-7b-type` | NER | 2048 | UniNER。決まった質問形式で使う（後述） |
| `gollie-7b-tf` | 情報抽取 | 16384 | GoLLIE。アノテーションガイドラインに沿って抽出。補完 API のみ（後述） |
| `opt-6.7b` | ベース（続きの生成） | 2048 | OPT-6.7B、元の精度。指示チューニングなし（後述） |
| `qwen2.5vl:7b-fp16` | 画像入力 | 32768 | Qwen2.5-VL-7B、元の精度 |
| `qwen2.5vl:72b` | 画像入力 | 32768 | Qwen2.5-VL-72B、4-bit 量子化 |
| `qwen3-vl:8b-instruct-bf16` | 画像入力 | 32768 | Qwen3-VL-8B、元の精度 |
| `qwen3.5:27b` | 画像入力・思考 | 32768 | Qwen3.5-27B、4-bit 量子化。既定では思考してから回答 |
| `gemma4:31b` | 画像入力・思考 | 32768 | Gemma 4 31B、4-bit 量子化。既定では思考してから回答 |
| `llama3.2-vision:11b-instruct-fp16` | 画像入力 | 32768 | Llama-3.2-11B-Vision、元の精度 |
| `llava:13b-v1.6-vicuna-fp16` | 画像入力 | 4096 | LLaVA-1.6-13B、元の精度 |
| `minicpm-v:8b-2.6-fp16` | 画像入力 | 32768 | MiniCPM-V-2.6、元の精度 |
| `ministral-3-3b-instruct-2512` | 画像入力 | 32768 | Ministral 3 3B、公式 BF16 版 |
| `ministral-3-8b-instruct-2512` | 画像入力 | 32768 | Ministral 3 8B、公式 BF16 版 |
| `ministral-3-14b-instruct-2512` | 画像入力 | 32768 | Ministral 3 14B、4-bit 量子化 |
| `mistral-small-3.2-24b-instruct-2506` | 画像入力 | 32768 | Mistral Small 3.2 24B、4-bit 量子化 |
| `mistral-7b-instruct-v0.3` | テキスト | 32768 | Mistral-7B-Instruct-v0.3、元の精度。NER 論文でよく使われる baseline |

- 「コンテキスト」は入力と出力を合わせたトークン数の上限で、画像も含みます。入力が長すぎると 400 を返します（「長すぎる入力」を参照）。
- `GET /llms_list` は各モデルのコンテキスト長と既定パラメータも返します。
- 一覧に `-yarn` で終わる名前のモデルがあれば、管理者が YaRN でコンテキストを延ばした版です。短いテキストでも元のモデルと出力が少し変わるため、同じ実験で混ぜて使わないでください。
- Mistral 系の `ministral-3-*` と `mistral-small-3.2-*` は公式のチャットテンプレートを使います。リクエストに system メッセージがないと、約 550 トークンの既定の system プロンプト（"You are Ministral…"）が自動で入ります。baseline として使う場合は system メッセージを自分で指定してください。
- Mistral 系の重みは研究室の共有ディスクにあるため、しばらく使われていないと最初のリクエストで読み込みに 0.5〜1.5 分ほどかかり、他のモデルより遅くなります。
- 現在、埋め込み（embedding）モデルはないため、`/v1/embeddings` は使えません。
- 論文では量子化について明記してください。「4-bit 量子化」は Ollama の Q4_K_M 版で、元の重みよりスコアがやや低くなることがあります。
- 新しいモデルが必要な場合は管理者に連絡してください。

## 画像の入力

画像入力モデルには OpenAI の `image_url` 形式を使い、画像を base64 の data URI にして渡します。画像の URL ではなく base64 で渡してください。1 つのメッセージに複数枚の画像を入れられます。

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

Ollama ネイティブ API では、画像はメッセージの `images` に入れます（プレフィックスなしの base64 文字列のリスト）：

```python
import base64, requests

img = base64.b64encode(open("tweet_image.jpg", "rb").read()).decode()
r = requests.post(
    "{{PUBLIC_URL}}/api/chat",
    headers={"Authorization": "Bearer <あなたのキー>"},
    json={"model": "qwen2.5vl:7b-fp16", "stream": False,
          "options": {"temperature": 0},
          "messages": [{"role": "user", "content": "Describe this image.", "images": [img]}]},
    timeout=960,
)
print(r.json()["message"]["content"])
```

モデルが JSON を Markdown のコードブロックで囲むことがあります。パースする前に `` ``` `` と `json` を取り除いてください。

## 思考をオフにする

`qwen3.5:27b` と `gemma4:31b` は既定で思考過程を出力してから回答するため、遅く、生成トークンも多くなります。抽出や分類のようなタスクでは通常オフにします：

- OpenAI API：`reasoning_effort="none"` を渡す
- ネイティブ API（`/api/chat`、`/api/generate`）：`"think": false` を渡す

```python
resp = client.chat.completions.create(
    model="qwen3.5:27b",
    reasoning_effort="none",
    messages=[{"role": "user", "content": "1+1=? Answer with a number only."}],
)
```

オンのままの場合、回答は `message.content`、思考過程は `message.reasoning` に入ります。

## UniNER と GoLLIE

**UniNER（`uniner-7b-type`）** は決まった 2 ターンの対話で使います。まずテキストを渡し、次にエンティティタイプを 1 つ質問します。1 回の質問で 1 タイプのみで、出力は JSON リストです。対話テンプレートはサーバー側で設定済みです。`temperature=0` は必ず渡してください。`/v1` の API では省略すると 1 として扱われ、結果が毎回変わります。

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
print(resp.choices[0].message.content)   # 例：["Paris", "Kyoto"]
```

コンテキストは 2048 トークンしかないので、長いテキストは先に分割してください。長すぎる場合は 400 を返します（「長すぎる入力」を参照）。

**GoLLIE（`gollie-7b-tf`）** の入力は、Python コード形式のアノテーションガイドラインとテキストで、モデルが続きを書いて結果を出力します。サーバー側ではテンプレートを一切適用しないので、補完 API `/v1/completions`（`client.completions.create`）または `/api/generate` に完全なプロンプトをそのまま渡してください。プロンプトの書き方は [GoLLIE 公式リポジトリ](https://github.com/hitz-zentroa/GoLLIE) を参照してください。

## OPT-6.7B

`opt-6.7b` はベースモデルで、文章の続きを書くだけで指示には従いません。補完 API を使い、タスクを「続きを書く」形にしてください。通常はいくつか例を付けます（few-shot）：

```python
resp = client.completions.create(
    model="opt-6.7b",
    prompt="Text: Alice met Bob in Paris.\nLocations: Paris\n\n"
           "Text: Ken works in Kyoto.\nLocations:",
    max_tokens=20, temperature=0, stop=["\n"],
)
print(resp.choices[0].text)
```

コンテキストは 2048 トークンしかないので、few-shot の例が収まらない場合は例を減らしてください（「長すぎる入力」を参照）。

## 長すぎる入力

入力がモデルのコンテキスト長を超えると、リクエストは 400 を返します。生成も切り捨ても行いません。エラーには実際のトークン数と上限が含まれます：

```json
{"error": {"message": "input too long: 2823 tokens, but the context length of 'uniner-7b-type' is 2048 tokens ...",
           "type": "invalid_request_error", "param": "messages", "code": "context_length_exceeded",
           "prompt_tokens": 2823, "context_length": 2048}}
```

OpenAI SDK では `BadRequestError` が発生し、自動再試行は行われません。次のように処理できます：

```python
from openai import BadRequestError

try:
    resp = client.chat.completions.create(model="uniner-7b-type", messages=messages, temperature=0)
except BadRequestError as e:
    if e.code != "context_length_exceeded":
        raise
    print("入力が長すぎます：", e.body["prompt_tokens"], "上限：", e.body["context_length"])
```

ネイティブ API の `/api/chat` と `/api/generate` も同じ情報を返しますが、`error` は文字列で、`code`、`prompt_tokens`、`context_length` はそれと同じ階層にあります。

- **対処方法**：テキストを分割する、few-shot の例を減らす、またはコンテキストの長いモデルを使ってください。
- **出力の分を空けておく**：コンテキストは入力と出力で共有します。入力が収まっていても生成中にいっぱいになった場合はエラーにならず、前の部分を捨てて生成を続けます。入力の長さと `max_tokens` の合計がコンテキスト長を超えないようにしてください。
- **複数のモデルを比較する場合**は、最も短いコンテキストに合わせてプロンプトと例の数を決めてください。そうしないと一部のモデルだけエラーになり、公平な比較になりません。
- **以前の結果の確認**：2026-12-18 より前は、長すぎる入力の前の部分がエラーなしで切り捨てられていました。以前の結果で `usage.prompt_tokens` が想定よりかなり少ないもの（コンテキスト 32768 のモデルでは通常ちょうど 16386）は切り捨てられているので、再実行をおすすめします。

## パラメータと制限

| 項目 | ルール |
|---|---|
| コンテキスト長 | 最大 32768 トークン。より短いモデルもある（「利用できるモデル」の表を参照） |
| 出力長 | `max_tokens` は最大 8192。省略時は 8192 として扱う。タスクに合った値を渡すことを推奨 |
| 1 リクエストの時間 | 最長 900 秒。超えると 504 |
| 再現性 | `temperature=0` を渡し、必要なら `seed` も渡す |
| サンプリングパラメータの省略時 | `/v1` の API では `temperature` と `top_p` がどちらも 1 になり、結果が毎回変わる。ネイティブ API ではモデルの既定値（`/llms_list` の `parameters`）を使う。実験では必ず明示する |
| ストリーミング | 対応、`stream=True` |
| 渡さないでほしいパラメータ | `num_ctx`、`num_batch` などのロード時パラメータ。カード上の値と異なるとモデルが再ロードされ、全員が待たされる。`keep_alive` は無視される |
| 公開していない API | モデルのダウンロード・削除などの管理 API。403 を返す |

モデルは 2 分間使われないと自動でアンロードされ、次の呼び出しで再ロードされます（7B は数秒、72B は約 10 秒）。そのため、一連の処理の最初のリクエストだけ遅くなるのは正常です。

## 待ち行列と優先度

サーバーには GPU が 2 枚あります。各カードは同時に 1 つのモデルだけを動かし、同時に処理できるリクエストは最大 4 件で、残りは待ち行列に入ります。

- **キーのレベル順**：レベルの高いリクエストが先に実行され、同じレベルなら先着順です。高レベルは順番を追い越すだけで、実行中のリクエストを中断することはありません。
- **モデルの切り替えは待ちが発生**：カードは今のモデルのリクエストをすべて終えてから別のモデルに切り替えます。頻繁な切り替えを避けるため、切り替えた直後はしばらくの間（通常は 1 分以内）、同じモデルのリクエストを続けて処理します。この間は、同じレベルでそのモデルを使うリクエストが、先に届いた他のモデルのリクエストより先に実行されることがあります。異なるモデルへのリクエストを交互に送ると、互いに遅くなります。
- **他の利用者との共用**：サーバー上の他のプログラムがカードを使っている間、そのカードは本サービスに割り当てられません。2 枚とも使われている場合、リクエストは待ち行列に入り、カードが空き次第実行されます。60 秒待っても空かなければ 503 を返します。
- **待ち時間の上限**：300 秒を超えて待つと 503 と `Retry-After: 30` を返します。

| レベル | 値 | 用途 | ファインチューニング |
|---|---|---|---|
| `DAILY_RESEARCH` | 1 | 日常の研究 | |
| `THESIS` | 2 | 卒業・修士・博士論文 | |
| `DOMESTIC_CONFERENCE` | 3 | 国内学会 | ✓ |
| `INTERNATIONAL_CONFERENCE` | 4 | 国際学会 | ✓ |
| `SPECIAL` | 5 | 特別 | ✓ |
| `URGENT` | 6 | 緊急 | ✓ |

締め切り前などで一時的にレベルを上げたい場合は管理者に連絡してください。

## 大量処理

データセットを処理するときは、次のように書いてください。自分にとって速く、他の人にも迷惑がかかりません：

1. **一度に 1 つのモデルだけ**：1 つのモデルで全データを処理し終えてから次のモデルに移る。
2. **並列数は 4〜8**：GPU 2 枚で並列枠は合計 8 つ。それ以上増やしても待ち行列が伸びるだけで速くならない。
3. **502・503・504 はバックオフして再試行**：OpenAI SDK は `max_retries` を設定すれば `Retry-After` に従って自動で再試行する。自前で HTTP リクエストを書く場合は指数バックオフを使い、すぐに再試行しない。
4. **結果を逐次保存**：中断しても途中から再開でき、最初からやり直さずに済む。

```python
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from openai import BadRequestError, OpenAI

client = OpenAI(base_url="{{PUBLIC_URL}}/v1",
                api_key="<あなたのキー>", max_retries=8, timeout=960)
out = Path("pred.jsonl")
done = {json.loads(l)["id"] for l in out.open()} if out.exists() else set()

def run(item):
    try:
        resp = client.chat.completions.create(
            model="qwen2.5vl:7b-fp16", temperature=0, max_tokens=512,
            messages=item["messages"],
        )
    except BadRequestError as e:   # 入力が長すぎる場合など。再試行しても無駄なので記録して次へ
        return {"id": item["id"], "error": e.code or str(e)}
    return {"id": item["id"], "output": resp.choices[0].message.content}

items = [x for x in map(json.loads, open("test.jsonl")) if x["id"] not in done]
with ThreadPoolExecutor(max_workers=6) as pool, out.open("a") as f:
    for result in pool.map(run, items):
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
        f.flush()
```

## エラーコード

| ステータス | 意味 | 対処 |
|---|---|---|
| 400、`code` が `context_length_exceeded` | 入力がモデルのコンテキスト長を超えている | 入力を短くするか分割する（「長すぎる入力」を参照） |
| 400、その他 | パラメータの誤り | エラーメッセージを確認 |
| 401 | キーがない、または無効 | キーとリクエストヘッダーを確認 |
| 403 | 公開していない管理 API を呼んだ | `/api/pull`、`/api/delete` などは呼ばない |
| 404 | モデルが存在しない（または他人のファインチューニング済みモデル） | モデル名を正確に書いているか確認 |
| 500、`code` が `gpu_error` | サーバーが GPU にアクセスできない | 管理者に連絡 |
| 500、`token repeat limit reached` と表示 | モデルが同じ内容を繰り返し続けたため中止された | プロンプトを見直すか、`max_tokens` を小さくする |
| 502 | バックエンドのエラー | しばらくして再試行 |
| 503 | GPU が 2 枚ともサーバー上の他のプログラムに使われていて 60 秒待っても空かなかった、または 300 秒以上待った | `Retry-After` の秒数待ってから再試行 |
| 504 | 生成が 900 秒を超えた | `max_tokens` を減らすか入力を短くする |

## 利用状況の確認

`GET /key_info` は自分のキーの情報を返します（数値は例）：

```json
{"id": "540f31dea3b17228", "name": "yourname", "level": "INTERNATIONAL_CONFERENCE",
 "level_label": "国际学会", "priority": 4, "registered_at": "2026-12-16T15:33:53+09:00",
 "request_count": 120, "llm_call_count": 98, "last_used_at": "2026-12-16T18:02:11+09:00"}
```

`request_count` は全リクエスト数、`llm_call_count` はそのうち実際にモデルを呼び出した回数です。`level_label` は中国語で返ります。

## ファインチューニング

LoRA によるファインチューニング（レベル 3 以上）に対応しており、学習したモデルは自分のキーからしか呼び出せません。ただし、現在ファインチューニング可能なベースモデルはまだ公開していません（`GET /v1/fine_tuning/bases` は空のリストを返します）。必要な場合は管理者に連絡してください。公開後の流れは、JSONL の学習データをアップロード → ジョブを作成 → 進捗を確認 → 返されたモデル名で呼び出し、で、API は OpenAI の fine-tuning API と同じです。

## API 一覧

| エンドポイント | 説明 |
|---|---|
| `POST /v1/chat/completions` | チャット（OpenAI 互換）、待ち行列で実行 |
| `POST /v1/completions` | 補完（OpenAI 互換）、待ち行列で実行 |
| `POST /api/chat`、`/api/generate` | Ollama ネイティブ API、待ち行列で実行 |
| `GET /v1/models`、`/api/tags` | 利用できるモデルの一覧 |
| `GET /llms_list` | 利用できるモデルの一覧（コンテキスト長と既定パラメータ付き） |
| `GET /key_info` | 自分のキーの情報と利用状況 |
| `GET /manual` | このマニュアル。`?format=` は `html`（既定）、`pdf`、`md`、`zip`、`&lang=` は `zh`、`ja`、`en` |
| `GET /health` | サービスの状態（キー不要） |
| `/v1/files`、`/v1/fine_tuning/...`、`/ft/...` | ファインチューニング関連（ベースモデルは未公開） |
