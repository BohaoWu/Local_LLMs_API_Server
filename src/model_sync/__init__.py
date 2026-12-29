"""模型同步：持续扫描 config.yaml，下载其中列出但本地还没有的模型。

config.yaml 格式：
  models:
    - local:mistralai/Ministral-3-8B-Instruct-2512-GGUF/v1.0   # 共享盘上的 GGUF，Ollama 直接读共享盘，不占本地盘
    - local:Universal-NER/UniNER-7B-type/v1.0     # 共享盘上的 HF 权重，转 GGUF 后导入本地盘（需 ALLOW_LOCAL_MODELS=1）
    - hf:Universal-NER/UniNER-7B-type@refs/pr/2   # HF 仓库，下载、转换到本地盘（需 ALLOW_LOCAL_MODELS=1）
    - qwen3:8b                                    # Ollama 仓库，ollama pull 到本地盘（需 ALLOW_LOCAL_MODELS=1）

finetune.bases 中的可微调基座（见 finetune/__init__.py）也会一并导入。
本地盘不再存放新模型：要往本地盘下载或转换的条目默认跳过（sync.log 里说明），设 ALLOW_LOCAL_MODELS=1 才导入；已导入的不受影响。
local: 条目指向 LOCAL_MODELS_DIR 下的目录或 .gguf 文件：
  - 有 GGUF 时，Ollama 的 blobs 目录里只放指向共享盘的链接（share_blobs.py）。目录里只能有一个模型（分片算一个），
    可带一个文件名含 mmproj 的视觉投影文件；有多个量化版本时把条目写到具体的 .gguf 文件。
  - 只有 HF 权重（safetensors 或 pytorch_model*.bin）时先转 GGUF 再导入，结果在本地盘。
local: 条目可以在模型放到共享盘之前就写上：目录出现并且文件与 .lab-data-manifest.json 一致后自动导入。
hf: 和 local: 条目导入后的模型名都为仓库名小写（如 uniner-7b-type），去掉末尾的 -GGUF；@ 后为可选的分支/revision。
OPT 用 convert_extra.py 转换，其余用 llama.cpp 自带的脚本，说明见该文件开头。
每个模型有一个配置文件 modelfiles/<模型名>.Modelfile（上下文长度、采样参数、模板等，见 model_config.py）：
没有时按模型现有参数自动生成，修改后自动应用到 Ollama 中的模型（见 config_sync.py），不用重新下载或导入。

用法：python -m model_sync（在 src 目录下运行，或把 src 加入 PYTHONPATH）

环境变量：
  CONFIG_FILE     配置文件路径，默认 /app/config.yaml
  SCAN_INTERVAL   扫描间隔（秒），默认 30
  LOCK_FILE       防重复启动的锁文件，默认 /tmp/sync_models.lock
  MODELFILES_DIR  模型配置文件所在目录，默认 src/modelfiles
  MODEL_CONFIG_STATE  记录已应用配置的文件，默认 /root/.ollama/model-config-state.json
  HF_IMPORT_DIR   HF 模型下载临时目录，导入成功后删除，默认 /root/.ollama/hf-import
  HF_ENDPOINT     HF 地址，默认 https://huggingface.co（可设为镜像站）
  HF_TOKEN        访问受限仓库时使用
  LOCAL_MODELS_DIR  实验室共享模型目录（只读），默认 /mnt/lab-data/models
  OLLAMA_MODELS   Ollama 的模型目录（链接放在其中的 blobs 下），默认 /root/.ollama/models
  ALLOW_LOCAL_MODELS  为 1 时才往本地盘下载、转换模型
"""
