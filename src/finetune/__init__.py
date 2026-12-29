"""LLM 微调：用户上传 JSONL，网关排队、找空闲 GPU 做 LoRA 训练，训练完导入 ollama 作为私有模型。

流程：
  POST /v1/files                上传训练集（校验格式）
  POST /v1/fine_tuning/jobs     创建任务，立即返回带日期标签的模型名，如 ft-qwen2.5-7b-instruct-alice-ner:20261105-1432
  manager 排队 -> 下载基座 HF 权重（缓存）-> 预留空闲 GPU -> 卸载该卡上的推理模型 -> 子进程训练（train.py）
          -> LoRA 合并进基座 -> GGUF -> ollama create（沿用基座的模板和参数）-> 冒烟测试 -> 释放 GPU
  注意：ollama 0.40 起不再支持 ADAPTER，每个微调模型都是一份完整权重（7B f16 约 15GB）
  POST /ft/<模型名>/v1/chat/completions 等   私有模型的专用调用接口，仅所有者可用

可微调的基座在 config.yaml 的 finetune.bases 中列出（model_sync 会同时把它导入 ollama）：
  finetune:
    bases:
      - hf:Qwen/Qwen2.5-7B-Instruct              # 首次使用时从 HF 下载权重到 FINETUNE_DIR/bases
      - local:Qwen/Qwen2.5-7B-Instruct/v1.0      # 直接读实验室共享目录 LOCAL_MODELS_DIR 中的权重，不下载
  同一仓库只能写一种（基座名都是仓库名小写，后写的覆盖先写的）。

环境变量：
  FINETUNE_DIR              数据目录（上传文件、基座缓存、任务目录、SQLite），默认 /root/.ollama/finetune
  FINETUNE_MIN_LEVEL        可微调的最低密钥级别，默认 DOMESTIC_CONFERENCE（国内学会）
  FINETUNE_MAX_FILE_MB      单个训练文件上限，默认 200
  FINETUNE_MAX_ACTIVE_JOBS  每个密钥同时排队/运行中的任务数上限，默认 2
  FINETUNE_MAX_HOURS        单任务最长训练时间（小时），超时终止，默认 24
  FINETUNE_GGUF_OUTTYPE     微调模型导出精度，默认 f16（可选 q8_0 等，见 convert_hf_to_gguf.py --outtype）
  LOCAL_MODELS_DIR          实验室共享模型目录（只读），默认 /mnt/lab-data/models
  TRAIN_PYTHON              训练用 Python（需 torch/transformers/peft），默认 /opt/train-venv/bin/python
"""
