FROM ollama/ollama

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-venv curl ca-certificates tzdata \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN python3 -m venv /opt/gateway-venv \
    && /opt/gateway-venv/bin/pip install --no-cache-dir -r /tmp/requirements.txt

# llama.cpp 的 safetensors -> GGUF 转换工具（Ollama 已不再自行转换）
ARG LLAMA_CPP_TAG=b11266
RUN mkdir -p /opt/llama.cpp \
    && curl -fsSL https://github.com/ggml-org/llama.cpp/archive/refs/tags/${LLAMA_CPP_TAG}.tar.gz \
       | tar xz -C /opt/llama.cpp --strip-components=1 \
    && python3 -m venv /opt/convert-venv \
    && /opt/convert-venv/bin/pip install --no-cache-dir \
       -r /opt/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt /opt/llama.cpp/gguf-py

# 微调训练环境（finetune/train.py）。Blackwell（sm_120）需要 CUDA 12.8+ 的 torch
RUN python3 -m venv /opt/train-venv \
    && /opt/train-venv/bin/pip install --no-cache-dir torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128 \
    && /opt/train-venv/bin/pip install --no-cache-dir \
       transformers==4.57.6 peft==0.17.1 accelerate==1.10.1 safetensors sentencepiece protobuf

# 用户手册导出 PDF（scripts/manual/pdf.py）：Playwright + headless Chromium + 中日文字体。
# libatomic1 是 Playwright 自带的 node 需要的；--with-deps 会用 apt 装 Chromium 的运行库
ENV PLAYWRIGHT_BROWSERS_PATH=/opt/playwright-browsers
RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-noto-cjk fonts-noto-core libatomic1 \
    && python3 -m venv /opt/manual-venv \
    && /opt/manual-venv/bin/pip install --no-cache-dir playwright==1.66.0 \
    && /opt/manual-venv/bin/playwright install --with-deps chromium-headless-shell \
    && rm -rf /var/lib/apt/lists/*

ENTRYPOINT ["/root/Local_LLMs_API_Server/src/entrypoint.sh"]
