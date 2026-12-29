#!/usr/bin/env bash
# 容器入口：PID 1 交给 scripts/manage.sh supervise 常驻，单独重启网关时容器不会退出。它负责启动：
#   ollama serve   每张 GPU 一个实例，分别只能看到自己那张卡，监听 127.0.0.1:11435、11436...，不直接对外
#   model_sync     后台同步 config.yaml 中的模型（各实例共用同一个模型目录）
#   网关           监听 0.0.0.0:11434（宿主机映射到 8000），鉴权 + 优先级调度 + 选择空闲 GPU 后转发
set -euo pipefail

exec bash "$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)/scripts/manage.sh" supervise
