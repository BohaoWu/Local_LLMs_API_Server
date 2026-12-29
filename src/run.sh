#!/usr/bin/env bash
# 在宿主机上运行：启动（或重建）网关容器，并确认 8000 端口确实由网关提供服务。
# 用法：./run.sh            增量构建并启动
#       ./run.sh --no-cache  完全重新构建镜像
set -euo pipefail

CONTAINER=local-llms-api-server
OLD_CONTAINER=ollama-server
URL=http://localhost:8000
WAIT_SECONDS=120

cd "$(dirname "$(readlink -f "$0")")"

fail() {
    echo "❌ $1" >&2
    docker ps -a --filter "name=^${CONTAINER}$" --format '   {{.Names}}: {{.Status}}' >&2
    docker logs --tail 40 "$CONTAINER" >&2 || true
    exit 1
}

# 旧容器占用 8000 端口和 GPU，且不做鉴权，必须先移除
if docker ps -aq --filter "name=^${OLD_CONTAINER}$" | grep -q .; then
    echo "==> 移除旧容器 $OLD_CONTAINER"
    docker rm -f "$OLD_CONTAINER" >/dev/null
fi

echo "==> 构建镜像"
if [ "${1:-}" = "--no-cache" ]; then
    docker compose build --no-cache
else
    docker compose build
fi

echo "==> 启动 $CONTAINER"
docker compose up -d

# 网关对不带 key 的请求返回 401；裸 Ollama 会返回 200，因此 401 才算成功
echo "==> 等待网关就绪（最多 ${WAIT_SECONDS} 秒）"
code=000
for _ in $(seq "$WAIT_SECONDS"); do
    if [ "$(docker inspect -f '{{.State.Running}}' "$CONTAINER" 2>/dev/null)" != "true" ]; then
        fail "容器已退出"
    fi
    code=$(curl -s -m 3 -o /dev/null -w '%{http_code}' "$URL/llms_list" || true)
    if [ "$code" = "401" ]; then
        echo "✅ 网关已启动：$URL（未带 key 的请求被正确拒绝）"
        echo "   查看日志：docker logs -f $CONTAINER"
        exit 0
    fi
    sleep 1
done

fail "等待超时，$URL/llms_list 最后返回 HTTP $code（期望 401）"
