#!/usr/bin/env bash
# 在容器内管理网关、Ollama 实例和模型同步，改完代码不用重启容器。
#
#   scripts/manage.sh status                     查看各服务状态
#   scripts/manage.sh restart [-f] [服务]        重启，默认 gateway
#   scripts/manage.sh start   [服务]             启动，默认 all
#   scripts/manage.sh stop    [-f] [服务]        停止，默认 all；停掉的服务不会被自动拉起
#   scripts/manage.sh logs    [服务]             跟踪日志，默认全部
#
# 服务：gateway、ollama（全部实例）、ollama-0、ollama-1...、sync、all
# 还有请求在跑或微调在训练时，stop/restart 会拒绝执行，加 -f 强制（会中断它们）。
#
# 容器的 PID 1 是 supervise：启动所有服务，意外退出时自动拉起，收到 SIGTERM 时全部停止（见 src/entrypoint.sh）。
# 环境变量取自容器（docker-compose.yml），scripts/gateway.env 中的值优先，改完 restart 即可生效。
set -uo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
ENV_FILE="${MANAGE_ENV_FILE:-$ROOT/scripts/gateway.env}"

# 从 VS Code 或 docker exec 进来的 shell 不一定带 compose 里的变量，以 PID 1 的环境为准补齐
if [ -r /proc/1/environ ]; then
    while IFS= read -r -d '' kv; do
        name="${kv%%=*}"
        if [[ "$name" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] && [[ ! -v "$name" ]]; then
            export "$kv"
        fi
    done < /proc/1/environ
fi
if [ -f "$ENV_FILE" ]; then
    set -a
    # shellcheck disable=SC1090
    . "$ENV_FILE"
    set +a
fi

SRC_DIR="$ROOT/src"
VENV="${GATEWAY_VENV:-/opt/gateway-venv}"
OLLAMA_BASE_PORT="${OLLAMA_BASE_PORT:-11435}"
GATEWAY_PORT="${GATEWAY_PORT:-11434}"
RUN_DIR="${MANAGE_RUN_DIR:-/run/local-llms}"
SVC_LOG_DIR="${MANAGE_LOG_DIR:-/var/log/local-llms}"
STOP_TIMEOUT=45
READY_TIMEOUT=60
WATCH_INTERVAL=5
export OLLAMA_MODELS="${OLLAMA_MODELS:-/root/.ollama/models}"

say() { echo "[manage $(date '+%F %T')] $*"; }
die() { echo "❌ $*" >&2; exit 1; }

mkdir -p "$RUN_DIR" "$SVC_LOG_DIR"
cd "$SRC_DIR" || die "找不到 $SRC_DIR"

# 用 UUID 指定 GPU，避免 CUDA 与 nvidia-smi 编号顺序不一致
# nvidia-smi 失败时会把报错写到 stdout，不能当成 UUID 用（容器失去 GPU 访问时出现过，见 README）
GPU_ERROR=""
GPU_UUIDS=()
if gpu_out="$(nvidia-smi --query-gpu=uuid --format=csv,noheader 2>&1)"; then
    mapfile -t GPU_UUIDS < <(tr -d ' ' <<<"$gpu_out" | grep '^GPU-')
    [ "${#GPU_UUIDS[@]}" -gt 0 ] || GPU_ERROR="没有检测到 GPU"
else
    GPU_ERROR="nvidia-smi 失败：$(head -n 1 <<<"$gpu_out")"
fi

backends=()
OLLAMA_SERVICES=()
for i in "${!GPU_UUIDS[@]}"; do
    backends+=("${GPU_UUIDS[$i]}=http://127.0.0.1:$((OLLAMA_BASE_PORT + i))")
    OLLAMA_SERVICES+=("ollama-$i")
done
if [ -n "$GPU_ERROR" ]; then
    # 查不到 GPU 时只能看状态，已启动的实例从 PID 文件里找
    for f in "$RUN_DIR"/ollama-*.pid; do
        [ -e "$f" ] && OLLAMA_SERVICES+=("$(basename "$f" .pid)")
    done
fi
export OLLAMA_BACKENDS="$(IFS=,; echo "${backends[*]}")"
# ollama 命令行（model_sync、手动 ollama list 等）默认连第一个实例
export OLLAMA_HOST="127.0.0.1:$OLLAMA_BASE_PORT"
ALL_SERVICES=("${OLLAMA_SERVICES[@]}" sync gateway)

pid_of() { cat "$RUN_DIR/$1.pid" 2>/dev/null; }
marker() { echo "$RUN_DIR/$1.stopped"; }

is_running() {
    local pid state
    pid="$(pid_of "$1")"
    [ -n "$pid" ] || return 1
    state="$(ps -o stat= -p "$pid" 2>/dev/null)"
    [ -n "$state" ] && [[ "$state" != Z* ]]
}

# 迁移前 PID 1 就是网关，不能由脚本接管
legacy_pid1() {
    [ "$GATEWAY_PORT" = "11434" ] && tr '\0' ' ' < /proc/1/cmdline | grep 'uvicorn' >/dev/null
}

require_supervised() {
    legacy_pid1 && die "当前容器的 PID 1 还是网关本身，无法单独重启。请在宿主机执行一次 docker restart local-llms-api-server，之后就可以用本脚本了。"
    return 0
}

expand_targets() {
    case "$1" in
        all) printf '%s\n' "${ALL_SERVICES[@]}" ;;
        ollama) printf '%s\n' "${OLLAMA_SERVICES[@]}" ;;
        *)
            local s
            for s in "${ALL_SERVICES[@]}"; do
                if [ "$s" = "$1" ]; then echo "$s"; return 0; fi
            done
            die "未知服务：$1（可选：all gateway ollama ${OLLAMA_SERVICES[*]} sync）"
            ;;
    esac
}

health_json() { curl -s -m 5 "http://127.0.0.1:$GATEWAY_PORT/health"; }

json_int() { grep -o "\"$1\":[0-9]*" <<<"$2" | cut -d: -f2; }

ensure_idle() {
    local health running waiting
    health="$(health_json)"
    running="$(json_int running "$health")"
    waiting="$(json_int waiting "$health")"
    if [ "${running:-0}" -gt 0 ] || [ "${waiting:-0}" -gt 0 ]; then
        die "还有请求未结束（运行中 ${running:-0}，排队 ${waiting:-0}）。确认要中断请加 -f。"
    fi
    # 不用 grep -q：提前退出时 ps 收到 SIGPIPE，pipefail 下会误判为没有匹配
    if ps -eo args | grep -- '[-]-gateway-finetune-job' >/dev/null; then
        die "有微调任务正在训练。确认要中断请加 -f。"
    fi
}

launch() {
    local svc="$1" port
    local log="$SVC_LOG_DIR/$svc.log"
    # 不生成 core 文件：llama-server 崩溃时会在工作目录（src/）留下几百 MB 的 core，子进程都继承这个限制
    ulimit -c 0
    # 8>&- ：子进程不能继承 flock 的文件描述符，否则锁永远不释放
    case "$svc" in
        ollama-*)
            i="${svc#ollama-}"
            port=$((OLLAMA_BASE_PORT + i))
            setsid nohup env CUDA_VISIBLE_DEVICES="${GPU_UUIDS[$i]}" OLLAMA_HOST="127.0.0.1:$port" \
                ollama serve </dev/null >"$log" 2>&1 8>&- &
            ;;
        sync)
            setsid nohup "$VENV/bin/python" -m model_sync </dev/null >"$log" 2>&1 8>&- &
            ;;
        gateway)
            setsid nohup "$VENV/bin/uvicorn" gateway.main:app --host 0.0.0.0 --port "$GATEWAY_PORT" \
                --timeout-graceful-shutdown 5 </dev/null >"$log" 2>&1 8>&- &
            ;;
    esac
    echo $! > "$RUN_DIR/$svc.pid"
}

ready_url() {
    case "$1" in
        ollama-*) echo "http://127.0.0.1:$((OLLAMA_BASE_PORT + ${1#ollama-}))/" ;;
        gateway) echo "http://127.0.0.1:$GATEWAY_PORT/health" ;;
    esac
}

start_service() {
    local svc="$1" url
    rm -f "$(marker "$svc")"
    if is_running "$svc"; then
        say "$svc 已在运行（PID $(pid_of "$svc")）"
        return 0
    fi
    launch "$svc"
    url="$(ready_url "$svc")"
    if [ -z "$url" ]; then
        sleep 1
        is_running "$svc" && say "$svc 已启动（PID $(pid_of "$svc")）" && return 0
        say "❌ $svc 启动失败，见 $SVC_LOG_DIR/$svc.log"
        return 1
    fi
    for _ in $(seq "$READY_TIMEOUT"); do
        if curl -fs -m 3 -o /dev/null "$url"; then
            say "$svc 已就绪（PID $(pid_of "$svc")）"
            return 0
        fi
        is_running "$svc" || break
        sleep 1
    done
    say "❌ $svc 未能就绪，见 $SVC_LOG_DIR/$svc.log"
    return 1
}

stop_service() {
    local svc="$1" pid
    touch "$(marker "$svc")"
    pid="$(pid_of "$svc")"
    if ! is_running "$svc"; then
        rm -f "$RUN_DIR/$svc.pid"
        return 0
    fi
    # 每个服务独立一个进程组，连带结束 ollama 的 llama-server 子进程
    kill -TERM -- "-$pid" 2>/dev/null
    for _ in $(seq "$STOP_TIMEOUT"); do
        is_running "$svc" || break
        sleep 1
    done
    if is_running "$svc"; then
        say "$svc 未在 ${STOP_TIMEOUT} 秒内退出，强制结束"
    fi
    kill -KILL -- "-$pid" 2>/dev/null
    rm -f "$RUN_DIR/$svc.pid"
    say "$svc 已停止"
}

take_lock() {
    exec 8>"$RUN_DIR/lock"
    flock 8
}

cmd_status() {
    local s
    printf '%-10s %-8s %s\n' 服务 状态 PID
    for s in "${ALL_SERVICES[@]}"; do
        if is_running "$s"; then
            printf '%-10s %-8s %s\n' "$s" running "$(pid_of "$s")"
        elif [ -e "$(marker "$s")" ]; then
            printf '%-10s %-8s\n' "$s" stopped
        else
            printf '%-10s %-8s\n' "$s" dead
        fi
    done
    echo "health: $(health_json || true)"
    if [ -n "$GPU_ERROR" ]; then
        echo "⚠️  容器无法访问 GPU（$GPU_ERROR）。需要重启容器：docker restart local-llms-api-server"
    fi
    if legacy_pid1; then
        echo "⚠️  当前容器的 PID 1 还是网关本身，上面的状态不准。在宿主机执行一次 docker restart local-llms-api-server 后由本脚本接管。"
    fi
}

cmd_logs() {
    local files=() s
    while IFS= read -r s; do files+=("$SVC_LOG_DIR/$s.log"); done < <(expand_targets "${1:-all}")
    exec tail -n 100 -F "${files[@]}"
}

cmd_supervise() {
    # docker restart 会保留文件系统，上次的 PID 文件已经失效
    rm -rf "$RUN_DIR"
    mkdir -p "$RUN_DIR"
    local s tail_pid sleep_pid=""
    for s in "${ALL_SERVICES[@]}"; do : > "$SVC_LOG_DIR/$s.log"; done
    # 让 docker logs 继续能看到各服务的输出
    tail -n 0 -q -F "$SVC_LOG_DIR"/*.log &
    tail_pid=$!

    shutdown() {
        say "收到退出信号，停止所有服务"
        [ -n "$sleep_pid" ] && kill "$sleep_pid" 2>/dev/null
        take_lock
        for s in gateway sync "${OLLAMA_SERVICES[@]}"; do stop_service "$s"; done
        kill "$tail_pid" 2>/dev/null
        exit 0
    }
    trap shutdown TERM INT

    take_lock
    for s in "${ALL_SERVICES[@]}"; do start_service "$s"; done
    exec 8>&-

    while true; do
        sleep "$WATCH_INTERVAL" &
        sleep_pid=$!
        wait "$sleep_pid"
        # 手动操作进行中就跳过这一轮
        exec 8>"$RUN_DIR/lock"
        if flock -n 8; then
            for s in "${ALL_SERVICES[@]}"; do
                if [ ! -e "$(marker "$s")" ] && ! is_running "$s"; then
                    say "$s 意外退出，重新启动"
                    start_service "$s"
                fi
            done
        fi
        exec 8>&-
    done
}

cmd_mutate() {
    local action="$1" force=0 target="" svc status=0
    shift
    for arg in "$@"; do
        case "$arg" in
            -f|--force) force=1 ;;
            *) target="$arg" ;;
        esac
    done
    if [ -z "$target" ]; then
        if [ "$action" = restart ]; then target=gateway; else target=all; fi
    fi
    require_supervised
    local targets=()
    mapfile -t targets < <(expand_targets "$target")
    [ "${#targets[@]}" -gt 0 ] || exit 1

    take_lock
    if [ "$action" != start ] && [ "$force" = 0 ] && [ "$target" != sync ]; then
        ensure_idle
    fi
    if [ "$action" != start ]; then
        # 先停网关，避免 Ollama 停掉时还有请求转发过来
        for ((idx = ${#targets[@]} - 1; idx >= 0; idx--)); do
            stop_service "${targets[$idx]}"
        done
    fi
    if [ "$action" != stop ]; then
        for svc in "${targets[@]}"; do
            start_service "$svc" || status=1
        done
    fi
    exit "$status"
}

case "${1:-}" in
    status) cmd_status ;;
    logs) shift; cmd_logs "$@" ;;
    start|stop|restart)
        [ -z "$GPU_ERROR" ] || die "$GPU_ERROR。容器无法访问 GPU，需要重启容器：docker restart local-llms-api-server"
        cmd_mutate "$@"
        ;;
    # supervise 作为 PID 1 退出后，docker 的 restart: unless-stopped 会重启容器，GPU 访问随之恢复
    supervise)
        [ -z "$GPU_ERROR" ] || die "$GPU_ERROR"
        cmd_supervise
        ;;
    *) sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 2 ;;
esac
