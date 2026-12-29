#!/usr/bin/env bash
# 持续扫描 config.yaml，下载其中列出但本地还没有的模型。
#
# config.yaml 格式：
#   models:
#     - qwen3:8b                                    # Ollama 仓库，直接 ollama pull
#     - hf:Universal-NER/UniNER-7B-type@refs/pr/2   # HF safetensors 仓库，下载后 ollama create
#
# hf: 条目导入后的模型名为仓库名小写（如 uniner-7b-type），@ 后为可选的分支/revision。
# 若存在 modelfiles/<模型名>.Modelfile，其内容（TEMPLATE、PARAMETER 等）会追加到导入用的 Modelfile。
#
# 环境变量：
#   CONFIG_FILE    配置文件路径，默认 /app/config.yaml
#   SCAN_INTERVAL  扫描间隔（秒），默认 30
#   HF_IMPORT_DIR  HF 模型下载临时目录，导入成功后删除，默认 /root/.ollama/hf-import
#   HF_ENDPOINT    HF 地址，默认 https://huggingface.co（可设为镜像站）
#   HF_TOKEN       访问受限仓库时使用
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
CONFIG_FILE="${CONFIG_FILE:-/app/config.yaml}"
SCAN_INTERVAL="${SCAN_INTERVAL:-30}"
LOCK_FILE="${LOCK_FILE:-/tmp/sync_models.lock}"
HF_IMPORT_DIR="${HF_IMPORT_DIR:-/root/.ollama/hf-import}"
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

log() { echo "[sync_models $(date '+%F %T')] $*"; }

# 防止重复启动多个实例
exec 9>"$LOCK_FILE"
if ! flock -n 9; then
    log "已有实例在运行，退出"
    exit 0
fi

# 解析 models: 下的列表项，每行输出一个模型名
parse_models() {
    awk '
        { sub(/[[:space:]]+#.*$/, ""); sub(/^#.*$/, "") }
        /^[^[:space:]-][^:]*:/ { in_models = ($0 ~ /^models:[[:space:]]*$/); next }
        in_models && /^[[:space:]]*-[[:space:]]*[^[:space:]]/ {
            sub(/^[[:space:]]*-[[:space:]]*/, "")
            gsub(/["\047[:space:]]/, "")
            if ($0 != "") print
        }
    ' "$1"
}

# 配置条目对应的本地模型名，没写 tag 的补上 :latest，与 ollama list 的输出保持一致
local_name() {
    local name="$1"
    if [[ "$name" == hf:* ]]; then
        name="${name#hf:}"
        name="${name%%@*}"
        name="${name##*/}"
        name="${name,,}"
    fi
    [[ "${name##*/}" == *:* ]] && echo "$name" || echo "$name:latest"
}

ensure_curl() {
    command -v curl >/dev/null && return
    log "安装 curl..."
    { apt-get update -qq && apt-get install -y -qq curl ca-certificates; } >/dev/null 2>&1
}

hf_curl() {
    local auth=()
    [[ -n "${HF_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $HF_TOKEN")
    curl -fsSL --retry 3 "${auth[@]}" "$@"
}

# 下载 HF 仓库中的 safetensors 权重和配置文件，用 ollama create 导入
import_hf() {
    local entry="${1#hf:}" name="$2"
    local repo="${entry%%@*}" rev="main"
    [[ "$entry" == *@* ]] && rev="${entry#*@}"
    local rev_enc="${rev//\//%2F}"
    local dir="$HF_IMPORT_DIR/${name%:*}"

    ensure_curl || { log "curl 安装失败"; return 1; }

    local files
    files="$(hf_curl "$HF_ENDPOINT/api/models/$repo/revision/$rev_enc" \
        | grep -o '"rfilename":"[^"]*"' | cut -d'"' -f4 \
        | grep -E '\.(safetensors|json|model)$')" || { log "获取文件列表失败：$repo@$rev"; return 1; }
    if ! grep -q '\.safetensors$' <<<"$files"; then
        log "$repo@$rev 中没有 safetensors 权重，无法导入"
        return 1
    fi

    mkdir -p "$dir"
    local f
    while IFS= read -r f; do
        log "下载 $repo/$f"
        mkdir -p "$dir/$(dirname "$f")"
        # -C - 支持断点续传，中断后下一轮接着下
        hf_curl -C - -o "$dir/$f" "$HF_ENDPOINT/$repo/resolve/$rev_enc/$f" || return 1
    done <<<"$files"

    {
        echo "FROM $dir"
        local extra="$SCRIPT_DIR/modelfiles/${name%:*}.Modelfile"
        [[ -f "$extra" ]] && cat "$extra"
    } > "$dir.Modelfile"

    log "导入 $name"
    ollama create "$name" -f "$dir.Modelfile" || return 1
    rm -rf "$dir" "$dir.Modelfile"
}

wait_for_server() {
    until ollama list >/dev/null 2>&1; do
        log "等待 ollama 服务就绪..."
        sleep 2
    done
}

sync_once() {
    if [[ ! -r "$CONFIG_FILE" ]]; then
        log "配置文件不可读：$CONFIG_FILE"
        return
    fi

    local installed
    installed="$(ollama list 2>/dev/null | awk 'NR > 1 { print $1 }')" || return

    local model name ok
    while IFS= read -r model; do
        name="$(local_name "$model")"
        if grep -qxF "$name" <<<"$installed"; then
            continue
        fi
        log "开始下载：$model"
        if [[ "$model" == hf:* ]]; then
            import_hf "$model" "$name"; ok=$?
        else
            ollama pull "$model"; ok=$?
        fi
        if (( ok == 0 )); then
            log "下载完成：$model"
        else
            log "下载失败：$model（下一轮重试）"
        fi
    done < <(parse_models "$CONFIG_FILE")
}

log "监听 $CONFIG_FILE，间隔 ${SCAN_INTERVAL}s"
wait_for_server
while true; do
    sync_once
    sleep "$SCAN_INTERVAL"
done
