#!/usr/bin/env bash
# 重新生成用户手册的全部版本：网页版 → 三语 PDF → zip。改完三个 .md 后在容器内运行：
#   scripts/manual/package.sh [docs 目录]
# 生成 docs/api-manual.html、docs/api-manual.{zh,ja,en}.pdf 和 docs/api-manual.zip。
#
# 手册源文件和网页版里的地址是占位符 {{PUBLIC_URL}}，可以提交到仓库；PDF 和 zip 填入真实地址，不进仓库。
# 地址取自环境变量 PUBLIC_URL，没有时读仓库根目录 .env 的 PUBLIC_URL（与 docker-compose.yml 相同）。
# zip 的内容和目录结构与网关 GET /manual?format=zip 现场打包的相同（见 src/gateway/manual.py 的 _zip），
# 供邮件等离线发送；网关不读这个文件，所以它过时也不影响 /manual。
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../.." && pwd)
docs=$(realpath "${1:-$repo/docs}")
manual_python=${MANUAL_PYTHON:-/opt/manual-venv/bin/python}  # 带 playwright 的环境，见 src/Dockerfile

if [ -z "${PUBLIC_URL:-}" ] && [ -f "$repo/.env" ]; then
    # 只取这一行，.env 里的其他内容（密钥等）不读进环境
    PUBLIC_URL=$(sed -n 's/^PUBLIC_URL=//p' "$repo/.env" | tail -1 | sed -E 's/^["'\'']|["'\'']$//g')
fi
[ -n "${PUBLIC_URL:-}" ] || { echo "没有 PUBLIC_URL：请在 $repo/.env 中设置网关的对外地址" >&2; exit 1; }
export PUBLIC_URL="${PUBLIC_URL%/}"
echo "手册地址：$PUBLIC_URL"

echo "== 网页版"
python3 "$here/build.py" "$docs" "$docs/api-manual.html"
echo "== PDF"
"$manual_python" "$here/pdf.py" "$docs"
echo "== zip"
python3 - "$docs" <<'EOF'
import os, sys, zipfile
from pathlib import Path

docs, url = Path(sys.argv[1]), os.environ["PUBLIC_URL"]
out = docs / "api-manual.zip"
tmp = out.with_name(out.name + ".part")
with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
    for lang in ("zh", "ja", "en"):
        z.write(docs / f"api-manual.{lang}.pdf", f"api-manual/api-manual.{lang}.pdf")
    for name in ("api-manual.html", "api-manual.md", "api-manual.ja.md", "api-manual.en.md"):
        z.writestr(f"api-manual/{name}", (docs / name).read_text(encoding="utf-8").replace("{{PUBLIC_URL}}", url))
os.replace(tmp, out)  # 写完再替换，下载中途看到的不会是半个文件
print(out, out.stat().st_size)
EOF
