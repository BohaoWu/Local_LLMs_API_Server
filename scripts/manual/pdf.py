"""把 docs/api-manual.html 按语言导出为 PDF：docs/api-manual.{zh,ja,en}.pdf。

网页版里的地址是占位符 {{PUBLIC_URL}}，导出前换成环境变量 PUBLIC_URL（package.sh 从 .env 读取后传进来），
所以 PDF 里有真实地址，不进仓库。
需要 playwright、headless Chromium 和中日文字体，容器镜像里已装好（见 src/Dockerfile 的 /opt/manual-venv）。
用法（容器内）：PUBLIC_URL=http://<主机名>:8000 /opt/manual-venv/bin/python scripts/manual/pdf.py [docs 目录]
一般直接用 scripts/manual/package.sh。
"""
import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", "/opt/playwright-browsers")  # 与 Dockerfile 的 ENV 一致
from playwright.sync_api import sync_playwright  # noqa: E402

docs = Path(sys.argv[1] if len(sys.argv) > 1 else "docs").resolve()
public_url = os.environ.get("PUBLIC_URL", "").rstrip("/")
if not public_url:
    sys.exit("没有设置 PUBLIC_URL（网关的对外地址），无法填写手册里的地址")
FOOTER = ('<div style="width:100%;font:8px sans-serif;color:#888;padding:0 13mm;display:flex;'
          'justify-content:space-between"><span>{title}</span>'
          '<span><span class="pageNumber"></span> / <span class="totalPages"></span></span></div>')
TITLES = {"zh": "实验室本地大模型 API 使用手册", "ja": "研究室ローカル LLM API 利用マニュアル",
          "en": "Lab local LLM API manual"}

# 填好地址的临时网页放在 docs 旁边（与原文件同目录，相对路径不变），导出完删除
filled = (docs / "api-manual.html").read_text(encoding="utf-8").replace("{{PUBLIC_URL}}", public_url)
with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".html", prefix=".api-manual.", dir=docs,
                                 delete=False) as f:
    f.write(filled)
html = Path(f.name)

try:
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        for lang, title in TITLES.items():
            page.goto(f"{html.as_uri()}#{lang}", wait_until="networkidle")
            page.evaluate("document.fonts.ready")
            out = docs / f"api-manual.{lang}.pdf"
            page.pdf(path=str(out), format="A4", print_background=True, prefer_css_page_size=True,
                     display_header_footer=True, header_template="<span></span>",
                     footer_template=FOOTER.format(title=title),
                     margin={"top": "14mm", "bottom": "16mm", "left": "13mm", "right": "13mm"})
            print(out, out.stat().st_size)
        browser.close()
finally:
    html.unlink(missing_ok=True)
