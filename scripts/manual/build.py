"""把 docs/api-manual{,.ja,.en}.md 转成一个三语单页 HTML（只支持手册用到的 Markdown 子集）。
用法：python3 scripts/manual/build.py docs docs/api-manual.html（改完三个 .md 后重新生成）"""
import html, re, sys
from pathlib import Path

docs, dst = Path(sys.argv[1]), Path(sys.argv[2])
LANGS = [("zh", "中文", "api-manual.md"), ("ja", "日本語", "api-manual.ja.md"), ("en", "English", "api-manual.en.md")]

# 首屏示意图的文字
DIAGRAM = {
    "zh": dict(you="你的程序", key="带密钥请求", gw="网关", q="按级别排队", hi="高级别先执行",
               gpu="GPU", one="同一时刻一个模型", slots="最多 4 个并行", busy="排队超过 300 秒 → 503"),
    "ja": dict(you="プログラム", key="キー付きリクエスト", gw="ゲートウェイ", q="レベル順の待ち行列", hi="高レベルが先",
               gpu="GPU", one="同時に 1 モデル", slots="最大 4 件並列", busy="300 秒超の待ち → 503"),
    "en": dict(you="Your code", key="request with key", gw="Gateway", q="Queue by level", hi="higher level first",
               gpu="GPU", one="one model at a time", slots="up to 4 in parallel", busy="queued > 300 s → 503"),
}


def diagram(t):
    e = {k: html.escape(v) for k, v in t.items()}
    slots = lambda x, y: "".join(f'<rect x="{x + i * 34}" y="{y}" width="26" height="26" rx="5" class="slot"/>' for i in range(4))
    gpu = lambda y, n: (f'<g><rect x="560" y="{y}" width="200" height="118" rx="12" class="card"/>'
                        f'<text x="578" y="{y + 32}" class="h">{e["gpu"]}{n}</text>'
                        f'<text x="578" y="{y + 56}" class="s">{e["one"]}</text>{slots(578, y + 72)}'
                        f'<text x="718" y="{y + 90}" class="s">×4</text></g>')
    return f'''<svg viewBox="0 0 780 330" class="diagram" role="img" aria-label="{e["gw"]}">
<defs><marker id="ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" class="arrowhead"/></marker></defs>
<rect x="10" y="120" width="150" height="80" rx="12" class="card"/>
<text x="28" y="155" class="h">{e["you"]}</text><text x="28" y="180" class="s">{e["key"]}</text>
<path d="M160 160H238" class="line" marker-end="url(#ar)"/>
<rect x="240" y="70" width="250" height="190" rx="14" class="mass"/>
<text x="262" y="108" class="hm">{e["gw"]}</text><text x="262" y="134" class="sm">{e["q"]}</text>
{"".join(f'<rect x="{262 + i * 34}" y="156" width="26" height="40" rx="5" class="tick" style="opacity:{1 - i * .17:.2f}"/>' for i in range(6))}
<text x="262" y="226" class="sm">{e["hi"]}</text>
<path d="M490 140C525 140 525 80 558 80" class="line" marker-end="url(#ar)"/>
<path d="M490 190C525 190 525 250 558 250" class="line" marker-end="url(#ar)"/>
{gpu(20, 0)}{gpu(192, 1)}
<text x="240" y="300" class="s">{e["busy"]}</text>
</svg>'''


def fmt(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', t)


def inline(t):
    out, i = [], 0
    for m in re.finditer(r"``\s(.+?)\s``|`([^`]+)`", t):
        out += [fmt(t[i:m.start()]), f"<code>{html.escape(m.group(1) or m.group(2))}</code>"]
        i = m.end()
    return "".join(out) + fmt(t[i:])


def convert(lang, text):
    lines, i, title, sec = text.splitlines(), 0, "", 0
    blocks, nav = [[]], []
    while i < len(lines):
        l = lines[i]
        if l.startswith("# "):
            title = l[2:]; i += 1
        elif l.startswith("## "):
            sec += 1
            blocks.append([f'<h2 id="{lang}-{sec}">{inline(l[3:])}</h2>'])
            nav.append(f'<a href="#{lang}-{sec}">{html.escape(l[3:])}</a>'); i += 1
        elif l.startswith("```"):
            i += 1; code = []
            while not lines[i].startswith("```"):
                code.append(lines[i]); i += 1
            i += 1
            blocks[-1].append('<div class="code"><button type="button" class="copy">⧉</button>'
                              f'<pre><code>{html.escape(chr(10).join(code))}</code></pre></div>')
        elif l.startswith("|"):
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")]); i += 1
            head, rows = rows[0], rows[2:]
            cls = ' class="stack"' if len(head) > 2 else ""
            t = "<thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
            t += "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in rows)
            blocks[-1].append(f'<div class="scroll"><table{cls}>{t}</tbody></table></div>')
        elif re.match(r"(- |\d+\. )", l):
            tag = "ol" if l[0].isdigit() else "ul"; items = []
            while i < len(lines) and re.match(r"(- |\d+\. )", lines[i]):
                items.append(re.sub(r"^(- |\d+\. )", "", lines[i])); i += 1
            blocks[-1].append(f"<{tag}>" + "".join(f"<li>{inline(x)}</li>" for x in items) + f"</{tag}>")
        elif l.strip():
            para = [l]; i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"(#|```|\||- |\d+\. )", lines[i]):
                para.append(lines[i]); i += 1
            blocks[-1].append(f"<p>{inline(' '.join(para))}</p>")
        else:
            i += 1
    intro = blocks[0]
    lead, facts = intro[0], "".join(intro[1:])
    secs = "".join(f'<section class="band">{"".join(b)}</section>' for b in blocks[1:])
    return f'''<div class="lang" data-lang="{lang}" lang="{ {"zh": "zh-CN", "ja": "ja", "en": "en"}[lang] }">
<header class="hero band"><div class="heroText"><h1>{html.escape(title)}</h1>{lead}{facts}</div>
<div class="heroPic">{diagram(DIAGRAM[lang])}</div></header>
<nav class="toc scroll">{"".join(nav)}</nav>{secs}</div>'''


tpl = Path(__file__).with_name("template.html").read_text()
switch = "".join(f'<a href="#{c}" data-l="{c}">{n}</a>' for c, n, _ in LANGS)
body = "".join(convert(c, (docs / f).read_text()) for c, _, f in LANGS)
dst.write_text(tpl.replace("{{switch}}", switch).replace("{{body}}", body))
print(dst, dst.stat().st_size)
