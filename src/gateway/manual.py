"""用户手册下载接口。

  GET /manual                      网页版，中日英三语可切换，默认按浏览器语言；?lang=ja 指定语言
  GET /manual?format=pdf&lang=zh   PDF，lang 为 zh / ja / en，默认 zh
  GET /manual?format=md&lang=en    Markdown
  GET /manual?format=zip           全部版本打包

需要密钥。除 Authorization: Bearer 和 X-API-Key 外，还支持 HTTP Basic，方便用浏览器直接打开：
在弹出的登录框里密码填密钥，用户名随意。
文件在 MANUAL_DIR（默认仓库的 docs/），每次请求现读，重新生成手册后不用重启网关。
仓库里的 Markdown 和网页版写的是占位符 {{PUBLIC_URL}}，返回时换成网关的 PUBLIC_URL（地址不进仓库）；
PDF 由 scripts/manual/package.sh 按 .env 的 PUBLIC_URL 生成，不进仓库。
"""
import asyncio
import base64
import io
import os
import zipfile
from pathlib import Path

from fastapi import APIRouter, Request
from fastapi.responses import FileResponse, JSONResponse, Response

MANUAL_DIR = Path(os.environ.get("MANUAL_DIR", Path(__file__).resolve().parents[2] / "docs"))
LANGS = ("zh", "ja", "en")
HTML = "api-manual.html"
PDF = {lang: f"api-manual.{lang}.pdf" for lang in LANGS}
MARKDOWN = {"zh": "api-manual.md", "ja": "api-manual.ja.md", "en": "api-manual.en.md"}
FORMATS = ("html", "pdf", "md", "zip")
PLACEHOLDER = "{{PUBLIC_URL}}"
# 手册更新后立即能拿到新版；需要密钥的内容也不应留在中间缓存里
NO_CACHE = {"Cache-Control": "no-store"}


def _error(status: int, message: str, headers: dict | None = None) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status, headers=headers)


def _basic_password(request: Request) -> str | None:
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "basic":
        return None
    try:
        return base64.b64decode(value.strip(), validate=True).decode().partition(":")[2].strip() or None
    except ValueError:  # 包括 base64 和 UTF-8 解码错误
        return None


def fill(text: str, public_url: str) -> str:
    return text.replace(PLACEHOLDER, public_url)


def _zip(public_url: str) -> bytes:
    """与 scripts/manual/package.sh 打的 zip 内容相同。"""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name in PDF.values():
            z.write(MANUAL_DIR / name, f"api-manual/{name}")
        for name in (HTML, *MARKDOWN.values()):
            z.writestr(f"api-manual/{name}", fill((MANUAL_DIR / name).read_text(encoding="utf-8"), public_url))
    return buf.getvalue()


def make_router(authenticate, public_url: str) -> APIRouter:
    """authenticate(request, key=None) 返回 APIKey 或 None；public_url 填进手册里的地址占位符。"""
    router = APIRouter()

    @router.api_route("/manual", methods=["GET", "HEAD"])
    async def manual(request: Request, format: str = "html", lang: str | None = None) -> Response:
        if authenticate(request, key=_basic_password(request)) is None:
            return _error(401, "invalid or missing API key", {"WWW-Authenticate": 'Basic realm="API key as password"'})
        if format not in FORMATS:
            return _error(400, f"unknown format '{format}', available: {', '.join(FORMATS)}")
        if lang is not None and lang not in LANGS:
            return _error(400, f"unknown lang '{lang}', available: {', '.join(LANGS)}")
        try:
            if format == "zip":
                return Response(await asyncio.to_thread(_zip, public_url), media_type="application/zip", headers={
                    **NO_CACHE, "Content-Disposition": 'attachment; filename="api-manual.zip"'})
            if format == "pdf":
                path = MANUAL_DIR / PDF[lang or "zh"]
                return FileResponse(path, media_type="application/pdf", filename=path.name, stat_result=path.stat(),
                                    content_disposition_type="inline", headers=NO_CACHE)
            name, media_type = {
                "html": (HTML, "text/html; charset=utf-8"),
                "md": (MARKDOWN[lang or "zh"], "text/markdown; charset=utf-8"),
            }[format]
            text = fill((MANUAL_DIR / name).read_text(encoding="utf-8"), public_url)
            return Response(text, media_type=media_type, headers={
                **NO_CACHE, "Content-Disposition": f'inline; filename="{name}"'})
        except FileNotFoundError as e:
            return _error(404, f"manual file not found: {Path(e.filename).name}")

    return router
