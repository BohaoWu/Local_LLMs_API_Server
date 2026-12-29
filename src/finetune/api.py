"""微调 API（OpenAI 兼容子集，openai SDK 可直接使用）：

  POST   /v1/files                          上传训练文件（multipart：file, purpose=fine-tune）
  GET    /v1/files                          自己的文件列表
  GET    /v1/files/{id}                     文件信息
  DELETE /v1/files/{id}                     删除文件（排队/运行中的任务在用时不能删）
  POST   /v1/fine_tuning/jobs               创建任务，立即返回模型名 fine_tuned_model 和调用地址
  GET    /v1/fine_tuning/jobs               自己的任务列表
  GET    /v1/fine_tuning/jobs/{id}          任务状态和进度
  GET    /v1/fine_tuning/jobs/{id}/events   任务事件（loss 等）
  POST   /v1/fine_tuning/jobs/{id}/cancel   取消任务
  GET    /v1/fine_tuning/bases              可微调的基座列表

上传文件和创建任务需要密钥级别 >= FINETUNE_MIN_LEVEL；查看和取消只能操作自己的。
"""
import time

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from gateway.levels import KeyLevel

from . import config
from .data import DataError, validate_jsonl
from .manager import FinetuneManager, make_model_name, new_id, normalize_hyperparameters
from .store import ACTIVE_STATUSES, Store


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


def file_object(f: dict) -> dict:
    return {
        "id": f["id"], "object": "file", "bytes": f["bytes"], "created_at": f["created_at"],
        "filename": f["filename"], "purpose": f["purpose"], "format": f["format"], "lines": f["lines"],
    }


def model_endpoints(public_url: str, name: str) -> dict:
    base = f"{public_url}/ft/{name}"
    return {
        "openai_base_url": f"{base}/v1",
        "chat_completions": f"{base}/v1/chat/completions",
        "completions": f"{base}/v1/completions",
        "ollama_chat": f"{base}/api/chat",
        "ollama_generate": f"{base}/api/generate",
        "info": base,
    }


def job_object(j: dict, public_url: str) -> dict:
    return {
        "id": j["id"],
        "object": "fine_tuning.job",
        "model": j["base"],
        "created_at": j["created_at"],
        "started_at": j["started_at"],
        "finished_at": j["finished_at"],
        "fine_tuned_model": j["model_name"],
        "status": j["status"],
        "stage": j["stage"],
        "training_file": j["training_file"],
        "validation_file": j["validation_file"],
        "format": j["format"],
        "hyperparameters": j["hyperparameters"],
        "progress": j["progress"] or {},
        "gpu": j["gpu"],
        "error": {"message": j["error"]} if j["error"] else None,
        "endpoints": model_endpoints(public_url, j["model_name"]),
    }


def make_router(authenticate, store: Store, manager: FinetuneManager, public_url: str) -> APIRouter:
    router = APIRouter()
    min_level = KeyLevel.parse(config.FINETUNE_MIN_LEVEL)

    def auth(request: Request, need_finetune: bool = False):
        api_key = authenticate(request)
        if api_key is None:
            return None, _error(401, "invalid or missing API key")
        if need_finetune and api_key.level < min_level:
            return None, _error(403, f"fine-tuning requires key level {min_level.name}({int(min_level)}) or above, "
                                     f"yours is {api_key.level.name}({int(api_key.level)})")
        return api_key, None

    def own_file(api_key, file_id: str):
        f = store.get_file(file_id)
        return f if f and f["owner"] == api_key.id else None

    def own_job(api_key, job_id: str):
        j = store.get_job(job_id)
        return j if j and j["owner"] == api_key.id else None

    # ---- files ----

    @router.post("/v1/files")
    async def upload_file(request: Request):
        api_key, err = auth(request, need_finetune=True)
        if err:
            return err
        try:
            form = await request.form(max_files=1, max_fields=10)
        except Exception as e:
            return _error(400, f"expected multipart/form-data with fields file and purpose: {e}")
        upload, purpose = form.get("file"), form.get("purpose", "fine-tune")
        if purpose != "fine-tune":
            return _error(400, "only purpose=fine-tune is supported")
        if upload is None or isinstance(upload, str):
            return _error(400, "missing file")
        data = await upload.read(config.MAX_FILE_MB * 1024 * 1024 + 1)
        if len(data) > config.MAX_FILE_MB * 1024 * 1024:
            return _error(413, f"file exceeds {config.MAX_FILE_MB} MB")
        try:
            fmt, lines = validate_jsonl(data)
        except DataError as e:
            return _error(400, f"invalid training file: {e}")
        rec = {
            "id": new_id("file"), "owner": api_key.id, "filename": upload.filename or "train.jsonl",
            "bytes": len(data), "lines": lines, "format": fmt, "purpose": purpose, "created_at": int(time.time()),
        }
        manager.file_path(rec["id"]).write_bytes(data)
        store.add_file(rec)
        return JSONResponse(file_object(rec))

    @router.get("/v1/files")
    async def list_files(request: Request):
        api_key, err = auth(request)
        if err:
            return err
        return JSONResponse({"object": "list", "data": [file_object(f) for f in store.list_files(api_key.id)]})

    @router.get("/v1/files/{file_id}")
    async def get_file(file_id: str, request: Request):
        api_key, err = auth(request)
        if err:
            return err
        f = own_file(api_key, file_id)
        return JSONResponse(file_object(f)) if f else _error(404, "file not found")

    @router.delete("/v1/files/{file_id}")
    async def delete_file(file_id: str, request: Request):
        api_key, err = auth(request)
        if err:
            return err
        if not own_file(api_key, file_id):
            return _error(404, "file not found")
        if store.file_in_use(file_id):
            return _error(409, "file is used by a queued or running job")
        store.delete_file(file_id)
        manager.file_path(file_id).unlink(missing_ok=True)
        return JSONResponse({"id": file_id, "object": "file", "deleted": True})

    # ---- jobs ----

    @router.get("/v1/fine_tuning/bases")
    async def list_bases(request: Request):
        _, err = auth(request)
        if err:
            return err
        bases = config.load_bases()
        return JSONResponse({"object": "list", "data": [
            {"id": b.id, "source": b.source, "hf_repo": b.repo, "revision": b.revision} for b in bases.values()
        ]})

    @router.post("/v1/fine_tuning/jobs")
    async def create_job(request: Request):
        api_key, err = auth(request, need_finetune=True)
        if err:
            return err
        try:
            body = await request.json()
            assert isinstance(body, dict)
        except Exception:
            return _error(400, "request body must be a JSON object")

        base_name = str(body.get("model") or "").removesuffix(":latest")
        bases = config.load_bases()
        if base_name not in bases:
            return _error(400, f"model must be one of the fine-tunable bases: {', '.join(bases) or '(none configured)'}")

        train = own_file(api_key, str(body.get("training_file") or ""))
        if not train:
            return _error(400, "training_file not found")
        val = None
        if body.get("validation_file"):
            val = own_file(api_key, str(body["validation_file"]))
            if not val:
                return _error(400, "validation_file not found")
            if val["format"] != train["format"]:
                return _error(400, f"validation_file format {val['format']} differs from training_file {train['format']}")

        # 兼容 OpenAI 的 method.supervised.hyperparameters 写法
        raw_hp = dict(body.get("hyperparameters") or {})
        method = body.get("method") or {}
        if isinstance(method, dict):
            if method.get("type") not in (None, "supervised"):
                return _error(400, "only supervised fine-tuning (LoRA) is supported")
            raw_hp.update(((method.get("supervised") or {}).get("hyperparameters")) or {})
        try:
            hp = normalize_hyperparameters(raw_hp)
        except ValueError as e:
            return _error(400, str(e))

        if store.count_active(api_key.id) >= config.MAX_ACTIVE_JOBS:
            return _error(429, f"at most {config.MAX_ACTIVE_JOBS} queued/running jobs per key")

        now = int(time.time())
        rec = {
            "id": new_id("ftjob"), "owner": api_key.id, "owner_name": api_key.name, "priority": api_key.priority,
            "base": base_name, "training_file": train["id"], "validation_file": val["id"] if val else None,
            "format": train["format"], "suffix": body.get("suffix"), "hyperparameters": hp,
            "model_name": make_model_name(store, base_name, api_key.name, body.get("suffix")),
            "status": "queued", "stage": "queued", "error": None, "progress": {}, "gpu": None,
            "created_at": now, "started_at": None, "finished_at": None,
        }
        store.add_job(rec)
        store.add_event(rec["id"], f"任务已创建，模型名 {rec['model_name']}，排队中（优先级 {api_key.priority}）")
        return JSONResponse(job_object(store.get_job(rec["id"]), public_url))

    @router.get("/v1/fine_tuning/jobs")
    async def list_jobs(request: Request, limit: int = 20):
        api_key, err = auth(request)
        if err:
            return err
        jobs = store.list_jobs(api_key.id, max(1, min(limit, 100)))
        return JSONResponse({"object": "list", "data": [job_object(j, public_url) for j in jobs]})

    @router.get("/v1/fine_tuning/jobs/{job_id}")
    async def get_job(job_id: str, request: Request):
        api_key, err = auth(request)
        if err:
            return err
        j = own_job(api_key, job_id)
        return JSONResponse(job_object(j, public_url)) if j else _error(404, "job not found")

    @router.get("/v1/fine_tuning/jobs/{job_id}/events")
    async def job_events(job_id: str, request: Request, limit: int = 100, after: int = 0):
        api_key, err = auth(request)
        if err:
            return err
        if not own_job(api_key, job_id):
            return _error(404, "job not found")
        events = store.list_events(job_id, max(1, min(limit, 1000)), after)
        return JSONResponse({"object": "list", "data": [
            {"id": e["id"], "object": "fine_tuning.job.event", "created_at": e["created_at"],
             "level": e["level"], "message": e["message"], "data": e["data"]} for e in events
        ]})

    @router.post("/v1/fine_tuning/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str, request: Request):
        api_key, err = auth(request)
        if err:
            return err
        j = own_job(api_key, job_id)
        if not j:
            return _error(404, "job not found")
        if j["status"] not in ACTIVE_STATUSES:
            return _error(409, f"job is already {j['status']}")
        manager.cancel(job_id)
        return JSONResponse(job_object(store.get_job(job_id), public_url))

    return router
