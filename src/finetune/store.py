"""微调的持久化状态（SQLite）：上传的文件、任务、任务事件、微调出的私有模型。

所有者以密钥指纹（api_keys.key_id）记录，users.yaml 改用户名不影响归属。
"""
import json
import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, filename TEXT, bytes INTEGER, lines INTEGER,
    format TEXT, purpose TEXT, created_at INTEGER
);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY, owner TEXT NOT NULL, owner_name TEXT, priority INTEGER,
    base TEXT, training_file TEXT, validation_file TEXT, format TEXT, suffix TEXT,
    hyperparameters TEXT, model_name TEXT UNIQUE, status TEXT, stage TEXT, error TEXT,
    progress TEXT, gpu INTEGER, created_at INTEGER, started_at INTEGER, finished_at INTEGER
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, job_id TEXT, created_at INTEGER, level TEXT, message TEXT, data TEXT
);
CREATE INDEX IF NOT EXISTS events_job ON events(job_id, id);
CREATE TABLE IF NOT EXISTS models (
    name TEXT PRIMARY KEY, owner TEXT NOT NULL, base TEXT, job_id TEXT, format TEXT, created_at INTEGER
);
"""

ACTIVE_STATUSES = ("validating_files", "queued", "running")
_JSON_FIELDS = ("hyperparameters", "progress", "data")


def _row(cur: sqlite3.Cursor, r: tuple) -> dict:
    d = {c[0]: v for c, v in zip(cur.description, r)}
    for k in _JSON_FIELDS:
        if k in d and d[k] is not None:
            d[k] = json.loads(d[k])
    return d


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)
        self._lock = threading.Lock()

    def _q(self, sql: str, args: tuple = ()) -> list[dict]:
        with self._lock:
            cur = self._db.execute(sql, args)
            return [_row(cur, r) for r in cur.fetchall()]

    def _x(self, sql: str, args: tuple = ()) -> int:
        with self._lock:
            return self._db.execute(sql, args).rowcount

    def _one(self, sql: str, args: tuple = ()) -> dict | None:
        rows = self._q(sql, args)
        return rows[0] if rows else None

    # ---- files ----

    def add_file(self, rec: dict) -> None:
        self._x("INSERT INTO files VALUES (:id,:owner,:filename,:bytes,:lines,:format,:purpose,:created_at)", rec)

    def get_file(self, file_id: str) -> dict | None:
        return self._one("SELECT * FROM files WHERE id=?", (file_id,))

    def list_files(self, owner: str) -> list[dict]:
        return self._q("SELECT * FROM files WHERE owner=? ORDER BY created_at DESC", (owner,))

    def delete_file(self, file_id: str) -> None:
        self._x("DELETE FROM files WHERE id=?", (file_id,))

    def file_in_use(self, file_id: str) -> bool:
        marks = ",".join("?" * len(ACTIVE_STATUSES))
        return self._one(
            f"SELECT id FROM jobs WHERE status IN ({marks}) AND (training_file=? OR validation_file=?)",
            (*ACTIVE_STATUSES, file_id, file_id),
        ) is not None

    # ---- jobs ----

    def add_job(self, rec: dict) -> None:
        rec = {**rec, "hyperparameters": json.dumps(rec["hyperparameters"]), "progress": json.dumps(rec.get("progress") or {})}
        cols = ",".join(rec)
        self._x(f"INSERT INTO jobs ({cols}) VALUES ({','.join(':' + c for c in rec)})", rec)

    def get_job(self, job_id: str) -> dict | None:
        return self._one("SELECT * FROM jobs WHERE id=?", (job_id,))

    def list_jobs(self, owner: str, limit: int = 20) -> list[dict]:
        return self._q("SELECT * FROM jobs WHERE owner=? ORDER BY created_at DESC LIMIT ?", (owner, limit))

    def count_active(self, owner: str) -> int:
        marks = ",".join("?" * len(ACTIVE_STATUSES))
        return len(self._q(f"SELECT id FROM jobs WHERE owner=? AND status IN ({marks})", (owner, *ACTIVE_STATUSES)))

    def queued_jobs(self) -> list[dict]:
        """排队中的任务：优先级高的在前，同优先级先创建的在前。"""
        return self._q("SELECT * FROM jobs WHERE status='queued' ORDER BY priority DESC, created_at, id")

    def model_name_taken(self, name: str) -> bool:
        return self._one("SELECT id FROM jobs WHERE model_name=?", (name,)) is not None or self.get_model(name) is not None

    def update_job(self, job_id: str, **fields) -> None:
        if "progress" in fields:
            fields["progress"] = json.dumps(fields["progress"])
        sets = ",".join(f"{k}=?" for k in fields)
        self._x(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), job_id))

    def requeue_interrupted(self) -> list[str]:
        """网关重启时，运行中的任务回到排队状态，下次从 checkpoint 继续。"""
        ids = [j["id"] for j in self._q("SELECT id FROM jobs WHERE status='running'")]
        self._x("UPDATE jobs SET status='queued', stage='queued', gpu=NULL WHERE status='running'")
        return ids

    # ---- events ----

    def add_event(self, job_id: str, message: str, level: str = "info", data: dict | None = None) -> None:
        self._x(
            "INSERT INTO events (job_id, created_at, level, message, data) VALUES (?,?,?,?,?)",
            (job_id, int(time.time()), level, message, json.dumps(data) if data is not None else None),
        )

    def list_events(self, job_id: str, limit: int = 100, after: int = 0) -> list[dict]:
        return self._q(
            "SELECT * FROM (SELECT * FROM events WHERE job_id=? AND id>? ORDER BY id DESC LIMIT ?) ORDER BY id",
            (job_id, after, limit),
        )

    # ---- models ----

    def add_model(self, rec: dict) -> None:
        self._x("INSERT OR REPLACE INTO models VALUES (:name,:owner,:base,:job_id,:format,:created_at)", rec)

    def get_model(self, name: str) -> dict | None:
        return self._one("SELECT * FROM models WHERE name=?", (name,))

    def list_models(self, owner: str) -> list[dict]:
        return self._q("SELECT * FROM models WHERE owner=? ORDER BY created_at DESC", (owner,))

    def delete_model(self, name: str) -> None:
        self._x("DELETE FROM models WHERE name=?", (name,))
