"""API 密钥管理：APIKey 记录密钥所属用户、级别、注册时间和使用指标。

- 密钥定义来自 users.yaml（人工维护），修改后无需重启，下次请求时自动重新加载。
- 使用指标保存在单独的 JSON 文件中（程序维护），按密钥的 SHA-256 存储，不落盘明文密钥；
  定期写入并在退出时写入，重启后继续累计。
"""
import hashlib
import json
import logging
import os
import threading
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import yaml

from .levels import KeyLevel

log = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc).astimezone()


def _parse_time(value: object) -> datetime | None:
    """YAML 中的时间可能被解析为 datetime/date，也可能是字符串。没写时区的按本地时间。"""
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, date):
        dt = datetime(value.year, value.month, value.day)
    else:
        dt = datetime.fromisoformat(str(value).strip())
    return dt if dt.tzinfo else dt.astimezone()


def key_id(key: str) -> str:
    """密钥的短指纹，用于日志和指标文件，不暴露明文。"""
    return hashlib.sha256(key.encode()).hexdigest()[:16]


@dataclass
class KeyStats:
    """密钥使用指标。users.yaml 重新加载时保留，不随 APIKey 重建而清零。"""

    first_seen_at: str = field(default_factory=lambda: _now().isoformat(timespec="seconds"))
    request_count: int = 0      # 所有通过鉴权的请求
    llm_call_count: int = 0     # 其中实际调用模型推理的请求
    last_used_at: str | None = None


@dataclass(eq=False)
class APIKey:
    key: str = field(repr=False)
    name: str
    level: KeyLevel
    registered_at: datetime
    stats: KeyStats = field(repr=False)

    @property
    def id(self) -> str:
        return key_id(self.key)

    @property
    def priority(self) -> int:
        return int(self.level)

    @property
    def request_count(self) -> int:
        return self.stats.request_count

    @property
    def llm_call_count(self) -> int:
        return self.stats.llm_call_count

    @property
    def last_used_at(self) -> str | None:
        return self.stats.last_used_at

    def to_dict(self) -> dict:
        """对外展示用，不含明文密钥。"""
        return {
            "id": self.id,
            "name": self.name,
            "level": self.level.name,
            "level_label": self.level.label,
            "priority": self.priority,
            "registered_at": self.registered_at.isoformat(timespec="seconds"),
            "request_count": self.request_count,
            "llm_call_count": self.llm_call_count,
            "last_used_at": self.last_used_at,
        }


class APIKeyStore:
    def __init__(self, keys_file: str, stats_file: str):
        self._keys_file = keys_file
        self._stats_file = Path(stats_file)
        self._mtime: float | None = None
        self._keys: dict[str, APIKey] = {}
        self._stats: dict[str, KeyStats] = self._load_stats()
        self._dirty = False
        self._lock = threading.Lock()

    # ---- 查询与计数 ----

    def get(self, key: str) -> APIKey | None:
        self._reload_if_changed()
        return self._keys.get(key)

    def record_request(self, api_key: APIKey, llm_call: bool = False) -> None:
        stats = api_key.stats
        stats.request_count += 1
        if llm_call:
            stats.llm_call_count += 1
        stats.last_used_at = _now().isoformat(timespec="seconds")
        self._dirty = True

    def __iter__(self):
        self._reload_if_changed()
        return iter(list(self._keys.values()))

    # ---- 指标持久化 ----

    def _load_stats(self) -> dict[str, KeyStats]:
        try:
            raw = json.loads(self._stats_file.read_text())
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            log.exception("指标文件读取失败，从零开始计数：%s", self._stats_file)
            return {}
        known = KeyStats.__dataclass_fields__
        return {kid: KeyStats(**{k: v for k, v in s.items() if k in known}) for kid, s in raw.items()}

    def save_stats(self) -> None:
        """有变化时写入指标文件（先写临时文件再改名，避免写一半损坏）。"""
        if not self._dirty:
            return
        self._dirty = False
        data = {kid: asdict(s) for kid, s in self._stats.items()}
        try:
            self._stats_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._stats_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
            os.replace(tmp, self._stats_file)
        except OSError:
            self._dirty = True
            log.exception("指标文件写入失败：%s", self._stats_file)

    # ---- 密钥定义加载 ----

    def _reload_if_changed(self) -> None:
        try:
            mtime = os.stat(self._keys_file).st_mtime
        except FileNotFoundError:
            if self._mtime is not None:
                log.warning("密钥文件不存在：%s", self._keys_file)
            self._keys, self._mtime = {}, None
            return
        if mtime == self._mtime:
            return
        with self._lock:
            if mtime == self._mtime:
                return
            try:
                self._keys = self._load_keys()
                log.info("已加载 %d 个密钥：%s", len(self._keys), self._keys_file)
            except Exception:
                # 文件改坏了就保留上一次的密钥，避免所有人都被拒绝
                log.exception("密钥文件解析失败，继续使用旧数据：%s", self._keys_file)
            self._mtime = mtime

    def _load_keys(self) -> dict[str, APIKey]:
        with open(self._keys_file, encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}

        keys: dict[str, APIKey] = {}
        for entry in data.get("users") or []:
            name, key = entry.get("name"), entry.get("key")
            if not name or not key:
                log.warning("跳过缺少 name 或 key 的条目：%s", name or "<未命名>")
                continue
            key = str(key)
            try:
                level = KeyLevel.parse(entry.get("level"))
                registered_at = _parse_time(entry.get("registered_at"))
            except ValueError as e:
                log.warning("用户 %s 已跳过：%s", name, e)
                continue
            if key in keys:
                log.warning("用户 %s 与 %s 的密钥重复，已跳过", name, keys[key].name)
                continue

            kid = key_id(key)
            if kid not in self._stats:
                self._stats[kid] = KeyStats()
                self._dirty = True
            stats = self._stats[kid]
            # 没写注册时间的，以网关第一次见到这个密钥的时间为准
            if registered_at is None:
                registered_at = datetime.fromisoformat(stats.first_seen_at)
            keys[key] = APIKey(key=key, name=str(name), level=level, registered_at=registered_at, stats=stats)
        return keys
