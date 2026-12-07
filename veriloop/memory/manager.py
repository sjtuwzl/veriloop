"""可控跨会话长期记忆管理器（MemoryManager）。

核心工程设计（借鉴 WeKnora `website-docs/03-features/23-memory.md`）：
1. 五维记忆分类：profile / preference / fact / task / interest，按 `user_id` 严格隔离；
2. 人工确认防幻觉污染：后台用 `ModelTier.FAST` 从对话蒸馏出的推断默认进入 `PENDING` 状态，
   **绝不直接注入 Prompt**，经用户 `confirm()` 后才变为 `ACTIVE`；
3. 拒绝抑制记录：用户 `reject()` 某条错误推断后记为 `REJECTED`，后续蒸馏若再抽出相同/高度相似内容自动跳过；
4. 词法召回与 Prompt 封装：`recall()` 按当前问题匹配相关 `ACTIVE` 事实/事项，常驻拼入 profile/preference/interest，
   并提供 `SearchMemoryTool` 供 Agent 主动检索。
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from veriloop.core.types import Message, ModelTier, Role
from veriloop.rag.retriever import tokenize_for_bm25
from veriloop.tools.base import BaseTool, ToolExecutionContext, ToolRisk
from veriloop.tools.registry import repair_json_str


class MemoryCategory(StrEnum):
    PROFILE = "profile"
    PREFERENCE = "preference"
    FACT = "fact"
    TASK = "task"
    INTEREST = "interest"


class MemoryStatus(StrEnum):
    PENDING = "pending"
    ACTIVE = "active"
    REJECTED = "rejected"


class MemoryItem(BaseModel):
    memory_id: str
    user_id: str
    category: MemoryCategory
    content: str
    status: MemoryStatus = MemoryStatus.ACTIVE
    source_session_id: str = ""
    created_at: str = ""
    updated_at: str = ""


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS memories (
    memory_id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    category TEXT NOT NULL,
    content TEXT NOT NULL,
    normalized_content TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'active',
    source_session_id TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_memories_user_status
    ON memories(user_id, status);
"""

# 常驻类记忆：与当前 query 是否词面匹配无关，始终优先注入系统上下文。
_RESIDENT_CATEGORIES: frozenset[MemoryCategory] = frozenset(
    {MemoryCategory.PROFILE, MemoryCategory.PREFERENCE, MemoryCategory.INTEREST}
)

_DISTILL_SYSTEM_PROMPT = (
    "你是一个长期记忆蒸馏器。请从下面一轮对话中提取值得跨会话长期记住的用户信息。\n"
    "只输出严格 JSON，不要 Markdown 代码围栏，格式："
    '{"memories": [{"category": "profile|preference|fact|task|interest", "content": "..."}]}\n'
    "要求：\n"
    "1. category 只能是 profile / preference / fact / task / interest 之一；\n"
    "2. content 使用简洁、完整、可独立理解的一句陈述；\n"
    "3. 只提取用户明确表达或可直接确认的信息，不要推测敏感隐私；\n"
    "4. 没有可提取内容时输出 {\"memories\": []}。"
)


def _utc_now_iso() -> str:
    """精确到微秒的 UTC ISO 时间戳，与项目其余持久化层保持一致。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _normalize_content(text: str) -> str:
    """strip + 合并连续空白 + 小写，用于精确判重与拒绝抑制。"""
    return " ".join(text.strip().split()).lower()


def _parse_memories_payload(raw: str) -> list[dict[str, Any]]:
    """容错解析蒸馏模型返回的 JSON（优先直解，失败后用 repair_json_str 修复）。"""
    for candidate in (raw, repair_json_str(raw)):
        try:
            payload = json.loads(candidate)
        except (TypeError, ValueError):
            continue
        if not isinstance(payload, dict):
            return []
        entries = payload.get("memories")
        if not isinstance(entries, list):
            return []
        return [entry for entry in entries if isinstance(entry, dict)]
    return []


class MemoryManager:
    """基于 SQLite 的跨会话长期记忆管理器（支持显式写入、FAST 模型蒸馏、Pending 确认与拒绝抑制）。"""

    def __init__(
        self,
        db_path: str | Path,
        *,
        llm_client: Any | None = None,
    ) -> None:
        self._db_path = Path(db_path)
        self._llm = llm_client
        self._lock = asyncio.Lock()
        # 所有数据库访问都经 self._lock 串行化后丢进线程池；连接以
        # check_same_thread=False 创建，避免跨线程复用时报错。
        self._conn: sqlite3.Connection | None = None

    async def init_db(self) -> None:
        """幂等创建 `memories` 表与索引。"""
        async with self._lock:
            await asyncio.to_thread(self._init_sync)

    def _init_sync(self) -> None:
        conn = self._get_conn()
        conn.executescript(_SCHEMA_SQL)
        conn.commit()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = self._open_connection()
        return self._conn

    def _open_connection(self) -> sqlite3.Connection:
        db_str = str(self._db_path)
        if db_str == ":memory:":
            # 内存库必须复用同一个持久连接，否则每次连接都会得到空数据库。
            conn = sqlite3.connect(":memory:", timeout=30.0, check_same_thread=False)
        else:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(db_str, timeout=30.0, check_same_thread=False)
            # 文件库开启 WAL，降低读写并发时的锁竞争。
            conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(_SCHEMA_SQL)
        conn.commit()
        return conn

    async def add_memory(
        self,
        *,
        user_id: str,
        category: MemoryCategory,
        content: str,
        status: MemoryStatus = MemoryStatus.ACTIVE,
        source_session_id: str = "",
    ) -> MemoryItem | None:
        """写入单条记忆；若命中该用户已 REJECTED 的相同规范化内容则自动抑制返回 None。"""
        if not content.strip():
            return None

        now = _utc_now_iso()
        item = MemoryItem(
            memory_id=uuid.uuid4().hex,
            user_id=user_id,
            category=category,
            content=content.strip(),
            status=status,
            source_session_id=source_session_id,
            created_at=now,
            updated_at=now,
        )
        normalized = _normalize_content(content)

        async with self._lock:
            return await asyncio.to_thread(self._add_memory_sync, item, normalized)

    def _add_memory_sync(self, item: MemoryItem, normalized: str) -> MemoryItem | None:
        conn = self._get_conn()
        # rejected: 拒绝抑制；active/pending: 相同内容已存在，禁止重复写入。
        existing = conn.execute(
            """
            SELECT memory_id
            FROM memories
            WHERE user_id = ?
              AND normalized_content = ?
              AND status IN ('rejected', 'active', 'pending')
            LIMIT 1
            """,
            (item.user_id, normalized),
        ).fetchone()
        if existing is not None:
            return None

        with conn:
            conn.execute(
                """
                INSERT INTO memories
                    (memory_id, user_id, category, content, normalized_content,
                     status, source_session_id, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.memory_id,
                    item.user_id,
                    item.category.value,
                    item.content,
                    normalized,
                    item.status.value,
                    item.source_session_id,
                    item.created_at,
                    item.updated_at,
                ),
            )
        return item

    async def confirm(self, memory_id: str) -> MemoryItem:
        """将 PENDING 记忆确认为 ACTIVE；不存在抛 ValueError。"""
        async with self._lock:
            item = await asyncio.to_thread(
                self._update_status_sync, memory_id, MemoryStatus.ACTIVE
            )
        if item is None:
            raise ValueError(f"Memory not found: {memory_id}")
        return item

    async def reject(self, memory_id: str) -> MemoryItem:
        """拒绝记忆并标记为 REJECTED（留下抑制记录防止后台重复抽取）；不存在抛 ValueError。"""
        async with self._lock:
            item = await asyncio.to_thread(
                self._update_status_sync, memory_id, MemoryStatus.REJECTED
            )
        if item is None:
            raise ValueError(f"Memory not found: {memory_id}")
        return item

    def _update_status_sync(
        self, memory_id: str, status: MemoryStatus
    ) -> MemoryItem | None:
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                "UPDATE memories SET status = ?, updated_at = ? WHERE memory_id = ?",
                (status.value, _utc_now_iso(), memory_id),
            )
        if cursor.rowcount == 0:
            return None
        row = conn.execute(
            "SELECT * FROM memories WHERE memory_id = ?", (memory_id,)
        ).fetchone()
        return self._row_to_item(row) if row is not None else None

    async def list_memories(
        self,
        user_id: str,
        *,
        status: MemoryStatus | None = None,
    ) -> list[MemoryItem]:
        """按更新时间倒序列出指定用户的记忆条目。"""
        async with self._lock:
            return await asyncio.to_thread(self._list_memories_sync, user_id, status)

    def _list_memories_sync(
        self, user_id: str, status: MemoryStatus | None
    ) -> list[MemoryItem]:
        conn = self._get_conn()
        sql = "SELECT * FROM memories WHERE user_id = ?"
        params: list[Any] = [user_id]
        if status is not None:
            sql += " AND status = ?"
            params.append(MemoryStatus(status).value)
        sql += " ORDER BY updated_at DESC, rowid DESC"
        rows = conn.execute(sql, params).fetchall()
        return [self._row_to_item(row) for row in rows]

    @staticmethod
    def _row_to_item(row: sqlite3.Row) -> MemoryItem:
        return MemoryItem(
            memory_id=row["memory_id"],
            user_id=row["user_id"],
            category=MemoryCategory(row["category"]),
            content=row["content"],
            status=MemoryStatus(row["status"]),
            source_session_id=row["source_session_id"] or "",
            created_at=row["created_at"] or "",
            updated_at=row["updated_at"] or "",
        )

    async def distill_from_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        query: str,
        answer: str,
    ) -> list[MemoryItem]:
        """调用 `ModelTier.FAST` 从一轮对话中提取候选记忆并写入 `PENDING`（自动跳过已拒绝或已存在项）。"""
        if self._llm is None:
            return []

        messages = [
            Message(role=Role.SYSTEM, content=_DISTILL_SYSTEM_PROMPT),
            Message(
                role=Role.USER,
                content=f"用户问题：\n{query}\n\n助手回答：\n{answer}",
            ),
        ]

        try:
            response = await self._llm.stream_chat(
                messages,
                tier=ModelTier.FAST,
                tools=None,
                temperature=0.0,
            )
            raw = response if isinstance(response, str) else getattr(response, "content", "")
            entries = _parse_memories_payload(str(raw or ""))
        except Exception:
            # 蒸馏属于后台增强能力，任何模型/解析异常都不能影响主对话。
            return []

        created: list[MemoryItem] = []
        for entry in entries:
            category_raw = entry.get("category")
            content_raw = entry.get("content")
            if not isinstance(category_raw, str) or not isinstance(content_raw, str):
                continue
            try:
                category = MemoryCategory(category_raw.strip().lower())
            except ValueError:
                continue
            if not content_raw.strip():
                continue

            item = await self.add_memory(
                user_id=user_id,
                category=category,
                content=content_raw,
                status=MemoryStatus.PENDING,
                source_session_id=session_id,
            )
            if item is not None:
                created.append(item)
        return created

    async def recall(
        self,
        user_id: str,
        query: str,
        *,
        limit: int = 8,
    ) -> list[MemoryItem]:
        """仅从 `ACTIVE` 记忆中召回：优先返回常驻类（profile/preference/interest）+ 与 query 相关的 fact/task。"""
        if limit <= 0:
            return []

        active_items = await self.list_memories(user_id, status=MemoryStatus.ACTIVE)

        resident = [
            item for item in active_items if item.category in _RESIDENT_CATEGORIES
        ]
        others = [
            item for item in active_items if item.category not in _RESIDENT_CATEGORIES
        ]

        query_tokens = set(tokenize_for_bm25(query))

        def _overlap(item: MemoryItem) -> int:
            return len(query_tokens & set(tokenize_for_bm25(item.content)))

        ranked_others = sorted(others, key=_overlap, reverse=True)

        merged: list[MemoryItem] = []
        seen_ids: set[str] = set()
        for item in [*resident, *ranked_others]:
            if item.memory_id in seen_ids:
                continue
            seen_ids.add(item.memory_id)
            merged.append(item)
            if len(merged) >= limit:
                break
        return merged

    async def format_memory_prompt(self, user_id: str, query: str, *, limit: int = 8) -> str:
        """将召回的 ACTIVE 记忆格式化为紧凑的系统上下文段落；无记忆返回空串。"""
        items = await self.recall(user_id, query, limit=limit)
        if not items:
            return ""

        lines = ["[Long-Term User Memory]"]
        for item in items:
            lines.append(f"- {item.category.value}: {item.content}")
        return "\n".join(lines)

    @staticmethod
    def _normalize_content(text: str) -> str:
        """实例级入口：复用模块级内容规范化逻辑。"""
        return _normalize_content(text)


class SearchMemoryArgs(BaseModel):
    query: str = Field(..., description="检索个人长期记忆的查询词。")
    limit: int = Field(default=6, ge=1, le=20, description="最多返回的记忆条数。")


class SearchMemoryTool(BaseTool):
    name = "search_memory"
    description = "检索当前用户已确认生效的跨会话长期记忆（偏好、研究兴趣、已确认事实与待办）。"
    args_schema = SearchMemoryArgs
    can_run_concurrently = True
    risk = ToolRisk.READ

    def __init__(self, manager: MemoryManager, *, default_user_id: str = "default") -> None:
        self._manager = manager
        self._default_user_id = default_user_id

    async def execute(self, args: BaseModel, ctx: ToolExecutionContext) -> tuple[str, dict[str, Any]]:
        assert isinstance(args, SearchMemoryArgs)
        user_id = ctx.extra.get("user_id") or self._default_user_id
        items = await self._manager.recall(user_id, args.query, limit=args.limit)

        metadata = {
            "count": len(items),
            "memory_ids": [item.memory_id for item in items],
        }
        if not items:
            return "No active long-term memory matched this query.", metadata

        lines = [f"Found {len(items)} active long-term memory item(s):"]
        for index, item in enumerate(items, start=1):
            lines.append(f"[{index}] ({item.category.value}) {item.content}")
        return "\n".join(lines), metadata
