"""本地 SQLite 异步持久化层（SQLiteStorage）。

设计要点：
1. 基于 Python 标准库 `sqlite3` + `asyncio.to_thread`，零外部数据库依赖，Windows 本机开箱即用。
2. 开启 WAL 模式（非 `:memory:` 时）+ 串行化异步锁，避免并发写入触发 `database is locked`。
3. 统一持久化四类核心资产：
   - `documents` & `chunks`（含向量 JSON）：启动后可直接重建完整 `KnowledgeStore`；
   - `turns`：完整保存每轮对话的 `AgentStep` 轨迹、`TokenUsage`、`context_checkpoint` 压缩点
     以及 `context_token_scale` 自校准系数（为 Step 6 上下文工程打好数据底座）；
   - `traces`：保存每条 `AgentEvent` 细粒度遥测日志（为 Step 11 轨迹评测与可视化打好底座）。
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from veriloop.core.types import AgentEvent, AgentState, AgentStep, TokenUsage
from veriloop.rag.ingestion import Chunk, Document
from veriloop.rag.retriever import KnowledgeStore


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source_path TEXT NOT NULL DEFAULT '',
    total_chunks INTEGER NOT NULL DEFAULT 0,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT ''
);

CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    doc_title TEXT NOT NULL DEFAULT '',
    chunk_index INTEGER NOT NULL DEFAULT 0,
    section_path TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    char_start INTEGER NOT NULL DEFAULT 0,
    char_end INTEGER NOT NULL DEFAULT 0,
    embedding_json TEXT,
    FOREIGN KEY (doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_doc_order
    ON chunks(doc_id, chunk_index);

CREATE TABLE IF NOT EXISTS turns (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    turn_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    query TEXT NOT NULL DEFAULT '',
    final_answer TEXT NOT NULL DEFAULT '',
    steps_json TEXT NOT NULL DEFAULT '[]',
    total_usage_json TEXT NOT NULL DEFAULT '{}',
    context_checkpoint TEXT,
    checkpoint_degraded INTEGER NOT NULL DEFAULT 0,
    context_token_scale REAL,
    is_completed INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_turns_session_created
    ON turns(session_id, created_at DESC, turn_id DESC);

CREATE TABLE IF NOT EXISTS traces (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    round_index INTEGER NOT NULL DEFAULT 0,
    payload_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_traces_request_seq
    ON traces(request_id, seq);
"""


def _utc_now_iso() -> str:
    """精确到微秒的 UTC ISO 时间戳（同毫秒内仍可稳定排序，最终由 seq 兜底）。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class StoredTurn(BaseModel):
    """落库的一轮完整问答记录。"""

    turn_id: str
    session_id: str
    request_id: str
    query: str
    final_answer: str = ""
    steps: list[AgentStep] = Field(default_factory=list)
    total_usage: TokenUsage = Field(default_factory=TokenUsage)
    context_checkpoint: str | None = None
    checkpoint_degraded: bool = False
    context_token_scale: float | None = None
    is_completed: bool = True
    created_at: str = ""


class SQLiteStorage:
    """面向 VeriLoop 的轻量异步 SQLite 存储引擎。"""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._lock = asyncio.Lock()
        # 所有数据库访问都经 self._lock 串行化后丢进线程池；连接以
        # check_same_thread=False 创建，避免跨线程复用时报错。
        self._conn: sqlite3.Connection | None = None

    @property
    def db_path(self) -> Path:
        return self._db_path

    # ------------------------------------------------------------------
    # 连接与建表
    # ------------------------------------------------------------------

    async def init_db(self) -> None:
        """初始化数据库目录、WAL 模式以及 4 张核心表与索引（幂等）。"""
        async with self._lock:
            await asyncio.to_thread(self._init_sync)

    def _init_sync(self) -> None:
        conn = self._get_conn()
        # 再次执行 IF NOT EXISTS 脚本，保证重复调用 init_db 完全幂等。
        self._create_schema(conn)
        conn.commit()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = self._open_connection()
        return self._conn

    def _open_connection(self) -> sqlite3.Connection:
        db_str = str(self._db_path)
        if db_str == ":memory:":
            conn = sqlite3.connect(":memory:", timeout=30.0, check_same_thread=False)
        else:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(db_str, timeout=30.0, check_same_thread=False)
            # 内存库无需 WAL；文件库开启 WAL 提升读写并发稳定性。
            conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA synchronous=NORMAL")
        self._create_schema(conn)
        conn.commit()
        return conn

    @staticmethod
    def _create_schema(conn: sqlite3.Connection) -> None:
        conn.executescript(_SCHEMA_SQL)

    # ------------------------------------------------------------------
    # 文档与分块持久化
    # ------------------------------------------------------------------

    async def save_document(
        self,
        doc: Document,
        chunks: list[Chunk],
        embeddings: dict[str, list[float]] | None = None,
    ) -> None:
        """原子保存/更新一篇文档及其全部分块与可选向量。"""
        async with self._lock:
            await asyncio.to_thread(
                self._save_document_sync, doc, list(chunks), embeddings
            )

    def _save_document_sync(
        self,
        doc: Document,
        chunks: list[Chunk],
        embeddings: dict[str, list[float]] | None,
    ) -> None:
        conn = self._get_conn()
        metadata_json = json.dumps(doc.metadata or {}, ensure_ascii=False, default=str)

        with conn:  # 单事务：文档 upsert + 全量替换分块
            conn.execute(
                """
                INSERT INTO documents
                    (doc_id, title, source_path, total_chunks, metadata_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    title = excluded.title,
                    source_path = excluded.source_path,
                    total_chunks = excluded.total_chunks,
                    metadata_json = excluded.metadata_json
                """,
                (
                    doc.doc_id,
                    doc.title,
                    doc.source_path,
                    len(chunks),
                    metadata_json,
                    _utc_now_iso(),
                ),
            )
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc.doc_id,))

            rows: list[tuple[Any, ...]] = []
            for chunk in chunks:
                embedding_json: str | None = None
                if embeddings is not None:
                    vector = embeddings.get(chunk.chunk_id)
                    if vector is not None:
                        embedding_json = json.dumps(
                            [float(value) for value in vector], ensure_ascii=False
                        )
                rows.append(
                    (
                        chunk.chunk_id,
                        chunk.doc_id,
                        chunk.doc_title,
                        chunk.chunk_index,
                        chunk.section_path,
                        chunk.content,
                        chunk.char_start,
                        chunk.char_end,
                        embedding_json,
                    )
                )

            if rows:
                conn.executemany(
                    """
                    INSERT OR REPLACE INTO chunks
                        (chunk_id, doc_id, doc_title, chunk_index, section_path,
                         content, char_start, char_end, embedding_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    rows,
                )

    async def load_knowledge_store(self) -> KnowledgeStore:
        """从数据库全量加载文档、分块与向量，并重建 BM25 索引返回 KnowledgeStore。"""
        async with self._lock:
            return await asyncio.to_thread(self._load_knowledge_store_sync)

    def _load_knowledge_store_sync(self) -> KnowledgeStore:
        conn = self._get_conn()
        store = KnowledgeStore()

        doc_rows = conn.execute(
            """
            SELECT doc_id, title, source_path, total_chunks, metadata_json
            FROM documents
            ORDER BY created_at ASC, doc_id ASC
            """
        ).fetchall()

        for doc_row in doc_rows:
            try:
                metadata = json.loads(doc_row["metadata_json"] or "{}")
            except (TypeError, ValueError):
                metadata = {}
            if not isinstance(metadata, dict):
                metadata = {}

            doc = Document(
                doc_id=doc_row["doc_id"],
                title=doc_row["title"],
                source_path=doc_row["source_path"] or "",
                total_chunks=int(doc_row["total_chunks"] or 0),
                metadata=metadata,
            )

            chunk_rows = conn.execute(
                """
                SELECT chunk_id, doc_id, doc_title, chunk_index, section_path,
                       content, char_start, char_end, embedding_json
                FROM chunks
                WHERE doc_id = ?
                ORDER BY chunk_index ASC, chunk_id ASC
                """,
                (doc.doc_id,),
            ).fetchall()

            chunks: list[Chunk] = []
            vectors: list[list[float]] = []
            all_have_vectors = bool(chunk_rows)

            for chunk_row in chunk_rows:
                chunks.append(
                    Chunk(
                        chunk_id=chunk_row["chunk_id"],
                        doc_id=chunk_row["doc_id"],
                        doc_title=chunk_row["doc_title"] or "",
                        chunk_index=int(chunk_row["chunk_index"] or 0),
                        section_path=chunk_row["section_path"] or "",
                        content=chunk_row["content"] or "",
                        char_start=int(chunk_row["char_start"] or 0),
                        char_end=int(chunk_row["char_end"] or 0),
                    )
                )
                vector = self._load_embedding(chunk_row["embedding_json"])
                if vector is None:
                    all_have_vectors = False
                else:
                    vectors.append(vector)

            if all_have_vectors and len(vectors) == len(chunks):
                store.add_document(doc, chunks, embeddings=vectors)
            else:
                # 向量缺失/损坏时仍恢复文档与 BM25，只是该文档不参与向量召回。
                store.add_document(doc, chunks)

        return store

    @staticmethod
    def _load_embedding(raw: Any) -> list[float] | None:
        if not raw:
            return None
        try:
            loaded = json.loads(raw)
        except (TypeError, ValueError):
            return None
        if not isinstance(loaded, list) or not loaded:
            return None
        try:
            return [float(value) for value in loaded]
        except (TypeError, ValueError):
            return None

    # ------------------------------------------------------------------
    # 轮次持久化
    # ------------------------------------------------------------------

    async def save_turn(
        self,
        state: AgentState,
        *,
        turn_id: str | None = None,
        context_token_scale: float | None = None,
        is_completed: bool | None = None,
    ) -> str:
        """保存单轮 Agent 执行结果与轨迹，返回 turn_id。"""
        async with self._lock:
            return await asyncio.to_thread(
                self._save_turn_sync,
                state,
                turn_id,
                context_token_scale,
                is_completed,
            )

    def _save_turn_sync(
        self,
        state: AgentState,
        turn_id: str | None,
        context_token_scale: float | None,
        is_completed: bool | None,
    ) -> str:
        conn = self._get_conn()
        resolved_turn_id = turn_id or uuid.uuid4().hex
        completed = state.is_complete if is_completed is None else bool(is_completed)
        steps_json = json.dumps(
            [step.model_dump(mode="json") for step in state.steps],
            ensure_ascii=False,
            default=str,
        )
        total_usage_json = state.total_usage.model_dump_json()

        with conn:
            conn.execute(
                """
                INSERT INTO turns
                    (turn_id, session_id, request_id, query, final_answer,
                     steps_json, total_usage_json, context_checkpoint,
                     checkpoint_degraded, context_token_scale, is_completed,
                     created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(turn_id) DO UPDATE SET
                    session_id = excluded.session_id,
                    request_id = excluded.request_id,
                    query = excluded.query,
                    final_answer = excluded.final_answer,
                    steps_json = excluded.steps_json,
                    total_usage_json = excluded.total_usage_json,
                    context_token_scale = COALESCE(
                        excluded.context_token_scale, turns.context_token_scale
                    ),
                    is_completed = excluded.is_completed
                """,
                (
                    resolved_turn_id,
                    state.session_id,
                    state.request_id,
                    state.query,
                    state.final_answer or "",
                    steps_json,
                    total_usage_json,
                    None,
                    0,
                    context_token_scale,
                    1 if completed else 0,
                    _utc_now_iso(),
                ),
            )
        return resolved_turn_id

    async def update_turn_checkpoint(
        self,
        turn_id: str,
        checkpoint_summary: str,
        *,
        degraded: bool = False,
    ) -> bool:
        """仅更新指定轮次的上下文压缩点摘要与降级标记；命中更新返回 True，否则 False。"""
        async with self._lock:
            return await asyncio.to_thread(
                self._update_turn_checkpoint_sync,
                turn_id,
                checkpoint_summary,
                degraded,
            )

    def _update_turn_checkpoint_sync(
        self,
        turn_id: str,
        checkpoint_summary: str,
        degraded: bool,
    ) -> bool:
        conn = self._get_conn()
        with conn:
            cursor = conn.execute(
                """
                UPDATE turns
                SET context_checkpoint = ?, checkpoint_degraded = ?
                WHERE turn_id = ?
                """,
                (checkpoint_summary, 1 if degraded else 0, turn_id),
            )
        return cursor.rowcount > 0

    async def get_session_turns(
        self,
        session_id: str,
        *,
        completed_only: bool = True,
        limit: int = 50,
    ) -> list[StoredTurn]:
        """按时间正序（旧 -> 新）返回指定会话最近 `limit` 轮记录。"""
        async with self._lock:
            return await asyncio.to_thread(
                self._get_session_turns_sync,
                session_id,
                completed_only,
                limit,
            )

    def _get_session_turns_sync(
        self,
        session_id: str,
        completed_only: bool,
        limit: int,
    ) -> list[StoredTurn]:
        if limit <= 0:
            return []
        conn = self._get_conn()
        sql = "SELECT * FROM turns WHERE session_id = ?"
        params: list[Any] = [session_id]
        if completed_only:
            sql += " AND is_completed = 1"
        # created_at 精确到微秒；seq 兜底保证同时间戳写入顺序绝对稳定。
        sql += " ORDER BY created_at DESC, seq DESC LIMIT ?"
        params.append(int(limit))

        rows = conn.execute(sql, params).fetchall()
        return [self._row_to_stored_turn(row) for row in reversed(rows)]

    @staticmethod
    def _row_to_stored_turn(row: sqlite3.Row) -> StoredTurn:
        try:
            raw_steps = json.loads(row["steps_json"] or "[]")
        except (TypeError, ValueError):
            raw_steps = []
        steps: list[AgentStep] = []
        if isinstance(raw_steps, list):
            for item in raw_steps:
                try:
                    steps.append(AgentStep.model_validate(item))
                except (TypeError, ValueError):
                    continue

        try:
            total_usage = TokenUsage.model_validate_json(
                row["total_usage_json"] or "{}"
            )
        except (TypeError, ValueError):
            total_usage = TokenUsage()

        raw_scale = row["context_token_scale"]

        return StoredTurn(
            turn_id=row["turn_id"],
            session_id=row["session_id"],
            request_id=row["request_id"],
            query=row["query"] or "",
            final_answer=row["final_answer"] or "",
            steps=steps,
            total_usage=total_usage,
            context_checkpoint=row["context_checkpoint"],
            checkpoint_degraded=bool(row["checkpoint_degraded"]),
            context_token_scale=None if raw_scale is None else float(raw_scale),
            is_completed=bool(row["is_completed"]),
            created_at=row["created_at"] or "",
        )

    async def get_latest_checkpoint(
        self,
        session_id: str,
    ) -> tuple[str, str, bool] | None:
        """倒序扫描会话，返回最新一条带非空压缩点的 `(turn_id, summary, degraded)`。"""
        async with self._lock:
            return await asyncio.to_thread(
                self._get_latest_checkpoint_sync, session_id
            )

    def _get_latest_checkpoint_sync(
        self, session_id: str
    ) -> tuple[str, str, bool] | None:
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT turn_id, context_checkpoint, checkpoint_degraded
            FROM turns
            WHERE session_id = ?
              AND context_checkpoint IS NOT NULL
              AND context_checkpoint != ''
            ORDER BY created_at DESC, seq DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()
        if row is None:
            return None
        return (
            row["turn_id"],
            row["context_checkpoint"],
            bool(row["checkpoint_degraded"]),
        )

    async def get_latest_token_scale(self, session_id: str) -> float | None:
        """返回会话最近一次记录的 `context_token_scale` 校准系数。"""
        async with self._lock:
            return await asyncio.to_thread(
                self._get_latest_token_scale_sync, session_id
            )

    def _get_latest_token_scale_sync(self, session_id: str) -> float | None:
        conn = self._get_conn()
        row = conn.execute(
            """
            SELECT context_token_scale
            FROM turns
            WHERE session_id = ? AND context_token_scale IS NOT NULL
            ORDER BY created_at DESC, seq DESC
            LIMIT 1
            """,
            (session_id,),
        ).fetchone()
        if row is None or row["context_token_scale"] is None:
            return None
        return float(row["context_token_scale"])

    # ------------------------------------------------------------------
    # 遥测事件
    # ------------------------------------------------------------------

    async def save_trace_event(
        self,
        session_id: str,
        request_id: str,
        event: AgentEvent,
    ) -> None:
        """记录一条细粒度引擎事件到 traces 表。"""
        async with self._lock:
            await asyncio.to_thread(
                self._save_trace_event_sync, session_id, request_id, event
            )

    def _save_trace_event_sync(
        self,
        session_id: str,
        request_id: str,
        event: AgentEvent,
    ) -> None:
        conn = self._get_conn()
        event_type = getattr(event.type, "value", str(event.type))
        payload_json = json.dumps(event.data or {}, ensure_ascii=False, default=str)
        timestamp = (
            event.timestamp.isoformat()
            if isinstance(event.timestamp, datetime)
            else _utc_now_iso()
        )
        with conn:
            conn.execute(
                """
                INSERT INTO traces
                    (session_id, request_id, event_type, round_index,
                     payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id,
                    request_id,
                    event_type,
                    int(event.round_index),
                    payload_json,
                    timestamp,
                ),
            )

    async def get_trace_events(self, request_id: str) -> list[dict[str, Any]]:
        """按写入顺序返回指定 request_id 的全部事件记录。"""
        async with self._lock:
            return await asyncio.to_thread(self._get_trace_events_sync, request_id)

    def _get_trace_events_sync(self, request_id: str) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT session_id, request_id, event_type, round_index,
                   payload_json, created_at
            FROM traces
            WHERE request_id = ?
            ORDER BY seq ASC
            """,
            (request_id,),
        ).fetchall()

        events: list[dict[str, Any]] = []
        for row in rows:
            try:
                data = json.loads(row["payload_json"] or "{}")
            except (TypeError, ValueError):
                data = {}
            events.append(
                {
                    "session_id": row["session_id"],
                    "request_id": row["request_id"],
                    "event_type": row["event_type"],
                    "round_index": int(row["round_index"] or 0),
                    "data": data,
                    "timestamp": row["created_at"],
                }
            )
        return events

    async def delete_document(self, doc_id: str) -> bool:
        """删除指定文档及其关联分块（依赖 ON DELETE CASCADE）。"""
        async with self._lock:
            return await asyncio.to_thread(self._delete_document_sync, doc_id)

    def _delete_document_sync(self, doc_id: str) -> bool:
        conn = self._get_conn()
        with conn:
            cur = conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
            return cur.rowcount > 0

    async def list_sessions(self) -> list[dict[str, Any]]:
        """按最近活跃时间列出所有对话会话及其轮数。"""
        async with self._lock:
            return await asyncio.to_thread(self._list_sessions_sync)

    def _list_sessions_sync(self) -> list[dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute(
            """
            SELECT session_id,
                   COUNT(*) AS turn_count,
                   MAX(created_at) AS last_active,
                   (SELECT query FROM turns t2
                    WHERE t2.session_id = turns.session_id
                    ORDER BY t2.seq ASC LIMIT 1) AS first_query
            FROM turns
            GROUP BY session_id
            ORDER BY last_active DESC
            """
        ).fetchall()
        return [
            {
                "session_id": row["session_id"],
                "turn_count": int(row["turn_count"] or 0),
                "last_active": row["last_active"] or "",
                "first_query": row["first_query"] or "",
            }
            for row in rows
        ]

    async def clear_session(self, session_id: str) -> int:
        """清空指定会话的历史轮次与遥测轨迹。"""
        async with self._lock:
            return await asyncio.to_thread(self._clear_session_sync, session_id)

    def _clear_session_sync(self, session_id: str) -> int:
        conn = self._get_conn()
        with conn:
            cur = conn.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
            conn.execute("DELETE FROM traces WHERE session_id = ?", (session_id,))
            return cur.rowcount

    async def close(self) -> None:
        """关闭 SQLite 连接以释放文件句柄。"""
        async with self._lock:
            if self._conn is not None:
                await asyncio.to_thread(self._conn.close)
                self._conn = None
