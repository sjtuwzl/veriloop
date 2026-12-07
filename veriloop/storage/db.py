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
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from veriloop.core.types import AgentEvent, AgentState, AgentStep, TokenUsage
from veriloop.rag.ingestion import Chunk, Document
from veriloop.rag.retriever import KnowledgeStore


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

    @property
    def db_path(self) -> Path:
        return self._db_path

    async def init_db(self) -> None:
        """初始化数据库目录、WAL 模式以及 4 张核心表与索引（幂等）。"""
        raise NotImplementedError

    async def save_document(
        self,
        doc: Document,
        chunks: list[Chunk],
        embeddings: dict[str, list[float]] | None = None,
    ) -> None:
        """原子保存/更新一篇文档及其全部分块与可选向量。"""
        raise NotImplementedError

    async def load_knowledge_store(self) -> KnowledgeStore:
        """从数据库全量加载文档、分块与向量，并重建 BM25 索引返回 KnowledgeStore。"""
        raise NotImplementedError

    async def save_turn(
        self,
        state: AgentState,
        *,
        turn_id: str | None = None,
        context_token_scale: float | None = None,
        is_completed: bool | None = None,
    ) -> str:
        """保存单轮 Agent 执行结果与轨迹，返回 turn_id。"""
        raise NotImplementedError

    async def update_turn_checkpoint(
        self,
        turn_id: str,
        checkpoint_summary: str,
        *,
        degraded: bool = False,
    ) -> bool:
        """仅更新指定轮次的上下文压缩点摘要与降级标记；命中更新返回 True，否则 False。"""
        raise NotImplementedError

    async def get_session_turns(
        self,
        session_id: str,
        *,
        completed_only: bool = True,
        limit: int = 50,
    ) -> list[StoredTurn]:
        """按时间正序（旧 -> 新）返回指定会话最近 `limit` 轮记录。"""
        raise NotImplementedError

    async def get_latest_checkpoint(
        self,
        session_id: str,
    ) -> tuple[str, str, bool] | None:
        """倒序扫描会话，返回最新一条带非空压缩点的 `(turn_id, summary, degraded)`。"""
        raise NotImplementedError

    async def get_latest_token_scale(self, session_id: str) -> float | None:
        """返回会话最近一次记录的 `context_token_scale` 校准系数。"""
        raise NotImplementedError

    async def save_trace_event(
        self,
        session_id: str,
        request_id: str,
        event: AgentEvent,
    ) -> None:
        """记录一条细粒度引擎事件到 traces 表。"""
        raise NotImplementedError

    async def get_trace_events(self, request_id: str) -> list[dict[str, Any]]:
        """按写入顺序返回指定 request_id 的全部事件记录。"""
        raise NotImplementedError
