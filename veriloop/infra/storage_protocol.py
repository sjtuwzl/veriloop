"""存储层抽象协议（StorageBackend）与 MySQL 连接配置模型。

将业务层与底层 SQLiteStorage 解耦：默认开箱使用零依赖 SQLite，
生产多实例部署时可按同一协议切换至 MySQL / PostgreSQL 异步连接池。
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from pydantic import BaseModel

from veriloop.core.types import AgentEvent, AgentState
from veriloop.rag.ingestion import Chunk, Document
from veriloop.rag.retriever import KnowledgeStore


class MySQLConfig(BaseModel):
    """可选关系型数据库配置（通过 VERILOOP_MYSQL_DSN 注入）。"""

    dsn: str = ""
    pool_size: int = 10
    max_overflow: int = 20
    pool_recycle_sec: int = 1800


@runtime_checkable
class StorageBackend(Protocol):
    """VeriLoop 统一持久化存储协议（由 SQLiteStorage 原生实现，可扩展至 MySQL）。"""

    async def init_db(self) -> None: ...

    async def save_document(
        self,
        doc: Document,
        chunks: list[Chunk],
        embeddings: dict[str, list[float]] | None = None,
    ) -> None: ...

    async def load_knowledge_store(self) -> KnowledgeStore: ...

    async def delete_document(self, doc_id: str) -> bool: ...

    async def save_turn(
        self,
        state: AgentState,
        *,
        context_checkpoint: str | None = None,
        checkpoint_degraded: bool = False,
        context_token_scale: float | None = None,
        is_completed: bool = True,
    ) -> str: ...

    async def save_trace_event(
        self,
        session_id: str,
        request_id: str,
        event: AgentEvent,
    ) -> None: ...

    async def close(self) -> None: ...
