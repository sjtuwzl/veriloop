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
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from veriloop.tools.base import BaseTool, ToolExecutionContext, ToolRisk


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

    async def init_db(self) -> None:
        """幂等创建 `memories` 表与索引。"""
        raise NotImplementedError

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
        raise NotImplementedError

    async def confirm(self, memory_id: str) -> MemoryItem:
        """将 PENDING 记忆确认为 ACTIVE；不存在抛 ValueError。"""
        raise NotImplementedError

    async def reject(self, memory_id: str) -> MemoryItem:
        """拒绝记忆并标记为 REJECTED（留下抑制记录防止后台重复抽取）；不存在抛 ValueError。"""
        raise NotImplementedError

    async def list_memories(
        self,
        user_id: str,
        *,
        status: MemoryStatus | None = None,
    ) -> list[MemoryItem]:
        """按更新时间倒序列出指定用户的记忆条目。"""
        raise NotImplementedError

    async def distill_from_turn(
        self,
        *,
        user_id: str,
        session_id: str,
        query: str,
        answer: str,
    ) -> list[MemoryItem]:
        """调用 `ModelTier.FAST` 从一轮对话中提取候选记忆并写入 `PENDING`（自动跳过已拒绝或已存在项）。"""
        raise NotImplementedError

    async def recall(
        self,
        user_id: str,
        query: str,
        *,
        limit: int = 8,
    ) -> list[MemoryItem]:
        """仅从 `ACTIVE` 记忆中召回：优先返回常驻类（profile/preference/interest）+ 与 query 相关的 fact/task。"""
        raise NotImplementedError

    async def format_memory_prompt(self, user_id: str, query: str, *, limit: int = 8) -> str:
        """将召回的 ACTIVE 记忆格式化为紧凑的系统上下文段落；无记忆返回空串。"""
        raise NotImplementedError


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
        raise NotImplementedError
