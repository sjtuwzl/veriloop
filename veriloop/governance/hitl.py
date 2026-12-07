"""两段式人机协同审批与挂起恢复（HITLBroker）。

核心工程设计（借鉴 WeKnora `docs/design/agent-hitl-suspend-resume.md`）：
1. 进入交互的瞬间（而非超时后）即把 `ApprovalRequest` 与完整恢复快照落库到 SQLite，防止进程崩溃丢状态。
2. 两段式等待：
   - **短等待阶段（Hot）**：协程在内存里通过 `asyncio.Event` 等待最多 `hot_wait_timeout_sec`，
     用户在线审批时零额外延迟原地继续执行；
   - **长挂起阶段（Suspended）**：超过短等待阈值且 `suspendable=True` 时，以 CAS 方式将状态推进为
     `SUSPENDED` 并抛出 `HITLSuspendedError`，释放协程占用；用户数小时后审批完成，任意新实例可从
     SQLite 快照恢复执行；若 `suspendable=False`，超时直接转 `EXPIRED` 并返回拒绝。
3. 严格单次终态：已进入终态（APPROVED / REJECTED / EXPIRED / CANCELED）的请求禁止重复 resolve，防止副作用重放。
"""

from __future__ import annotations

import asyncio
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from veriloop.tools.base import ToolRisk


class PromptStatus(StrEnum):
    PENDING = "pending"
    SUSPENDED = "suspended"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELED = "canceled"


class ApprovalRequest(BaseModel):
    prompt_id: str
    session_id: str
    request_id: str
    tool_call_id: str
    tool_name: str
    risk: ToolRisk
    arguments: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    suspendable: bool = True
    status: PromptStatus = PromptStatus.PENDING
    snapshot_json: str = ""
    decision_reason: str = ""
    modified_args: dict[str, Any] | None = None
    allow_in_session: bool = False
    created_at: str = ""
    resolved_at: str | None = None


class ApprovalResolution(BaseModel):
    approved: bool
    reason: str = ""
    modified_args: dict[str, Any] | None = None
    allow_in_session: bool = False


class HITLSuspendedError(RuntimeError):
    """交互请求超出短等待阈值已安全落库挂起，调用方应暂停当前运行并释放协程。"""

    def __init__(self, prompt_id: str, message: str | None = None) -> None:
        self.prompt_id = prompt_id
        super().__init__(message or f"HITL prompt '{prompt_id}' suspended awaiting user decision")


class HITLBroker:
    """基于 SQLite + asyncio.Event 的两段式人工审批代理。"""

    def __init__(
        self,
        db_path: str | Path,
        *,
        hot_wait_timeout_sec: float = 120.0,
    ) -> None:
        self._db_path = Path(db_path)
        self.hot_wait_timeout_sec = hot_wait_timeout_sec
        self._lock = asyncio.Lock()
        self._waiters: dict[str, asyncio.Event] = {}
        self._resolutions: dict[str, ApprovalResolution] = {}

    async def init_db(self) -> None:
        """初始化 SQLite `hitl_prompts` 表与索引（幂等）。"""
        raise NotImplementedError

    async def request_and_wait(
        self,
        *,
        session_id: str,
        request_id: str,
        tool_call_id: str,
        tool_name: str,
        risk: ToolRisk,
        arguments: dict[str, Any],
        summary: str = "",
        suspendable: bool = True,
        snapshot: dict[str, Any] | None = None,
        hot_wait_timeout_sec: float | None = None,
    ) -> ApprovalResolution:
        """发起审批请求并进入两段式等待：先落库快照，热等超时后按 suspendable 决定挂起或过期拒绝。"""
        raise NotImplementedError

    async def resolve(
        self,
        prompt_id: str,
        resolution: ApprovalResolution,
    ) -> ApprovalRequest:
        """用户批准或拒绝指定审批请求（CAS 更新数据库状态并唤醒内存 waiter）。

        仅允许处于 `PENDING` 或 `SUSPENDED` 状态的请求被裁决；若不存在或已终态则抛 `ValueError`。
        """
        raise NotImplementedError

    async def get_prompt(self, prompt_id: str) -> ApprovalRequest | None:
        """查询单条审批请求详情。"""
        raise NotImplementedError

    async def list_pending(self, *, session_id: str | None = None) -> list[ApprovalRequest]:
        """列出所有仍等待人工处理的请求（状态为 `PENDING` 或 `SUSPENDED`）。"""
        raise NotImplementedError

    async def load_resume_snapshot(self, prompt_id: str) -> dict[str, Any] | None:
        """读取审批请求持久化的恢复快照字典，供挂起后重建运行态使用。"""
        raise NotImplementedError
