"""统一执行权限判定矩阵（ExecutionPolicy）。

核心工程设计（借鉴 WeKnora `docs/design/agent-permission-model.md`）：
把分散在各工具里的审批判断收敛为单一决策函数 `Decide(Action) -> ALLOW | ASK | DENY`：
1. 三档执行权限（AccessLevel）：
   - `READ_ONLY`：仅允许只读操作，任何 WRITE / DESTRUCTIVE 一律 DENY；
   - `CONFIRM`：只读放行；WRITE 命中会话授权放行否则 ASK；DESTRUCTIVE 或 always_confirm 必 ASK；
   - `AUTO_WRITE`：只读与常规 WRITE 自动放行；DESTRUCTIVE 或 always_confirm 仍需 ASK。
2. 三种运行模式（RunMode）：
   - `ATTENDED`：交互式界面，`ASK` 可等待审批或挂起；
   - `DEFERRED`：后台自动化，`ASK` 直接走持久化挂起等待人工后续处理；
   - `UNATTENDED`：无界面渠道（API/IM），无法展示审批卡片，所有 `ASK` 自动收敛为 `DENY`。
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel

from veriloop.tools.base import ToolRisk


class AccessLevel(StrEnum):
    READ_ONLY = "read_only"
    CONFIRM = "confirm"
    AUTO_WRITE = "auto_write"


class RunMode(StrEnum):
    ATTENDED = "attended"
    DEFERRED = "deferred"
    UNATTENDED = "unattended"


class DecisionKind(StrEnum):
    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


class Action(BaseModel):
    """待权限裁决的一次具体工具动作描述。"""

    tool_name: str
    risk: ToolRisk
    always_confirm: bool = False
    resource: str = ""
    summary: str = ""

    @property
    def grant_key(self) -> str:
        """生成稳定授权键，用于匹配会话级已授予权限。"""
        return f"{self.tool_name}:{self.risk.value}:{self.resource}"


class PolicyDecision(BaseModel):
    decision: DecisionKind
    reason: str = ""
    matched_grant: str | None = None


class ExecutionPolicy:
    """统一执行策略裁决器。"""

    def __init__(
        self,
        *,
        access_level: AccessLevel = AccessLevel.CONFIRM,
        run_mode: RunMode = RunMode.ATTENDED,
        session_grants: set[str] | None = None,
    ) -> None:
        self.access_level = access_level
        self.run_mode = run_mode
        self._session_grants: set[str] = set(session_grants or set())

    def grant(self, action: Action) -> str:
        """授予当前会话针对该动作的免重复审批权限（仅对非 always_confirm 的 WRITE 生效）。"""
        raise NotImplementedError

    def has_grant(self, action: Action) -> bool:
        return action.grant_key in self._session_grants

    def decide(self, action: Action) -> PolicyDecision:
        """统一权限决策函数：综合 AccessLevel、RunMode、Action.risk、always_confirm 与会话授权给出裁决。"""
        raise NotImplementedError
