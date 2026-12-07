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
        if not action.always_confirm and action.risk == ToolRisk.WRITE:
            self._session_grants.add(action.grant_key)
        return action.grant_key

    def has_grant(self, action: Action) -> bool:
        return action.grant_key in self._session_grants

    def _ask_or_deny(self, reason: str) -> PolicyDecision:
        """按运行模式把「需要审批」收敛为 ASK 或 DENY。

        UNATTENDED 渠道没有可展示审批卡片的界面，因此所有 ASK 必须自动拒绝；
        ATTENDED / DEFERRED 则允许上层进入交互等待或持久化挂起。
        """
        if self.run_mode == RunMode.UNATTENDED:
            return PolicyDecision(
                decision=DecisionKind.DENY,
                reason=f"无人值守模式无法发起人工审批，已自动拒绝：{reason}",
            )
        return PolicyDecision(decision=DecisionKind.ASK, reason=reason)

    def decide(self, action: Action) -> PolicyDecision:
        """统一权限决策函数：综合 AccessLevel、RunMode、Action.risk、always_confirm 与会话授权给出裁决。"""
        # 1) 常规只读操作零审批放行；always_confirm 的只读工具仍走人工确认。
        if action.risk == ToolRisk.READ and not action.always_confirm:
            return PolicyDecision(
                decision=DecisionKind.ALLOW,
                reason="只读操作，直接放行",
            )

        # 2) 只读权限下，任何写/破坏性操作一律拒绝。
        if self.access_level == AccessLevel.READ_ONLY and action.risk != ToolRisk.READ:
            return PolicyDecision(
                decision=DecisionKind.DENY,
                reason="当前执行权限为 READ_ONLY，禁止写或破坏性操作",
            )

        # 3) 强制确认与破坏性操作必须经过人工审批。
        if action.always_confirm:
            return self._ask_or_deny("该工具被标记为 always_confirm，必须人工确认")
        if action.risk == ToolRisk.DESTRUCTIVE:
            return self._ask_or_deny("破坏性/外部副作用操作，必须人工确认")

        # 4) 写操作：AUTO_WRITE 自动放行；CONFIRM 命中会话授权才放行。
        if action.risk == ToolRisk.WRITE:
            if self.access_level == AccessLevel.AUTO_WRITE:
                return PolicyDecision(
                    decision=DecisionKind.ALLOW,
                    reason="AUTO_WRITE 权限下常规写操作自动放行",
                )
            if action.grant_key in self._session_grants:
                return PolicyDecision(
                    decision=DecisionKind.ALLOW,
                    reason="命中当前会话已授予的免重复审批权限",
                    matched_grant=action.grant_key,
                )
            return self._ask_or_deny("写操作需要人工确认")

        # 5) 未知风险等级按最保守方式处理，避免绕过审批。
        return self._ask_or_deny("未知风险等级，保守要求人工确认")
