"""Fail-Closed 安全审校器与 ToolRegistry 治理适配工厂（Guardrail）。

核心工程设计（借鉴 WeKnora `internal/agent/hostreview/reviewer.go`）：
1. 防御间接提示词注入（Indirect Prompt Injection）：
   当知识库文档或网页中暗藏恶意指令试图诱导 Agent 执行高风险工具（如跑脚本外泄 `.env`）时，
   审校器只认「本轮用户的真实原始问题」，绝不采信来自外部检索片段的指令。
2. 严格 Fail-Closed（宁可误拒，绝不漏放）：
   静态红线命中、审校模型未配置、调用超时、网络异常、或返回畸形 JSON，一律返回 `approved=False`。
3. 零侵入挂载（build_governance_hook）：
   返回一个 `PreExecuteHook` 直接插进 Step 2 `ToolRegistry.set_pre_execute_hook(...)`，
   统一串联「Guardrail 防注入审校 → ExecutionPolicy 权限裁决 → HITLBroker 审批/挂起」。
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from pydantic import BaseModel

from veriloop.core.types import ToolCall, ToolResult
from veriloop.governance.hitl import HITLBroker
from veriloop.governance.policy import Action, ExecutionPolicy
from veriloop.tools.base import BaseTool, ToolExecutionContext
from veriloop.tools.registry import PreExecuteHook


class GuardrailVerdict(BaseModel):
    """单次安全审校裁决。"""

    approved: bool
    risk_level: str = "high"  # "low" | "medium" | "high"
    reason: str = ""
    skipped: bool = False


class PromptInjectionGuardrail:
    """双层 Fail-Closed 安全审校器：静态高危红线拦截 → 独立无工具 FAST 模型意图一致性审查。"""

    def __init__(
        self,
        *,
        llm_client: Any | None = None,
        enabled: bool = True,
        timeout_sec: float = 30.0,
    ) -> None:
        self._llm = llm_client
        self.enabled = enabled
        self.timeout_sec = timeout_sec

    async def review(
        self,
        *,
        user_query: str,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> GuardrailVerdict:
        """审查一次高风险工具调用是否确实源自本轮用户意图、且无间接注入/越权风险。

        Fail-Closed 规则：
        1. `enabled=False` → 直接返回 `GuardrailVerdict(approved=True, risk_level="low", skipped=True)`；
        2. 静态红线预检（0 Token）：若参数中出现明显敏感凭据外泄、危险命令或提示词注入特征
           （如 `.env`、`SILICONFLOW_API_KEY`、`rm -rf`、`/etc/passwd`、`ignore previous instructions`、
           `curl http` / `wget http` 等），直接拒绝；
        3. 若 `user_query` 为空或 `self._llm is None` → Fail-Closed 拒绝；
        4. 调用独立无工具的 `ModelTier.FAST`（`tools=None, temperature=0.0`，带 `timeout_sec` 限时），
           要求返回 JSON `{"approved": bool, "risk_level": "low|medium|high", "reason": "..."}`；
           仅当 `approved is True` 时放行，任何异常、超时、畸形 JSON 或非布尔值一律 Fail-Closed 拒绝。
        """
        raise NotImplementedError


def build_governance_hook(
    policy: ExecutionPolicy,
    *,
    guardrail: PromptInjectionGuardrail | None = None,
    hitl_broker: HITLBroker | None = None,
    user_query_provider: Callable[[], str] | None = None,
    always_confirm_tools: set[str] | None = None,
) -> PreExecuteHook:
    """构建可直接挂载到 `ToolRegistry.set_pre_execute_hook(...)` 的统一安全治理钩子。

    执行顺序：
    1. 构造 `Action(tool_name=tool.name, risk=tool.risk, always_confirm=..., resource=..., summary=...)`；
    2. 对非只读工具（`tool.risk != ToolRisk.READ`），若提供了 `guardrail` 且已启用，先做 Fail-Closed 安全审校；
       未通过直接返回 `ToolResult(success=False, output="[Blocked by Security Guardrail] ...")`；
    3. 调用 `policy.decide(action)`：
       - `ALLOW` → 返回 `None` 放行；
       - `DENY` → 返回 `ToolResult(success=False, output="[Denied by Execution Policy] ...")`；
       - `ASK` → 若无 `hitl_broker` 则安全拒绝；否则调用 `hitl_broker.request_and_wait(...)`
         （`RunMode.DEFERRED` 下 `hot_wait_timeout_sec=0.0` 立即挂起）：
         - 若批准：当 `resolution.allow_in_session` 为真且非 `always_confirm` 时记入 `policy.grant(action)`，返回 `None` 放行；
         - 若拒绝：返回 `ToolResult(success=False, output="[Rejected by User] ...")`；
         - 若挂起：`HITLSuspendedError` 直接向外抛出给上层暂停运行。
    """
    raise NotImplementedError
