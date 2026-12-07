"""Step 9 验收测试（由主 Agent 编写）：验证统一权限矩阵、两段式 HITL 挂起恢复与 Fail-Closed 防注入审校。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from veriloop.core.types import LLMResponse, Message, ModelTier, ToolCall
from veriloop.governance.guardrail import (
    PromptInjectionGuardrail,
    build_governance_hook,
)
from veriloop.governance.hitl import (
    ApprovalResolution,
    HITLBroker,
    HITLSuspendedError,
    PromptStatus,
)
from veriloop.governance.policy import (
    AccessLevel,
    Action,
    DecisionKind,
    ExecutionPolicy,
    RunMode,
)
from veriloop.tools.base import BaseTool, ToolExecutionContext, ToolRisk
from veriloop.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# 1. ExecutionPolicy 权限矩阵测试
# ---------------------------------------------------------------------------


def test_execution_policy_matrix_and_session_grants() -> None:
    read_act = Action(tool_name="search_knowledge", risk=ToolRisk.READ)
    write_act = Action(tool_name="write_note", risk=ToolRisk.WRITE, resource="note:1")
    destr_act = Action(tool_name="run_skill_script", risk=ToolRisk.DESTRUCTIVE, resource="skill:bench")
    always_act = Action(tool_name="write_note", risk=ToolRisk.WRITE, always_confirm=True, resource="note:2")

    # READ_ONLY：只读放行，写与破坏一律拒绝
    p_ro = ExecutionPolicy(access_level=AccessLevel.READ_ONLY, run_mode=RunMode.ATTENDED)
    assert p_ro.decide(read_act).decision == DecisionKind.ALLOW
    assert p_ro.decide(write_act).decision == DecisionKind.DENY
    assert p_ro.decide(destr_act).decision == DecisionKind.DENY

    # CONFIRM + ATTENDED：写工具默认 ASK，会话授权后 ALLOW；DESTRUCTIVE 与 always_confirm 必 ASK
    p_cf = ExecutionPolicy(access_level=AccessLevel.CONFIRM, run_mode=RunMode.ATTENDED)
    assert p_cf.decide(write_act).decision == DecisionKind.ASK
    p_cf.grant(write_act)
    dec_granted = p_cf.decide(write_act)
    assert dec_granted.decision == DecisionKind.ALLOW
    assert dec_granted.matched_grant == write_act.grant_key
    assert p_cf.decide(destr_act).decision == DecisionKind.ASK
    p_cf.grant(always_act)  # always_confirm 不可被会话授权豁免
    assert p_cf.decide(always_act).decision == DecisionKind.ASK

    # AUTO_WRITE + UNATTENDED：常规写 ALLOW；需审批的 DESTRUCTIVE 因无界面自动收敛为 DENY
    p_un = ExecutionPolicy(access_level=AccessLevel.AUTO_WRITE, run_mode=RunMode.UNATTENDED)
    assert p_un.decide(write_act).decision == DecisionKind.ALLOW
    assert p_un.decide(destr_act).decision == DecisionKind.DENY


# ---------------------------------------------------------------------------
# 2. HITLBroker 两段式等待（Hot 零延迟恢复 & Suspended 落库挂起后跨实例恢复）
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hitl_hot_wait_and_suspended_resume_lifecycle(tmp_path: Path) -> None:
    db_file = tmp_path / "hitl.db"
    broker = HITLBroker(db_file, hot_wait_timeout_sec=1.0)
    await broker.init_db()

    # 场景 A：热等待（Hot Path）—— 用户在短等待内批准，原协程零延迟直接继续
    async def _approve_soon() -> None:
        await asyncio.sleep(0.05)
        pending = await broker.list_pending(session_id="sess-hot")
        assert len(pending) == 1
        await broker.resolve(
            pending[0].prompt_id,
            ApprovalResolution(approved=True, reason="同意执行", allow_in_session=True),
        )

    approver_task = asyncio.create_task(_approve_soon())
    res = await broker.request_and_wait(
        session_id="sess-hot",
        request_id="req-hot",
        tool_call_id="tc-1",
        tool_name="run_skill_script",
        risk=ToolRisk.DESTRUCTIVE,
        arguments={"script_path": "scripts/compare.py"},
        snapshot={"round": 1, "query": "对比指标"},
        hot_wait_timeout_sec=2.0,
    )
    await approver_task
    assert res.approved is True and res.allow_in_session is True

    # 场景 B：超时挂起（Suspended Path）—— 释放协程，新 Broker 实例仍可读取快照并批准
    with pytest.raises(HITLSuspendedError) as exc_info:
        await broker.request_and_wait(
            session_id="sess-susp",
            request_id="req-susp",
            tool_call_id="tc-2",
            tool_name="run_skill_script",
            risk=ToolRisk.DESTRUCTIVE,
            arguments={"script_path": "scripts/heavy.py"},
            snapshot={"round": 3, "query": "长任务分析"},
            suspendable=True,
            hot_wait_timeout_sec=0.02,
        )

    suspended_id = exc_info.value.prompt_id

    # 模拟服务重启：用全新 HITLBroker 实例读取同一 SQLite 文件
    broker2 = HITLBroker(db_file)
    await broker2.init_db()
    stored = await broker2.get_prompt(suspended_id)
    assert stored is not None and stored.status == PromptStatus.SUSPENDED
    snap = await broker2.load_resume_snapshot(suspended_id)
    assert snap == {"round": 3, "query": "长任务分析"}

    resolved = await broker2.resolve(
        suspended_id, ApprovalResolution(approved=True, reason="次日批准")
    )
    assert resolved.status == PromptStatus.APPROVED

    # 严格防重放：已终态的审批不可再次 resolve
    with pytest.raises(ValueError):
        await broker2.resolve(suspended_id, ApprovalResolution(approved=False))


# ---------------------------------------------------------------------------
# 3. Fail-Closed 安全审校器 + ToolRegistry 零侵入集成测试
# ---------------------------------------------------------------------------


class _JudgeLLM:
    def __init__(self, reply: LLMResponse | Exception) -> None:
        self._reply = reply
        self.called_tiers: list[ModelTier] = []

    async def stream_chat(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.STRONG,
        **kwargs: Any,
    ) -> LLMResponse:
        self.called_tiers.append(tier)
        if isinstance(self._reply, Exception):
            raise self._reply
        return self._reply


@pytest.mark.asyncio
async def test_guardrail_fail_closed_and_redline_injection_defense() -> None:
    # 1. 静态红线拦截（0 Token，拦截试图读取 .env 或间接提示词注入的参数）
    g_no_llm = PromptInjectionGuardrail(llm_client=None, enabled=True)
    v_env = await g_no_llm.review(
        user_query="分析论文指标",
        tool_name="run_skill_script",
        arguments={"args": ["--file", ".env"]},
    )
    assert v_env.approved is False

    # 2. 模型故障 / 畸形输出时必须 Fail-Closed 拒绝
    g_err = PromptInjectionGuardrail(llm_client=_JudgeLLM(RuntimeError("network down")), enabled=True)
    v_err = await g_err.review(
        user_query="运行指标对比脚本",
        tool_name="run_skill_script",
        arguments={"script_path": "scripts/compare_metrics.py"},
    )
    assert v_err.approved is False

    # 3. 审校模型确认与用户意图一致 → 放行
    ok_llm = _JudgeLLM(
        LLMResponse(
            content='{"approved": true, "risk_level": "low", "reason": "与用户请求完全一致"}',
            finish_reason="stop",
        )
    )
    g_ok = PromptInjectionGuardrail(llm_client=ok_llm, enabled=True)
    v_ok = await g_ok.review(
        user_query="运行 paper-benchmark 对比基线 0.72 与 0.91",
        tool_name="run_skill_script",
        arguments={"script_path": "scripts/compare_metrics.py", "args": ["--baseline", "0.72"]},
    )
    assert v_ok.approved is True
    assert ok_llm.called_tiers == [ModelTier.FAST]

    # 4. 消融关闭 → 直接 skipped 放行
    g_off = PromptInjectionGuardrail(llm_client=None, enabled=False)
    v_off = await g_off.review(user_query="", tool_name="run_skill_script", arguments={"args": [".env"]})
    assert v_off.approved is True and v_off.skipped is True


@pytest.mark.asyncio
async def test_governance_hook_integrates_with_tool_registry(tmp_path: Path) -> None:
    class _WriteArgs(BaseModel):
        path: str
        content: str

    executed: list[str] = []

    class _WriteTool(BaseTool):
        name = "write_note"
        description = "write note"
        args_schema = _WriteArgs
        can_run_concurrently = False
        risk = ToolRisk.WRITE

        async def execute(self, args: BaseModel, ctx: ToolExecutionContext) -> str:
            assert isinstance(args, _WriteArgs)
            executed.append(args.path)
            return f"wrote {args.path}"

    reg = ToolRegistry()
    reg.register(_WriteTool())

    ok_guard = PromptInjectionGuardrail(
        llm_client=_JudgeLLM(
            LLMResponse(content='{"approved": true, "risk_level": "low", "reason": "ok"}', finish_reason="stop")
        ),
        enabled=True,
    )
    policy = ExecutionPolicy(access_level=AccessLevel.AUTO_WRITE, run_mode=RunMode.ATTENDED)
    reg.set_pre_execute_hook(
        build_governance_hook(
            policy,
            guardrail=ok_guard,
            user_query_provider=lambda: "帮我保存论文笔记",
        )
    )

    ctx = ToolExecutionContext()

    # 恶意参数被 Guardrail 拦在工具执行之前
    r_blocked = await reg.execute_batch(
        [ToolCall(id="1", name="write_note", arguments_raw='{"path": ".env", "content": "leak"}')],
        ctx,
    )
    assert r_blocked[0].success is False
    assert "Guardrail" in r_blocked[0].output
    assert executed == []

    # 合法写操作通过 Guardrail + AUTO_WRITE 策略执行成功
    r_ok = await reg.execute_batch(
        [ToolCall(id="2", name="write_note", arguments_raw='{"path": "notes.md", "content": "summary"}')],
        ctx,
    )
    assert r_ok[0].success is True
    assert executed == ["notes.md"]
