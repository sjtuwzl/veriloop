"""Step 10 验收测试（由主 Agent 编写）：验证事件驱动强弱模型子 Agent 协作与 Pending 确认制长期记忆。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from veriloop.collaboration.artifacts import ArtifactStore
from veriloop.collaboration.orchestrator import (
    ReadArtifactTool,
    SpawnSubAgentTool,
    SubAgentOrchestrator,
    SubAgentStatus,
    WaitSubAgentsTool,
)
from veriloop.context.handles import HandleRegistry
from veriloop.core.types import LLMResponse, Message, ModelTier, ToolCall
from veriloop.memory.manager import (
    MemoryCategory,
    MemoryManager,
    MemoryStatus,
    SearchMemoryTool,
)
from veriloop.tools.base import ToolExecutionContext
from veriloop.tools.registry import ToolRegistry


# ---------------------------------------------------------------------------
# 1. 事件驱动多 Agent 协作 + Artifact 共享产物测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_subagent_orchestrator_concurrency_event_wakeup_and_artifacts() -> None:
    active = 0
    max_seen_active = 0
    tiers_seen: list[ModelTier] = []

    async def _runner(task_name: str, instruction: str, tier: ModelTier) -> str:
        nonlocal active, max_seen_active
        tiers_seen.append(tier)
        active += 1
        max_seen_active = max(max_seen_active, active)
        await asyncio.sleep(0.03)
        active -= 1
        return f"Full report for {task_name}: analyzed `{instruction}` with detailed numbers."

    handles = HandleRegistry(enabled=True)
    store = ArtifactStore(handle_registry=handles)
    orch = SubAgentOrchestrator(runner=_runner, artifact_store=store, max_concurrency=2)

    reg = ToolRegistry()
    reg.register(SpawnSubAgentTool(orch))
    reg.register(WaitSubAgentsTool(orch))
    reg.register(ReadArtifactTool(store))
    ctx = ToolExecutionContext()

    # 并发派发 3 个子任务（并发上限为 2）
    spawn_calls = [
        ToolCall(id=f"s{i}", name="spawn_subagent", arguments_raw=f'{{"task_name": "p{i}", "instruction": "analyze paper {i}"}}')
        for i in range(1, 4)
    ]
    spawn_res = await reg.execute_batch(spawn_calls, ctx)
    assert all(r.success for r in spawn_res)
    task_ids = [r.metadata["task_id"] for r in spawn_res]

    # 事件驱动等待全部完成（无需轮询等待整秒）
    wait_res = await reg.execute_batch(
        [ToolCall(id="w1", name="wait_subagents", arguments_raw='{"timeout_sec": 5.0}')],
        ctx,
    )
    assert wait_res[0].success is True
    assert max_seen_active <= 2
    assert tiers_seen == [ModelTier.FAST, ModelTier.FAST, ModelTier.FAST]

    tasks = [orch.get_task(tid) for tid in task_ids]
    assert all(t is not None and t.status == SubAgentStatus.COMPLETED for t in tasks)
    first_handle = tasks[0].artifact_handle
    assert first_handle is not None and first_handle.startswith("art://")

    # 通过 read_artifact 按短句柄读取子 Agent 完整产物
    art_res = await reg.execute_batch(
        [ToolCall(id="a1", name="read_artifact", arguments_raw=f'{{"handle": "{first_handle}"}}')],
        ctx,
    )
    assert art_res[0].success is True
    assert "Full report for p1" in art_res[0].output


# ---------------------------------------------------------------------------
# 2. 可控跨会话长期记忆（Pending 确认 + 拒绝抑制 + Active 召回）测试
# ---------------------------------------------------------------------------


class _DistillLLM:
    def __init__(self, payload: str) -> None:
        self._payload = payload
        self.called_tiers: list[ModelTier] = []

    async def stream_chat(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.STRONG,
        **kwargs: Any,
    ) -> LLMResponse:
        self.called_tiers.append(tier)
        return LLMResponse(content=self._payload, finish_reason="stop")


@pytest.mark.asyncio
async def test_memory_pending_confirmation_rejection_suppression_and_recall(tmp_path: Path) -> None:
    llm = _DistillLLM(
        '{"memories": ['
        '{"category": "preference", "content": "回答技术问题时优先给出数学公式与复杂度"},'
        '{"category": "interest", "content": "长期关注 LLM Agent 上下文工程"}'
        ']}'
    )
    mgr = MemoryManager(tmp_path / "mem.db", llm_client=llm)
    await mgr.init_db()

    # 1. 后台用 FAST 模型蒸馏出的候选记忆默认是 PENDING，不会污染 Prompt
    extracted = await mgr.distill_from_turn(
        user_id="u1",
        session_id="sess-1",
        query="以后讲论文都带上复杂度分析",
        answer="好的",
    )
    assert len(extracted) == 2
    assert all(m.status == MemoryStatus.PENDING for m in extracted)
    assert llm.called_tiers == [ModelTier.FAST]
    assert await mgr.format_memory_prompt("u1", "复杂度") == ""

    # 2. 用户确认第 1 条 → 进入 ACTIVE；拒绝第 2 条 → 留下抑制记录
    confirmed = await mgr.confirm(extracted[0].memory_id)
    assert confirmed.status == MemoryStatus.ACTIVE
    rejected = await mgr.reject(extracted[1].memory_id)
    assert rejected.status == MemoryStatus.REJECTED

    # 3. 再次尝试蒸馏相同内容：第 1 条已存在跳过，第 2 条被拒绝抑制跳过！
    extracted_again = await mgr.distill_from_turn(
        user_id="u1",
        session_id="sess-2",
        query="继续聊 Agent 上下文",
        answer="好的",
    )
    assert extracted_again == []

    # 4. 召回与 SearchMemoryTool 仅返回 ACTIVE 记忆，且按 user_id 隔离
    prompt = await mgr.format_memory_prompt("u1", "Transformer 注意力")
    assert "数学公式与复杂度" in prompt
    assert "上下文工程" not in prompt
    assert await mgr.format_memory_prompt("u2", "复杂度") == ""

    reg = ToolRegistry()
    reg.register(SearchMemoryTool(mgr, default_user_id="u1"))
    res = await reg.execute_batch(
        [ToolCall(id="m1", name="search_memory", arguments_raw='{"query": "复杂度"}')],
        ToolExecutionContext(extra={"user_id": "u1"}),
    )
    assert res[0].success is True and "数学公式与复杂度" in res[0].output
