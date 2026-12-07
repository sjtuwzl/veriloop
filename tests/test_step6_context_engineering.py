"""Step 6 验收测试（由主 Agent 编写）：验证自校准 Token 估算、安全断点压缩与历史脱敏加载。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from veriloop.context.compactor import (
    ContextCompactor,
    extract_tracked_refs,
    find_safe_cut_index,
)
from veriloop.context.history import (
    expand_turn_to_messages,
    load_agent_history,
    redact_tool_output_for_history,
)
from veriloop.context.token_estimator import (
    CalibratedTokenEstimator,
    estimate_raw_text_tokens,
)
from veriloop.core.types import (
    AgentState,
    AgentStep,
    LLMResponse,
    Message,
    ModelTier,
    Role,
    TokenUsage,
    ToolCall,
    ToolResult,
)
from veriloop.storage.db import SQLiteStorage


# ---------------------------------------------------------------------------
# 1. CalibratedTokenEstimator 测试
# ---------------------------------------------------------------------------


def test_token_estimator_baseline_calibration_and_authoritative_usage() -> None:
    est = CalibratedTokenEstimator(scale=1.0)

    # 1. 中英混合基线估算
    zh_tokens = estimate_raw_text_tokens("深度学习注意力机制")
    assert zh_tokens >= 8  # 中文约 1 token/字

    # 2. 校准系数钳制在 [0.5, 1.5]
    assert est.set_scale(0.1) == 0.5
    assert est.set_scale(2.5) == 1.5
    assert est.set_scale(1.0) == 1.0

    # 3. 模拟 Qwen/DeepSeek 中文实际消耗约 0.65x 的真实增量样本（>= 256 raw tokens）
    sample_msg = Message(role=Role.USER, content="这是一段用于校准中文分词比例的较长技术文档测试内容。" * 20)
    raw_len = estimate_raw_text_tokens(sample_msg.content)
    assert raw_len >= 256

    simulated_curr_prompt = 1000 + 3 + int(raw_len * 0.65)
    new_scale = est.calibrate_from_delta(
        prev_prompt_tokens=1000,
        curr_prompt_tokens=simulated_curr_prompt,
        added_messages=[sample_msg],
    )
    assert new_scale is not None
    assert 0.60 <= new_scale <= 0.70

    # 4. 样本不足 256 或离群比例 (>3.0) 应被忽略返回 None
    tiny_msg = Message(role=Role.USER, content="太短")
    assert (
        est.calibrate_from_delta(
            prev_prompt_tokens=1000,
            curr_prompt_tokens=1010,
            added_messages=[tiny_msg],
        )
        is None
    )
    assert (
        est.calibrate_from_delta(
            prev_prompt_tokens=1000,
            curr_prompt_tokens=1000 + raw_len * 5,
            added_messages=[sample_msg],
        )
        is None
    )

    # 5. 权威 Usage 优先基线
    msgs = [
        Message(role=Role.SYSTEM, content="sys"),
        Message(role=Role.USER, content="q1"),
        Message(role=Role.ASSISTANT, content="a1"),
        Message(role=Role.USER, content="新增追问"),
    ]
    base_usage = TokenUsage(prompt_tokens=400, completion_tokens=100, total_tokens=500)
    est_total = est.estimate_current_tokens(msgs, last_usage=base_usage, last_sent_msg_count=3)
    assert est_total == 500 + est.estimate_message(msgs[3])


# ---------------------------------------------------------------------------
# 2. ContextCompactor 测试（安全切点、路径/句柄保底、Checkpoint 落库、降级归档）
# ---------------------------------------------------------------------------


def test_find_safe_cut_index_never_splits_tool_call_pair() -> None:
    est = CalibratedTokenEstimator()
    msgs = [
        Message(role=Role.SYSTEM, content="system prompt"),
        Message(role=Role.USER, content="old turn " * 40, turn_id="t1"),
        Message(role=Role.ASSISTANT, content="old reply " * 40, turn_id="t1"),
        Message(
            role=Role.ASSISTANT,
            content="",
            tool_calls=[ToolCall(id="tc1", name="search_knowledge", arguments_raw='{"query":"x"}')],
            turn_id="t2",
        ),
        Message(role=Role.TOOL, tool_call_id="tc1", name="search_knowledge", content="tool result " * 30, turn_id="t2"),
        Message(role=Role.ASSISTANT, content="final t2", turn_id="t2"),
    ]
    # 设置较小的 keep_recent_tokens，使得候选切点大概率落在 TOOL 消息上
    cut_idx = find_safe_cut_index(msgs, est, keep_recent_tokens=40)
    assert cut_idx >= 1
    # 切点后的第一条消息绝对不能是孤儿 TOOL
    if cut_idx < len(msgs):
        assert msgs[cut_idx].role != Role.TOOL


def test_extract_tracked_refs_captures_paths_and_handles() -> None:
    msgs = [
        Message(role=Role.TOOL, content="Saved output to /workspace/output/report.md and analyzed paper.py"),
        Message(role=Role.ASSISTANT, content="Referenced c1, d2 and art://3 in summary."),
    ]
    refs = extract_tracked_refs(msgs)
    assert "/workspace/output/report.md" in refs
    assert "c1" in refs
    assert "d2" in refs
    assert "art://3" in refs


class _FastSummaryLLM:
    def __init__(self, summary: str | None = None, fail: bool = False) -> None:
        self._summary = summary or "核心结论：已对比 Transformer 与 FlashAttention。"
        self._fail = fail
        self.called_tiers: list[ModelTier] = []

    async def stream_chat(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.STRONG,
        **kwargs: Any,
    ) -> LLMResponse:
        self.called_tiers.append(tier)
        if self._fail:
            raise RuntimeError("summary service unavailable")
        return LLMResponse(content=self._summary, finish_reason="stop")


@pytest.mark.asyncio
async def test_compactor_fast_model_summary_and_checkpoint_persistence(tmp_path: Path) -> None:
    db = SQLiteStorage(tmp_path / "compact.db")
    await db.init_db()

    # 先落库第 1 轮，以便验证 Checkpoint 回写
    s1 = AgentState(
        session_id="sess-c",
        request_id="req-1",
        query="请分析 FlashAttention 原理",
        is_complete=True,
        final_answer="通过 tiling 降低 HBM 访问。",
    )
    t1_id = await db.save_turn(s1)

    est = CalibratedTokenEstimator()
    llm = _FastSummaryLLM()
    compactor = ContextCompactor(
        llm_client=llm,
        estimator=est,
        max_context_tokens=500,
        keep_recent_tokens=80,
        reserve_tokens=150,
        enabled=True,
    )

    msgs = [
        Message(role=Role.SYSTEM, content="system"),
        Message(role=Role.USER, content=("请分析 FlashAttention 原理，参考 d1 和 /workspace/fa.md。" * 15), turn_id=t1_id),
        Message(role=Role.ASSISTANT, content=("详细分析内容包含 c1 结论与实验数据。" * 15), turn_id=t1_id),
        Message(role=Role.USER, content="下一轮追问：FlashAttention-2 做了什么改动？", turn_id="t2"),
    ]

    assert compactor.should_compact(msgs) is True
    res = await compactor.compact(msgs, storage=db)

    assert res.compacted is True
    assert res.degraded is False
    assert res.after_tokens < res.before_tokens
    assert llm.called_tiers == [ModelTier.FAST]  # 必须路由给弱模型降本
    assert res.checkpoint_turn_id == t1_id
    assert "d1" in res.summary_text and "/workspace/fa.md" in res.summary_text

    # 验证 Checkpoint 已持久化进 SQLite
    cp = await db.get_latest_checkpoint("sess-c")
    assert cp is not None
    assert cp[0] == t1_id
    assert cp[2] is False


@pytest.mark.asyncio
async def test_compactor_degraded_fallback_when_llm_fails() -> None:
    est = CalibratedTokenEstimator()
    compactor = ContextCompactor(
        llm_client=_FastSummaryLLM(fail=True),
        estimator=est,
        max_context_tokens=400,
        keep_recent_tokens=50,
        reserve_tokens=100,
        enabled=True,
    )
    msgs = [
        Message(role=Role.SYSTEM, content="sys"),
        Message(role=Role.USER, content="历史长文本 " * 120, turn_id="t1"),
        Message(role=Role.ASSISTANT, content="历史长回复 " * 120, turn_id="t1"),
        Message(role=Role.USER, content="当前新问题"),
    ]
    res = await compactor.compact(msgs)
    assert res.compacted is True
    assert res.degraded is True
    assert res.after_tokens < res.before_tokens


# ---------------------------------------------------------------------------
# 3. History Loader 与检索大载荷脱敏测试
# ---------------------------------------------------------------------------


def test_redact_tool_output_for_history_ablation_toggle() -> None:
    big_chunk = "A" * 2000
    redacted = redact_tool_output_for_history("search_knowledge", big_chunk, enabled=True)
    assert len(redacted) < 200
    assert "omitted" in redacted.lower()

    # 消融关闭时原样保留
    assert redact_tool_output_for_history("search_knowledge", big_chunk, enabled=False) == big_chunk
    # 非检索工具（如 calculator）不脱敏
    assert redact_tool_output_for_history("calculator", "1+1=2", enabled=True) == "1+1=2"


@pytest.mark.asyncio
async def test_load_agent_history_uses_checkpoint_redaction_and_token_scale(tmp_path: Path) -> None:
    db = SQLiteStorage(tmp_path / "hist.db")
    await db.init_db()

    # 写入 3 轮对话，其中第 1 轮带长检索结果，第 2 轮写入 Checkpoint
    s1 = AgentState(
        session_id="sess-h",
        request_id="r1",
        query="第一轮问题",
        is_complete=True,
        final_answer="第一轮答案",
        steps=[
            AgentStep(
                round_index=0,
                tool_calls=[ToolCall(id="tc1", name="search_knowledge", arguments_raw='{"query":"a"}')],
                tool_results=[
                    ToolResult(tool_call_id="tc1", tool_name="search_knowledge", success=True, output="X" * 3000)
                ],
            )
        ],
    )
    t1 = await db.save_turn(s1, context_token_scale=0.66)

    s2 = AgentState(
        session_id="sess-h",
        request_id="r2",
        query="第二轮问题",
        is_complete=True,
        final_answer="第二轮答案",
    )
    t2 = await db.save_turn(s2, context_token_scale=0.70)
    await db.update_turn_checkpoint(t2, "前两轮已压缩摘要")

    s3 = AgentState(
        session_id="sess-h",
        request_id="r3",
        query="第三轮问题",
        is_complete=True,
        final_answer="第三轮答案",
        steps=[
            AgentStep(
                round_index=0,
                tool_calls=[ToolCall(id="tc3", name="read_document", arguments_raw='{"target_id":"d1"}')],
                tool_results=[
                    ToolResult(tool_call_id="tc3", tool_name="read_document", success=True, output="Y" * 2500)
                ],
            )
        ],
    )
    t3 = await db.save_turn(s3)

    # 验证单轮展开与脱敏
    turns = await db.get_session_turns("sess-h")
    expanded_t1 = expand_turn_to_messages(turns[0], redact_retrieval=True)
    tool_msg_t1 = next(m for m in expanded_t1 if m.role == Role.TOOL)
    assert len(tool_msg_t1.content) < 200
    assert all(m.turn_id == t1 for m in expanded_t1)

    # 加载会话历史：应从 t2 Checkpoint 起步，跳过 t1/t2 原文，仅重放 t3 并应用 0.70 scale
    est = CalibratedTokenEstimator(scale=1.0)
    history, loaded_scale = await load_agent_history(
        db,
        "sess-h",
        estimator=est,
        token_budget=10_000,
        redact_retrieval=True,
    )

    assert loaded_scale == pytest.approx(0.70)
    assert est.scale == pytest.approx(0.70)
    assert "前两轮已压缩摘要" in history[0].content
    # 不应再出现已被 Checkpoint 覆盖的第一轮原文
    assert not any("第一轮问题" in m.content for m in history)
    # 应包含第三轮问题，且其 read_document 大载荷已脱敏
    assert any("第三轮问题" in m.content for m in history)
    t3_tool = next(m for m in history if m.role == Role.TOOL)
    assert len(t3_tool.content) < 200
    assert t3_tool.turn_id == t3
