"""Stage 1 离线单元测试：不消耗真实 API 额度，验证核心引擎与工具管线的全部边界条件。"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from pydantic import BaseModel

from veriloop.config.settings import Settings
from veriloop.core.engine import AgentEngine, sanitize_messages
from veriloop.core.llm import ThinkTagSplitter
from veriloop.core.types import (
    AgentEvent,
    EventType,
    LLMResponse,
    Message,
    ModelTier,
    Role,
    TokenUsage,
    ToolCall,
)
from veriloop.tools.base import BaseTool, ToolExecutionContext, ToolRisk
from veriloop.tools.registry import (
    ToolRegistrationError,
    ToolRegistry,
    repair_json_str,
    truncate_output,
)


# ---------------------------------------------------------------------------
# 1. ThinkTagSplitter / JSON 修复 / 70-30 截断测试
# ---------------------------------------------------------------------------


def test_think_tag_splitter_across_chunk_boundaries() -> None:
    splitter = ThinkTagSplitter()
    chunks = ["前缀<thi", "nk>思考1", "思考2</thi", "nk>正文A<th", "ing"]
    thoughts, answers = [], []
    for c in chunks:
        t, a = splitter.feed(c)
        thoughts.append(t)
        answers.append(a)
    t_tail, a_tail = splitter.flush()
    thoughts.append(t_tail)
    answers.append(a_tail)

    assert "".join(thoughts) == "思考1思考2"
    assert "".join(answers) == "前缀正文A<thing"


def test_repair_json_str_common_llm_mistakes() -> None:
    # Markdown 围栏 + 尾逗号
    raw1 = '```json\n{"query": "ReAct", "limit": 5,}\n```'
    assert repair_json_str(raw1) == '{"query": "ReAct", "limit": 5}'

    # 输出截断导致缺少闭合括号和引号
    raw2 = '{"items": ["a", "b'
    repaired2 = repair_json_str(raw2)
    assert repaired2 == '{"items": ["a", "b"]}'


def test_truncate_output_head70_tail30() -> None:
    text = "H" * 100 + "M" * 100 + "T" * 100
    out, truncated = truncate_output(text, max_chars=100)
    assert truncated is True
    assert out.startswith("H" * 70)
    assert out.endswith("T" * 30)
    assert "omitted 200 chars" in out


# ---------------------------------------------------------------------------
# 2. ToolRegistry：防劫持、并发+屏障调度、参数纠偏自愈
# ---------------------------------------------------------------------------


class _EchoArgs(BaseModel):
    items: list[str]
    delay_ms: int = 0


class _TimelineTool(BaseTool):
    def __init__(
        self,
        name: str,
        *,
        concurrent: bool,
        timeline: list[str],
        risk: ToolRisk = ToolRisk.READ,
    ) -> None:
        self.name = name
        self.description = f"test tool {name}"
        self.args_schema = _EchoArgs
        self.can_run_concurrently = concurrent
        self.risk = risk
        self._timeline = timeline

    async def execute(self, args: BaseModel, ctx: ToolExecutionContext) -> str:
        assert isinstance(args, _EchoArgs)
        self._timeline.append(f"start:{self.name}")
        if args.delay_ms > 0:
            await asyncio.sleep(args.delay_ms / 1000.0)
        self._timeline.append(f"end:{self.name}")
        return f"{self.name}:{','.join(args.items)}"


def test_registry_first_wins_and_sorted_export() -> None:
    reg = ToolRegistry()
    tl: list[str] = []
    reg.register(_TimelineTool("z_tool", concurrent=True, timeline=tl))
    reg.register(_TimelineTool("a_tool", concurrent=True, timeline=tl))

    # 字典序导出（确保 Prompt Cache 前缀稳定）
    names = [d["function"]["name"] for d in reg.get_openai_tools()]
    assert names == ["a_tool", "z_tool"]

    # First-Wins 拒绝同名覆盖
    with pytest.raises(ToolRegistrationError):
        reg.register(_TimelineTool("a_tool", concurrent=False, timeline=tl))


@pytest.mark.asyncio
async def test_registry_read_parallel_write_barrier_and_coercion() -> None:
    timeline: list[str] = []
    reg = ToolRegistry()
    reg.register(_TimelineTool("read_slow", concurrent=True, timeline=timeline))
    reg.register(_TimelineTool("read_fast", concurrent=True, timeline=timeline))
    reg.register(_TimelineTool("write_barrier", concurrent=False, timeline=timeline, risk=ToolRisk.WRITE))

    calls = [
        # 故意把 list 二次序列化为 JSON 字符串，验证自动纠偏
        ToolCall(id="c1", name="read_slow", arguments_raw='{"items": "[\\"x\\"]", "delay_ms": 60}'),
        ToolCall(id="c2", name="read_fast", arguments_raw='{"items": ["y"], "delay_ms": 5}'),
        ToolCall(id="c3", name="write_barrier", arguments_raw='{"items": ["w"], "delay_ms": 5}'),
    ]

    results = await reg.execute_batch(calls, ToolExecutionContext())

    # 1. 结果严格按原始调用顺序返回
    assert [r.tool_call_id for r in results] == ["c1", "c2", "c3"]
    assert all(r.success for r in results)
    assert results[0].output == "read_slow:x"

    # 2. 验证并发 + 屏障时序：read_fast 在 read_slow 结束前就已完成，而 write_barrier 必在两者之后启动
    assert timeline.index("start:read_fast") < timeline.index("end:read_slow")
    assert timeline.index("end:read_slow") < timeline.index("start:write_barrier")
    assert timeline.index("end:read_fast") < timeline.index("start:write_barrier")


@pytest.mark.asyncio
async def test_registry_bad_json_returns_self_heal_result() -> None:
    reg = ToolRegistry()
    reg.register(_TimelineTool("read_a", concurrent=True, timeline=[]))

    results = await reg.execute_batch(
        [ToolCall(id="c1", name="read_a", arguments_raw="not-json-at-all")],
        ToolExecutionContext(),
    )
    assert len(results) == 1
    assert results[0].success is False
    assert "try a different approach" in results[0].output


# ---------------------------------------------------------------------------
# 3. AgentEngine：ReAct 闭环、空回复 Nudge、中途 Steer、失败抢救降级
# ---------------------------------------------------------------------------


class _ScriptedLLM:
    """按脚本顺序吐出 LLMResponse（或抛异常）的假客户端，用于确定性测试 Engine 状态机。"""

    def __init__(self, script: list[LLMResponse | Exception]) -> None:
        self._script = list(script)
        self.calls: list[dict[str, Any]] = []

    async def stream_chat(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.STRONG,
        tools: list[dict[str, Any]] | None = None,
        on_thought: Any = None,
        on_answer: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.calls.append({"messages": list(messages), "tools": tools, "tier": tier})
        item = self._script.pop(0)
        if isinstance(item, Exception):
            raise item
        if item.reasoning_content and on_thought:
            await on_thought(item.reasoning_content)
        if item.content and on_answer:
            await on_answer(item.content)
        return item


@pytest.mark.asyncio
async def test_engine_react_nudge_and_steer() -> None:
    reg = ToolRegistry()
    reg.register(_TimelineTool("read_doc", concurrent=True, timeline=[]))

    steer_q: asyncio.Queue[str] = asyncio.Queue()

    llm = _ScriptedLLM(
        [
            # 第 1 次：空回复 → 触发 Nudge 重试（不消耗主轮次）
            LLMResponse(content="", finish_reason="stop", usage=TokenUsage(total_tokens=10)),
            # 第 2 次：调用工具
            LLMResponse(
                reasoning_content="需要查文档",
                tool_calls=[ToolCall(id="t1", name="read_doc", arguments_raw='{"items": ["p1"]}')],
                finish_reason="tool_calls",
                usage=TokenUsage(total_tokens=20),
            ),
            # 第 3 次：准备自然停止，但此时 steer_q 会被注入新要求 → 继续跑
            LLMResponse(content="初版答案", finish_reason="stop", usage=TokenUsage(total_tokens=15)),
            # 第 4 次：吸收 steer 后的最终答案
            LLMResponse(content="结合补充后的最终答案", finish_reason="stop", usage=TokenUsage(total_tokens=25)),
        ]
    )

    events: list[AgentEvent] = []
    steered = False

    async def _on_event(ev: AgentEvent) -> None:
        nonlocal steered
        events.append(ev)
        # 在模型即将生成“初版答案”时模拟用户中途 Steer 追加要求，触发收尾拦截并续跑一轮
        if ev.type == EventType.ANSWER_DELTA and not steered:
            steered = True
            await steer_q.put("请额外补充英文结论")

    engine = AgentEngine(
        settings=Settings(VERILOOP_MAX_ITERATIONS=5),
        llm_client=llm,  # type: ignore[arg-type]
        tool_registry=reg,
    )
    state = await engine.execute("测试问题", on_event=_on_event, steer_queue=steer_q)

    assert state.is_complete is True
    assert state.final_answer == "结合补充后的最终答案"
    assert state.total_usage.total_tokens == 70
    # 保证恰好发射一次 COMPLETE 事件
    assert sum(1 for e in events if e.type == EventType.COMPLETE) == 1
    # 验证最后一次 LLM 调用确实看到了用户的中途补充要求
    last_msgs = llm.calls[-1]["messages"]
    assert any("请额外补充英文结论" in m.content for m in last_msgs)


@pytest.mark.asyncio
async def test_engine_graceful_salvage_on_llm_error_after_tool() -> None:
    reg = ToolRegistry()
    reg.register(_TimelineTool("read_doc", concurrent=True, timeline=[]))

    llm = _ScriptedLLM(
        [
            # Round 0：成功拿到工具结果
            LLMResponse(
                tool_calls=[ToolCall(id="t1", name="read_doc", arguments_raw='{"items": ["fact"]}')],
                finish_reason="tool_calls",
            ),
            # Round 1：Think 阶段抛出不可恢复错误 → 触发无工具抢救合成
            RuntimeError("upstream 503"),
            # Finalize 合成调用（tools 必须为 None）
            LLMResponse(content="基于已有工具结果的抢救回答", finish_reason="stop"),
        ]
    )

    engine = AgentEngine(
        settings=Settings(VERILOOP_MAX_ITERATIONS=5),
        llm_client=llm,  # type: ignore[arg-type]
        tool_registry=reg,
    )
    state = await engine.execute("测试降级")

    assert state.is_complete is True
    assert state.final_answer == "基于已有工具结果的抢救回答"
    assert llm.calls[-1]["tools"] is None


def test_sanitize_messages_removes_orphan_tool_and_merges_users() -> None:
    msgs = [
        Message(role=Role.SYSTEM, content="sys"),
        Message(role=Role.TOOL, tool_call_id="orphan", name="x", content="bad"),
        Message(role=Role.USER, content="q1"),
        Message(role=Role.USER, content="q2"),
    ]
    cleaned = sanitize_messages(msgs)
    assert len(cleaned) == 2
    assert cleaned[1].role == Role.USER
    assert "q1" in cleaned[1].content and "q2" in cleaned[1].content
