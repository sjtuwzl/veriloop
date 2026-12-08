"""Step 8 验收测试（由主 Agent 编写）：验证 Adaptive Router、FastRAGRunner 与 Citation Verifier 反思闭环。"""

from __future__ import annotations

from typing import Any

import pytest

from veriloop.config.settings import Settings
from veriloop.context.handles import HandleRegistry
from veriloop.core.engine import AgentEngine
from veriloop.core.router import AdaptiveQueryRouter, FastRAGRunner, RouteMode
from veriloop.core.types import (
    AgentEvent,
    AgentState,
    AgentStep,
    EventType,
    LLMResponse,
    Message,
    ModelTier,
    Role,
    TokenUsage,
    ToolCall,
    ToolResult,
)
from veriloop.core.verifier import (
    CitationVerifier,
    extract_cited_handles,
    extract_evidence_handles,
)
from veriloop.rag.ingestion import Chunk, Document
from veriloop.rag.retriever import HybridRetriever, KnowledgeStore
from veriloop.tools.base import BaseTool, ToolExecutionContext, ToolRisk
from veriloop.tools.registry import ToolRegistry


class _StubLLM:
    def __init__(self, responses: list[LLMResponse | Exception]) -> None:
        self._responses = list(responses)
        self.called_tiers: list[ModelTier] = []
        self.calls: list[list[Message]] = []

    async def stream_chat(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.STRONG,
        on_answer: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.called_tiers.append(tier)
        self.calls.append(list(messages))
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        if item.content and on_answer:
            await on_answer(item.content)
        return item


# ---------------------------------------------------------------------------
# 1. AdaptiveQueryRouter & FastRAGRunner 测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_router_ablation_disabled_and_heuristics() -> None:
    # 消融关闭时，强制全部走 REACT_AGENT，零额外调用
    disabled_router = AdaptiveQueryRouter(llm_client=None, enabled=False)
    dec0 = await disabled_router.route("你好")
    assert dec0.mode == RouteMode.REACT_AGENT
    assert dec0.decided_by == "disabled"

    # 启用启发式护栏：寒暄走 DIRECT_CHAT，对比/SQL/脚本任务直接走 REACT_AGENT
    router = AdaptiveQueryRouter(llm_client=None, enabled=True, has_knowledge_base=True)
    dec_hi = await router.route("你好！")
    assert dec_hi.mode == RouteMode.DIRECT_CHAT
    assert dec_hi.decided_by == "heuristic"

    dec_complex = await router.route("请对比 FlashAttention-1 和 FlashAttention-2，并用 SQL 统计 bench.csv 的平均延迟")
    assert dec_complex.mode == RouteMode.REACT_AGENT
    assert dec_complex.decided_by == "heuristic"


@pytest.mark.asyncio
async def test_router_fast_llm_classification_and_safe_fallback() -> None:
    # 1. FAST 模型分类为 fast_rag 并改写查询
    llm = _StubLLM(
        [
            LLMResponse(
                content='```json\n{"route": "fast_rag", "reason": "单跳概念查询", "rewritten_query": "Scaled Dot-Product Attention 缩放因子"}\n```',
                finish_reason="stop",
            )
        ]
    )
    router = AdaptiveQueryRouter(llm_client=llm, enabled=True, has_knowledge_base=True)
    dec = await router.route("注意力缩放因子是什么？")
    assert dec.mode == RouteMode.FAST_RAG
    assert dec.rewritten_query == "Scaled Dot-Product Attention 缩放因子"
    assert llm.called_tiers == [ModelTier.FAST]

    # 2. FAST 模型故障时必须安全兜底 REACT_AGENT，不降级精度
    failing_llm = _StubLLM([RuntimeError("timeout")])
    router2 = AdaptiveQueryRouter(llm_client=failing_llm, enabled=True, has_knowledge_base=True)
    dec_fb = await router2.route("论文第 3 节的实验设置是什么？")
    assert dec_fb.mode == RouteMode.REACT_AGENT
    assert dec_fb.decided_by == "fallback"


@pytest.mark.asyncio
async def test_fast_rag_runner_executes_single_pass_with_handles() -> None:
    store = KnowledgeStore()
    doc = Document(title="Transformer")
    c0 = Chunk(
        doc_id=doc.doc_id,
        doc_title=doc.title,
        chunk_index=0,
        section_path="2.1 Attention",
        content="The dot products are scaled by 1 / sqrt(d_k) before softmax.",
    )
    store.add_document(doc, [c0])
    retriever = HybridRetriever(store, provider=None)

    handles = HandleRegistry(enabled=True)
    llm = _StubLLM(
        [
            LLMResponse(
                content="注意力分数在 softmax 前除以 sqrt(d_k) [c1]。",
                finish_reason="stop",
                usage=TokenUsage(prompt_tokens=80, completion_tokens=20, total_tokens=100),
            )
        ]
    )
    events: list[AgentEvent] = []

    async def _on_event(ev: AgentEvent) -> None:
        events.append(ev)

    runner = FastRAGRunner(llm_client=llm, retriever=retriever, handle_registry=handles, top_k=3)
    state = await runner.execute("sqrt(d_k) 缩放因子", on_event=_on_event)

    assert state.is_complete is True
    assert "sqrt(d_k)" in state.final_answer
    assert handles.resolve_id("c1") == c0.chunk_id
    assert any(e.type == EventType.ANSWER_DELTA for e in events)
    assert sum(1 for e in events if e.type == EventType.COMPLETE) == 1
    # 确认传给 LLM 的上下文里使用了短句柄 c1 而非长 UUID
    sent_prompt = "\n".join(m.content for m in llm.calls[0])
    assert "c1" in sent_prompt
    assert c0.chunk_id not in sent_prompt
    # 确认 FastRAG 将检索证据写入 AgentStep.tool_results，供引文核验与评测器识别 c1/d1
    assert state.steps[0].tool_results
    assert state.steps[0].tool_results[0].tool_name == "fast_rag_retrieve"
    assert "c1" in extract_evidence_handles(state, [])


@pytest.mark.asyncio
async def test_router_detects_cross_version_evolution_as_complex() -> None:
    router = AdaptiveQueryRouter(llm_client=None, enabled=True, has_knowledge_base=True)
    decision = await router.route("从 FlashAttention-1 到 FlashAttention-2，并行维度发生了什么变化？")
    assert decision.mode == RouteMode.REACT_AGENT


@pytest.mark.asyncio
async def test_verifier_skips_semantic_judge_on_simple_non_numeric_single_round() -> None:
    state = AgentState(
        session_id="s",
        request_id="r",
        query="什么是 PagedAttention",
        steps=[
            AgentStep(
                round_index=0,
                tool_results=[
                    ToolResult(
                        tool_call_id="1",
                        tool_name="search_knowledge",
                        success=True,
                        output="[1] chunk_id=c1 | doc_id=d1\nPagedAttention manages KV cache in non-contiguous blocks.",
                    )
                ],
            )
        ],
    )
    judge_llm = _StubLLM(
        [LLMResponse(content='{"supported": false, "feedback": "should not be called"}', finish_reason="stop")]
    )
    verifier = CitationVerifier(llm_client=judge_llm, enabled=True)
    rep = await verifier.verify("PagedAttention 使用非连续内存块管理 KV Cache [c1]。", state, [])
    assert rep.passed is True
    assert judge_llm.called_tiers == []


# ---------------------------------------------------------------------------
# 2. CitationVerifier 机械核验 + 语义裁判 + AgentEngine 反思闭环测试
# ---------------------------------------------------------------------------


def test_extract_cited_and_evidence_handles() -> None:
    assert extract_cited_handles("见 [c1]、c2 和 d1，忽略 md1 与 c10 重复 c1") == ["c1", "c2", "d1", "c10"]

    state = AgentState(
        session_id="s",
        request_id="r",
        query="q",
        steps=[
            AgentStep(
                round_index=0,
                tool_results=[
                    ToolResult(
                        tool_call_id="1",
                        tool_name="search_knowledge",
                        success=True,
                        output="[1] chunk_id=c1 | doc_id=d1\nFlashAttention tiling.",
                    )
                ],
            )
        ],
    )
    msgs = [Message(role=Role.TOOL, tool_call_id="1", name="search_knowledge", content="chunk_id=c2 art://1")]
    ev_handles = extract_evidence_handles(state, msgs)
    assert ev_handles == ["c1", "d1", "c2", "art://1"]


@pytest.mark.asyncio
async def test_verifier_catches_fabricated_and_missing_citations_without_llm() -> None:
    state = AgentState(
        session_id="s",
        request_id="r",
        query="q",
        steps=[
            AgentStep(
                round_index=0,
                tool_results=[
                    ToolResult(
                        tool_call_id="1",
                        tool_name="search_knowledge",
                        success=True,
                        output="[1] chunk_id=c1 | doc_id=d1\nFlashAttention reduces HBM IO.",
                    )
                ],
            )
        ],
    )
    msgs = [
        Message(
            role=Role.TOOL,
            tool_call_id="1",
            name="search_knowledge",
            content="[1] chunk_id=c1 | doc_id=d1\nFlashAttention reduces HBM IO.",
        )
    ]

    verifier = CitationVerifier(llm_client=None, enabled=True, require_citations_when_retrieved=True)

    # 1. 幻觉引用 c9（实际只查到 c1）→ 必须拦截
    rep_fab = await verifier.verify("根据 [c9]，它减少了显存读写。", state, msgs)
    assert rep_fab.passed is False
    assert rep_fab.fabricated_citations == ["c9"]
    assert "c9" in rep_fab.feedback

    # 2. 检索了知识库却一个引用都没写 → 触发 missing_citations
    rep_miss = await verifier.verify("它通过分块减少了显存读写。", state, msgs)
    assert rep_miss.passed is False
    assert rep_miss.missing_citations is True

    # 3. 正确引用 [c1] → 通过
    rep_ok = await verifier.verify("它通过分块减少了显存读写 [c1]。", state, msgs)
    assert rep_ok.passed is True

    # 4. 消融关闭 → 直接 skipped 通过
    disabled = CitationVerifier(llm_client=None, enabled=False)
    rep_skip = await disabled.verify("胡乱引用 [c99]。", state, msgs)
    assert rep_skip.passed is True and rep_skip.skipped is True


@pytest.mark.asyncio
async def test_verifier_semantic_judge_and_engine_reflection_loop() -> None:
    """端到端测试：AgentEngine 挂载 CitationVerifier 后，初版答案有幻觉被拦截 → 自动反思修正 1 次通过。"""
    from pydantic import BaseModel

    class _DummyArgs(BaseModel):
        query: str

    class _DummySearchTool(BaseTool):
        name = "search_knowledge"
        description = "dummy search"
        args_schema = _DummyArgs
        can_run_concurrently = True
        risk = ToolRisk.READ

        async def execute(self, args: BaseModel, ctx: ToolExecutionContext) -> str:
            return "[1] chunk_id=c1 | doc_id=d1\nFlashAttention-2 achieves 2x speedup over FlashAttention-1."

    reg = ToolRegistry()
    reg.register(_DummySearchTool())

    # 主引擎脚本：Round 0 检索 → Round 1 写出夸大倍数(10x)的初版 → Verifier 拦截 → Round 1 返工输出正确 2x
    main_llm = _StubLLM(
        [
            LLMResponse(
                tool_calls=[ToolCall(id="t1", name="search_knowledge", arguments_raw='{"query":"speedup"}')],
                finish_reason="tool_calls",
            ),
            LLMResponse(content="FlashAttention-2 实现了 10x 加速 [c1]。", finish_reason="stop"),
            LLMResponse(content="FlashAttention-2 相比第一代实现了约 2x 加速 [c1]。", finish_reason="stop"),
        ]
    )

    # 轻量裁判脚本：第 1 次判定 unsupported（10x 与原文 2x 冲突）
    judge_llm = _StubLLM(
        [
            LLMResponse(
                content='{"supported": false, "unsupported_claims": ["原文为 2x 加速，而非 10x"], "feedback": "请将 10x 修正为原文证据中的 2x。"}',
                finish_reason="stop",
            )
        ]
    )

    verifier = CitationVerifier(llm_client=judge_llm, enabled=True)
    events: list[AgentEvent] = []

    async def _on_event(ev: AgentEvent) -> None:
        events.append(ev)

    engine = AgentEngine(
        settings=Settings(VERILOOP_MAX_ITERATIONS=5),
        llm_client=main_llm,  # type: ignore[arg-type]
        tool_registry=reg,
        verifier=verifier.as_engine_hook(),
    )
    state = await engine.execute("FlashAttention-2 加速了多少？", on_event=_on_event)

    assert state.is_complete is True
    assert "2x" in state.final_answer
    assert judge_llm.called_tiers == [ModelTier.FAST]
    verify_events = [e for e in events if e.type == EventType.VERIFY_RESULT]
    assert len(verify_events) == 1
    assert verify_events[0].data["passed"] is False
