"""自适应复杂度路由（AdaptiveQueryRouter）与单轮极速 RAG 执行器（FastRAGRunner）。

针对 WeKnora 短板的差异化升级：
- WeKnora 需要用户手动切换 `quick-answer` 与 `smart-reasoning`，且缺乏自动复杂度判别。
- 本模块采用「零延迟启发式护栏 + FAST 轻量模型分类」双层路由：
  1. `DIRECT_CHAT`：寒暄/闲聊/通用概念，无需检索，低延迟直出；
  2. `FAST_RAG`：单跳事实查询，走单次检索 + 单次生成（避免多轮 ReAct 延迟与 Token 翻倍）；
  3. `REACT_AGENT`：多跳推理、跨文档对比、DuckDB 数据分析或技能脚本执行，交由 AgentEngine 处理。
- 支持消融开关 `enabled`（`VERILOOP_ENABLE_ADAPTIVE_ROUTER=false` 时全部强制进 `REACT_AGENT`），
  方便在 Stage 4 量化对比延迟与成本收益。
"""

from __future__ import annotations

import json
import re
import uuid
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel

from veriloop.context.handles import HandleRegistry
from veriloop.core.types import (
    AgentEvent,
    AgentState,
    AgentStep,
    EventType,
    Message,
    ModelTier,
    Role,
    ToolResult,
)
from veriloop.governance.guardrail import sanitize_retrieved_text
from veriloop.rag.retriever import HybridRetriever
from veriloop.tools.registry import repair_json_str

EventCallback = Callable[[AgentEvent], Awaitable[None]]


class RouteMode(StrEnum):
    """查询执行路径枚举。"""

    DIRECT_CHAT = "direct_chat"
    FAST_RAG = "fast_rag"
    REACT_AGENT = "react_agent"


class RouteDecision(BaseModel):
    """单次路由判别的结构化结果。"""

    mode: RouteMode
    reason: str = ""
    rewritten_query: str = ""
    decided_by: str = "heuristic"  # "disabled" | "heuristic" | "fast_llm" | "fallback"


# ---------------------------------------------------------------------------
# 启发式护栏常量与工具
# ---------------------------------------------------------------------------

# 常见中英文寒暄/感谢短句（归一化后精确匹配，避免把「你好，请对比……」误判成闲聊）
_GREETING_TERMS: frozenset[str] = frozenset(
    {
        "你好",
        "您好",
        "哈喽",
        "嗨",
        "早上好",
        "早安",
        "中午好",
        "下午好",
        "晚上好",
        "晚安",
        "谢谢",
        "谢谢你",
        "多谢",
        "感谢",
        "感谢你",
        "hi",
        "hello",
        "hey",
        "thanks",
        "thank you",
        "good morning",
        "good afternoon",
        "good evening",
    }
)
# 允许寒暄短句后附带的语气词 / 英文客套尾缀
_GREETING_TRAILING = ("呀", "啊", "哦", "啦", "呢", "there", "!")
_MAX_GREETING_LEN = 16
_EDGE_PUNCT_RE = re.compile(r"^[\s\W_]+|[\s\W_]+$", re.UNICODE)

# 明确的多跳 / 工具 / 数据分析意图词（避免“注意力计算”等论文常见词误触发）
_COMPLEX_CJK_TERMS: tuple[str, ...] = (
    "对比",
    "比较",
    "区别",
    "异同",
    "差异",
    "跨文档",
    "跨文章",
    "多篇",
    "多文档",
    "表格",
    "脚本",
    "技能",
    "运行脚本",
    "执行脚本",
    "调用脚本",
    "数据表",
)
# 英文意图词必须作为独立单词出现（避免 compare 命中无关子串，同时容忍复数）
_COMPLEX_ASCII_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:compare|vs|sql|csv|tsv|parquet|scripts?|skills?)(?![A-Za-z0-9_])",
    re.IGNORECASE,
)

_ROUTER_SYSTEM_PROMPT = """你是一个查询复杂度路由器。请判断用户问题最适合的执行路径，只输出一个 JSON 对象，不要输出任何解释或 Markdown 代码块。

可选路径（route）：
- "direct_chat"：寒暄、闲聊、通用常识，无需查知识库即可回答；
- "fast_rag"：针对单篇论文或单个技术文档的事实、概念、机制或具体数值查询（即使同时问同一篇论文里的 2~3 个参数/指标，如“总参数、激活参数分别是多少”，也一律选 "fast_rag"）；
- "react_agent"：仅当需要跨多篇文档综合对比、查询 CSV/数据表写 SQL、运行技能脚本、或存在工具调用与多步推理需求时才选 "react_agent"。

输出格式：
{"route": "direct_chat | fast_rag | react_agent", "reason": "一句话理由", "rewritten_query": "为检索优化后的独立查询，若无改写则原样返回用户问题"}
"""


def _normalize_greeting(text: str) -> str:
    """去除首尾标点/空格并转小写，用于寒暄短句的精确匹配。"""
    return _EDGE_PUNCT_RE.sub("", (text or "").strip()).lower()


def _is_chitchat(query: str) -> bool:
    """判断是否为简短寒暄/感谢（零 LLM 调用）。"""
    cleaned = _normalize_greeting(query)
    if not cleaned or len(cleaned) > _MAX_GREETING_LEN:
        return False
    if cleaned in _GREETING_TERMS:
        return True
    for suffix in _GREETING_TRAILING:
        if cleaned.endswith(suffix):
            base = _normalize_greeting(cleaned[: -len(suffix)])
            if base and base in _GREETING_TERMS:
                return True
    return False


_COMPLEX_EVOLUTION_RE = re.compile(r"从[^，。？！\n]{1,28}到[^，。？！\n]{1,28}")


def _has_complex_intent(query: str) -> bool:
    """判断是否命中明确的多跳/工具/数据分析意图词。"""
    lowered = (query or "").lower()
    if any(term in lowered for term in _COMPLEX_CJK_TERMS):
        return True
    if _COMPLEX_EVOLUTION_RE.search(query or "") is not None:
        return True
    return _COMPLEX_ASCII_RE.search(lowered) is not None


def _parse_json_object(raw: str) -> dict[str, Any] | None:
    """先直接 json.loads，失败后用 repair_json_str 容错解析；非对象一律视为解析失败。"""
    text = (raw or "").strip()
    if not text:
        return None
    for candidate in (text, repair_json_str(text)):
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _parse_route_mode(value: Any) -> RouteMode | None:
    """把模型返回的 route 字符串映射为 RouteMode，非法值返回 None。"""
    if not isinstance(value, str):
        return None
    try:
        return RouteMode(value.strip().lower())
    except ValueError:
        return None


def _summarize_history(history: list[Message] | None, *, limit: int = 2) -> str:
    """把最近 N 条历史压缩成极短摘要，避免分类 prompt 膨胀。"""
    if not history:
        return ""
    lines: list[str] = []
    for message in history[-limit:]:
        content = (message.content or "").strip().replace("\n", " ")
        if not content:
            continue
        lines.append(f"- {message.role.value}: {content[:200]}")
    return "\n".join(lines)


async def _emit(callback: EventCallback | None, event: AgentEvent) -> None:
    if callback is not None:
        await callback(event)


class AdaptiveQueryRouter:
    """两层自适应查询路由器：启发式零延迟护栏 → FAST 模型语义分类（异常安全兜底 REACT_AGENT）。"""

    def __init__(
        self,
        *,
        llm_client: Any | None = None,
        enabled: bool = True,
        has_knowledge_base: bool = True,
    ) -> None:
        self._llm = llm_client
        self.enabled = enabled
        self.has_knowledge_base = has_knowledge_base

    async def route(
        self,
        query: str,
        *,
        history: list[Message] | None = None,
    ) -> RouteDecision:
        """判定输入问题的最优执行模式。

        规则：
        1. 若 `enabled=False`：直接返回 `RouteDecision(mode=REACT_AGENT, decided_by="disabled")`；
        2. 启发式护栏（零 LLM 延迟）：
           - 命中明确寒暄/感谢词且很短 → `DIRECT_CHAT`；
           - 命中多跳对比、跨文档、SQL/CSV/表格计算、运行脚本/技能等复杂意图词 → `REACT_AGENT`；
           - 若 `has_knowledge_base=False` 且非复杂工具任务 → `DIRECT_CHAT`；
        3. 若配置了 `llm_client`：调用 `ModelTier.FAST`（`tools=None, temperature=0.0`）输出 JSON
           `{"route": "...", "reason": "...", "rewritten_query": "..."}`，用 `repair_json_str` 容错解析；
           非法或调用异常时安全回退 `REACT_AGENT`（`decided_by="fallback"`）；
        4. 若未配置 `llm_client` 且有知识库：默认走 `FAST_RAG`（`decided_by="heuristic"`）。
        """
        # 1) 消融开关：彻底关闭路由，全部交给 ReAct Agent，零额外调用
        if not self.enabled:
            return RouteDecision(
                mode=RouteMode.REACT_AGENT,
                reason="router disabled",
                rewritten_query=query,
                decided_by="disabled",
            )

        # 2) 零延迟启发式护栏
        if _is_chitchat(query):
            return RouteDecision(
                mode=RouteMode.DIRECT_CHAT,
                reason="命中寒暄/感谢短句，直接对话即可",
                rewritten_query=query,
                decided_by="heuristic",
            )

        if _has_complex_intent(query):
            return RouteDecision(
                mode=RouteMode.REACT_AGENT,
                reason="命中多跳/跨文档/数据分析/脚本工具意图词",
                rewritten_query=query,
                decided_by="heuristic",
            )

        if not self.has_knowledge_base:
            return RouteDecision(
                mode=RouteMode.DIRECT_CHAT,
                reason="未配置知识库且非复杂工具任务，直接对话",
                rewritten_query=query,
                decided_by="heuristic",
            )

        # 3) FAST 轻量模型语义分类（异常/畸形输出安全回退 REACT_AGENT）
        if self._llm is not None:
            try:
                decision = await self._classify_with_llm(query, history)
            except Exception as exc:  # noqa: BLE001 - 路由绝不应阻断主流程
                brief = str(exc).replace("\n", " ")[:200]
                return RouteDecision(
                    mode=RouteMode.REACT_AGENT,
                    reason=f"路由模型调用或解析失败，已安全回退 ReAct Agent：{brief}",
                    rewritten_query=query,
                    decided_by="fallback",
                )
            return decision

        # 4) 无 LLM 但有知识库：默认单轮极速 RAG
        return RouteDecision(
            mode=RouteMode.FAST_RAG,
            reason="未配置路由模型，默认走单轮混合检索 RAG",
            rewritten_query=query,
            decided_by="heuristic",
        )

    async def _classify_with_llm(
        self,
        query: str,
        history: list[Message] | None,
    ) -> RouteDecision:
        """调用 FAST 模型完成语义分类；解析失败/非法 route 抛异常交由上层兜底。"""
        user_parts: list[str] = []
        summary = _summarize_history(history)
        if summary:
            user_parts.append(f"最近对话摘要：\n{summary}")
        user_parts.append(f"用户问题：{query}")
        messages = [
            Message(role=Role.SYSTEM, content=_ROUTER_SYSTEM_PROMPT),
            Message(role=Role.USER, content="\n\n".join(user_parts)),
        ]

        resp = await self._llm.stream_chat(
            messages,
            tier=ModelTier.FAST,
            tools=None,
            temperature=0.0,
        )
        payload = _parse_json_object(getattr(resp, "content", "") or "")
        if payload is None:
            raise ValueError("模型未返回合法的 JSON 对象")

        mode = _parse_route_mode(payload.get("route"))
        if mode is None:
            raise ValueError(f"非法的 route 值: {payload.get('route')!r}")

        reason = str(payload.get("reason") or "").strip() or "FAST 模型分类结果"
        rewritten = str(payload.get("rewritten_query") or "").strip() or query

        # 无知识库时不允许走 FAST_RAG，安全降级为直接对话
        if not self.has_knowledge_base and mode == RouteMode.FAST_RAG:
            mode = RouteMode.DIRECT_CHAT
            reason = f"{reason}（未配置知识库，FAST_RAG 已降级为 DIRECT_CHAT）"

        return RouteDecision(
            mode=mode,
            reason=reason,
            rewritten_query=rewritten,
            decided_by="fast_llm",
        )


class FastRAGRunner:
    """低延迟单轮 RAG 执行器（1 次检索 + 1 次生成），对外返回与 AgentEngine 完全一致的 AgentState。"""

    _SYSTEM_PROMPT = """你是一个严谨的检索增强问答助手。请严格依据下方「参考片段」回答用户问题：
1. 只使用参考片段中的事实作答，不得引入片段之外的记忆、猜测或编造；
2. 每个关键结论后必须使用 [cN] 标注来源分块（例如 [c1]），禁止标注参考片段中不存在的句柄；
3. 若参考片段不足以回答，请如实说明信息不足，并指出还缺少什么信息。"""

    def __init__(
        self,
        *,
        llm_client: Any,
        retriever: HybridRetriever,
        handle_registry: HandleRegistry | None = None,
        top_k: int = 5,
        enable_guardrail: bool = True,
    ) -> None:
        self._llm = llm_client
        self._retriever = retriever
        self._handles = handle_registry
        self._top_k = top_k
        self._enable_guardrail = enable_guardrail

    async def execute(
        self,
        query: str,
        *,
        rewritten_query: str | None = None,
        history: list[Message] | None = None,
        session_id: str = "default",
        request_id: str | None = None,
        on_event: EventCallback | None = None,
        tier: ModelTier = ModelTier.STRONG,
    ) -> AgentState:
        """执行单轮混合检索并流式生成带引用来源的最终回答，保证发射 COMPLETE 事件。"""
        req_id = request_id or uuid.uuid4().hex[:12]
        state = AgentState(
            session_id=session_id,
            request_id=req_id,
            query=query,
        )
        search_query = (rewritten_query or "").strip() or query

        async def _on_thought(delta: str) -> None:
            await _emit(
                on_event,
                AgentEvent(
                    type=EventType.THOUGHT_DELTA,
                    round_index=0,
                    data={"delta": delta},
                ),
            )

        async def _on_answer(delta: str) -> None:
            await _emit(
                on_event,
                AgentEvent(
                    type=EventType.ANSWER_DELTA,
                    round_index=0,
                    data={"delta": delta},
                ),
            )

        try:
            # 1) 单次混合检索（向量 + BM25 + RRF + Rerank + MMR）
            search_resp = await self._retriever.search(
                search_query,
                mode="hybrid",
                top_k=self._top_k,
            )
            evidence_block = self._format_evidence(search_resp)

            # 2) 固定 System Prompt + 历史 + 含证据的用户问题
            messages: list[Message] = [
                Message(role=Role.SYSTEM, content=self._SYSTEM_PROMPT),
                *(history or []),
                Message(
                    role=Role.USER,
                    content=(
                        f"参考片段：\n{evidence_block}\n\n"
                        f"问题：{query or search_query}"
                    ),
                ),
            ]

            # 3) 单次流式生成（不带工具，保证一次收敛）
            llm_resp = await self._llm.stream_chat(
                messages,
                tier=tier,
                tools=None,
                on_thought=_on_thought,
                on_answer=_on_answer,
            )

            # 4) 回填统一运行态，并将单次检索证据记入 tool_results，便于 Verifier 与 Eval 核验 [cN] 引用
            fast_rag_results = (
                [
                    ToolResult(
                        tool_call_id="fast_rag_0",
                        tool_name="fast_rag_retrieve",
                        success=True,
                        output=evidence_block,
                    )
                ]
                if getattr(search_resp, "hits", None)
                else []
            )
            state.final_answer = (llm_resp.content or "").strip() or "抱歉，未能基于检索结果生成有效回答。"
            state.is_complete = True
            state.total_usage = llm_resp.usage
            state.steps.append(
                AgentStep(
                    round_index=0,
                    thought=llm_resp.reasoning_content,
                    tool_calls=[],
                    tool_results=fast_rag_results,
                    usage=llm_resp.usage,
                    ttft_ms=llm_resp.ttft_ms,
                    latency_ms=llm_resp.latency_ms,
                    finish_reason=llm_resp.finish_reason,
                )
            )
        finally:
            # 与 AgentEngine 保持一致：无论成功、异常还是取消，都恰好发射一次 COMPLETE
            await _emit(
                on_event,
                AgentEvent(
                    type=EventType.COMPLETE,
                    round_index=state.current_round,
                    data={
                        "is_complete": state.is_complete,
                        "truncated": state.truncated,
                        "rounds": len(state.steps),
                        "total_usage": state.total_usage.model_dump(),
                    },
                ),
            )

        return state

    def _format_evidence(self, search_resp: Any) -> str:
        """把检索命中格式化为带短句柄的参考片段，显著降低 Token 并避免模型抄错长 UUID。"""
        blocks: list[str] = []
        for index, hit in enumerate(getattr(search_resp, "hits", []) or [], start=1):
            chunk = hit.chunk
            if self._handles is not None:
                chunk_ref = self._handles.register_chunk(chunk.chunk_id)
                doc_ref = self._handles.register_doc(chunk.doc_id)
            else:
                chunk_ref = chunk.chunk_id
                doc_ref = chunk.doc_id

            header = f"[{index}] chunk={chunk_ref} doc={doc_ref}"
            if chunk.doc_title:
                header += f" | {chunk.doc_title}"
            if chunk.section_path:
                header += f" | {chunk.section_path}"
            content, _ = sanitize_retrieved_text(
                chunk.content or "",
                enabled=self._enable_guardrail,
            )
            blocks.append(f"{header}\n{content.strip()}")

        return "\n\n".join(blocks) if blocks else "（未检索到相关参考片段）"
