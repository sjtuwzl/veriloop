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

from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from veriloop.context.handles import HandleRegistry
from veriloop.core.types import AgentEvent, AgentState, Message, ModelTier
from veriloop.rag.retriever import HybridRetriever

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
        raise NotImplementedError


class FastRAGRunner:
    """低延迟单轮 RAG 执行器（1 次检索 + 1 次生成），对外返回与 AgentEngine 完全一致的 AgentState。"""

    def __init__(
        self,
        *,
        llm_client: Any,
        retriever: HybridRetriever,
        handle_registry: HandleRegistry | None = None,
        top_k: int = 5,
    ) -> None:
        self._llm = llm_client
        self._retriever = retriever
        self._handles = handle_registry
        self._top_k = top_k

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
        raise NotImplementedError
