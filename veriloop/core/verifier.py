"""反思与引用忠实度校验器（CitationVerifier / Self-Reflection Gate）。

针对 WeKnora 短板的差异化升级：
- WeKnora 在 YAML 里预留了 `reflection_enabled`，但后端实际并未消费。
- 本模块实现「机械引用核验（零 Token）+ FAST 模型语义忠实度裁判（LLM-as-a-Judge）」两阶段校验，
  通过 Step 3 预留的 `AgentEngine(verifier=...)` 钩子无缝接入，在交付最终答案前拦住幻觉引用与无据编造。
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, Field

from veriloop.core.types import AgentState, Message

AnswerVerifier = Callable[[str, AgentState, list[Message]], Awaitable[str | None]]


class VerificationReport(BaseModel):
    """一次反思校验的结构化报告（同时供 EventType.VERIFY_RESULT 与 Stage 4 Eval 统计）。"""

    passed: bool = True
    skipped: bool = False
    cited_handles: list[str] = Field(default_factory=list)
    available_handles: list[str] = Field(default_factory=list)
    fabricated_citations: list[str] = Field(default_factory=list)
    missing_citations: bool = False
    unsupported_claims: list[str] = Field(default_factory=list)
    feedback: str = ""
    judge_used: bool = False


def extract_cited_handles(text: str) -> list[str]:
    """从模型回答中提取独立词边界的引用句柄（`cN`、`dN`、`art://N`），去重保序返回。"""
    raise NotImplementedError


def extract_evidence_handles(state: AgentState, messages: list[Message]) -> list[str]:
    """从本轮工具执行结果（state.steps 与 Role.TOOL 消息）中提取真实出现过的合法句柄集合，去重保序返回。"""
    raise NotImplementedError


class CitationVerifier:
    """两阶段引用与忠实度校验器：机械防伪造引用 → 轻量 FAST 模型语义核验。"""

    def __init__(
        self,
        *,
        llm_client: Any | None = None,
        enabled: bool = True,
        require_citations_when_retrieved: bool = True,
        max_evidence_chars: int = 8_000,
    ) -> None:
        self._llm = llm_client
        self.enabled = enabled
        self.require_citations_when_retrieved = require_citations_when_retrieved
        self.max_evidence_chars = max_evidence_chars

    async def verify(
        self,
        answer: str,
        state: AgentState,
        messages: list[Message],
    ) -> VerificationReport:
        """执行两阶段核验并返回 VerificationReport。

        流程：
        1. 若 `enabled=False`：直接返回 `VerificationReport(passed=True, skipped=True)`；
        2. 机械核验（零 Token）：
           - 提取 `cited_handles = extract_cited_handles(answer)` 与 `available_handles = extract_evidence_handles(state, messages)`；
           - 找出不在 `available_handles` 中的 `fabricated_citations`（伪造/幻觉引用）；
           - 若 `require_citations_when_retrieved=True` 且本轮调用了检索工具并拿到了合法分块句柄（如 `cN`），
             但 `cited_handles` 为空，标记 `missing_citations=True`；
        3. 语义忠实度核验（可选）：
           - 仅当 `llm_client is not None`、机械核验尚未失败（或需补充语义检查）且本轮存在真实工具证据时，
             调用 `ModelTier.FAST`（`tools=None, temperature=0.0`）审查回答是否忠实于工具证据，
             解析 JSON `{"supported": bool, "unsupported_claims": [...], "feedback": "..."}`；
           - 若语义裁判调用失败或返回畸形 JSON，安全忽略语义裁判（不破坏正常回答），仅保留机械核验结论；
        4. 汇总 `passed` 与清晰的中文修正建议 `feedback`（指出具体伪造引用、缺失引用或无据结论）。
        """
        raise NotImplementedError

    def as_engine_hook(self) -> AnswerVerifier:
        """适配 Step 3 `AgentEngine(verifier=...)` 协议：通过返回 None，未通过返回修正反馈文本。"""
        raise NotImplementedError
