"""反思与引用忠实度校验器（CitationVerifier / Self-Reflection Gate）。

针对 WeKnora 短板的差异化升级：
- WeKnora 在 YAML 里预留了 `reflection_enabled`，但后端实际并未消费。
- 本模块实现「机械引用核验（零 Token）+ FAST 模型语义忠实度裁判（LLM-as-a-Judge）」两阶段校验，
  通过 Step 3 预留的 `AgentEngine(verifier=...)` 钩子无缝接入，在交付最终答案前拦住幻觉引用与无据编造。
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Awaitable, Callable, Iterator
from typing import Any

from pydantic import BaseModel, Field

from veriloop.core.types import AgentState, Message, ModelTier, Role
from veriloop.tools.registry import repair_json_str

AnswerVerifier = Callable[[str, AgentState, list[Message]], Awaitable[str | None]]

# 独立词边界句柄正则：`c1` 不能命中 `c10`，`d1` 不能命中 `md1` / `android1`（与 handles.py 完全一致）。
_HANDLE_RE = re.compile(r"(?<![A-Za-z0-9_])(?:art://\d+|[cd]\d+)(?![A-Za-z0-9_])")
# 合法分块句柄：用于判断检索是否真的返回了可引用的分块证据。
_CHUNK_HANDLE_RE = re.compile(r"c\d+")
_RETRIEVAL_TOOL_NAMES = frozenset({"search_knowledge", "read_document"})

_SEMANTIC_JUDGE_SYSTEM_PROMPT = """你是检索增强回答的忠实度裁判。请判断候选回答中的关键结论是否能由给定工具证据支持。
判定标准（务必严格执行，避免误拒高质量回答）：
1. 仅当候选回答出现与证据直接矛盾的数值、事实，或出现证据中完全没有依据、明确属于无中生有的编造结论时，才返回 "supported": false，并在 unsupported_claims 中逐条列出具体冲突或编造点。
2. 对于证据的合理改写、同义替换、归纳总结、要点合并、详略调整，以及措辞、语气、格式、引用标记上的差异，必须判定为 "supported": true，不得仅因表述不同而拒绝。
3. 不得因回答比证据更简洁或更详细（只要没有新增证据之外的事实）、调整了信息顺序、或使用不同但等价的术语而判定不忠实。
4. 只依据给定工具证据判断，不得用先验知识替回答补充依据；若回答只是对证据的合理概括、且未引入新事实，仍应判定为 "supported": true。
5. 只输出一个 JSON 对象，不要输出解释或 Markdown 代码块：
{"supported": true 或 false, "unsupported_claims": ["与证据直接冲突或无中生有的具体结论"], "feedback": "中文修正建议"}"""

# 兼容旧常量名，实际请使用 _SEMANTIC_JUDGE_SYSTEM_PROMPT。
_JUDGE_SYSTEM_PROMPT = _SEMANTIC_JUDGE_SYSTEM_PROMPT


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


def _iter_strings(value: Any) -> Iterator[str]:
    """递归展开 metadata 中的字符串 / 列表 / 嵌套字典，产出可扫描的文本片段。"""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _iter_strings(item)
    elif isinstance(value, (list, tuple, set, frozenset)):
        for item in value:
            yield from _iter_strings(item)


def _iter_handles(text: str) -> Iterator[str]:
    for match in _HANDLE_RE.finditer(text or ""):
        yield match.group(0)


def extract_cited_handles(text: str) -> list[str]:
    """从模型回答中提取独立词边界的引用句柄（`cN`、`dN`、`art://N`），去重保序返回。"""
    handles: list[str] = []
    seen: set[str] = set()
    for handle in _iter_handles(text):
        if handle not in seen:
            seen.add(handle)
            handles.append(handle)
    return handles


def extract_evidence_handles(state: AgentState, messages: list[Message]) -> list[str]:
    """从本轮工具执行结果（state.steps 与 Role.TOOL 消息）中提取真实出现过的合法句柄集合，去重保序返回。"""
    handles: list[str] = []
    seen: set[str] = set()

    def _add(text: str) -> None:
        for handle in _iter_handles(text):
            if handle not in seen:
                seen.add(handle)
                handles.append(handle)

    # 1) 结构化工具轨迹：output 与 metadata 中可能出现的句柄（含嵌套列表/字典）
    for step in state.steps:
        for result in step.tool_results:
            _add(result.output)
            for text in _iter_strings(result.metadata):
                _add(text)

    # 2) 写回上下文的工具消息（与 steps 互为补充，兼容无 steps 的调用方）
    for message in messages:
        if message.role == Role.TOOL:
            _add(message.content)

    return handles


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


def _normalize_supported(value: Any) -> bool | None:
    """把裁判返回的 supported 归一化为布尔值；无法识别时返回 None（视为未表态）。"""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "yes", "supported"}:
            return True
        if lowered in {"false", "no", "unsupported"}:
            return False
    return None


def _detect_retrieval(state: AgentState, messages: list[Message]) -> bool:
    """判断本轮是否真正执行过检索类工具（并成功返回）。"""
    for step in state.steps:
        for result in step.tool_results:
            if result.success and result.tool_name in _RETRIEVAL_TOOL_NAMES:
                return True

    for message in messages:
        if message.role != Role.TOOL:
            continue
        name = message.name or ""
        if name in _RETRIEVAL_TOOL_NAMES:
            return True
        # 兼容未携带 name 的 TOOL 消息：内容中出现 chunk_id 字段同样说明是检索证据
        if not name and "chunk_id=" in (message.content or ""):
            return True
    return False


def _has_tool_evidence(state: AgentState, messages: list[Message]) -> bool:
    return any(len(step.tool_results) > 0 for step in state.steps) or any(
        message.role == Role.TOOL for message in messages
    )


def _collect_evidence_text(state: AgentState, messages: list[Message]) -> str:
    """汇总工具轨迹与 TOOL 消息中的证据正文，供语义裁判审阅。"""
    parts: list[str] = []
    for step in state.steps:
        for result in step.tool_results:
            parts.append(
                f"[工具 {result.tool_name}] success={result.success}\n{result.output}"
            )
    for message in messages:
        if message.role == Role.TOOL:
            label = f" {message.name}" if message.name else ""
            parts.append(f"[工具消息{label}]\n{message.content}")
    return "\n\n".join(parts)


def _preview_handles(handles: list[str], *, limit: int = 10) -> str:
    shown = handles[:limit]
    text = "、".join(shown)
    if len(handles) > limit:
        text += f" 等 {len(handles)} 个"
    return text


_NUMERIC_OR_CLAIM_RE = re.compile(
    r"\d+(?:\.\d+)?\s*(?:%|x|倍|ms|s|b|m|t|k|gb|mb|usd|美元|tflops)|"
    r"(?:对比|相比|高于|低于|提升|下降|加速|超过|优于|不如)",
    re.IGNORECASE,
)


def _needs_semantic_judge(answer: str, state: AgentState) -> bool:
    """条件触发 Stage 2 语义裁判：包含数值/倍数/对比结论或多步推理时启用，避免简单问答白加延迟。"""
    if _NUMERIC_OR_CLAIM_RE.search(answer or "") is not None:
        return True
    tool_rounds = sum(1 for step in state.steps if step.tool_results)
    return tool_rounds >= 2


class CitationVerifier:
    """两阶段引用与忠实度校验器：机械防伪造引用 → 条件触发轻量 FAST 模型语义核验。"""

    def __init__(
        self,
        *,
        llm_client: Any | None = None,
        enabled: bool = True,
        require_citations_when_retrieved: bool = True,
        max_evidence_chars: int = 8_000,
        judge_timeout_sec: float = 15.0,
    ) -> None:
        self._llm = llm_client
        self.enabled = enabled
        self.require_citations_when_retrieved = require_citations_when_retrieved
        self.max_evidence_chars = max_evidence_chars
        self.judge_timeout_sec = judge_timeout_sec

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
           - 仅当 `llm_client is not None`、机械核验尚未失败且本轮存在真实工具证据时，
             调用 `ModelTier.FAST`（`tools=None, temperature=0.0`）审查回答是否忠实于工具证据，
             解析 JSON `{"supported": bool, "unsupported_claims": [...], "feedback": "..."}`；
           - 若语义裁判调用失败或返回畸形 JSON，安全忽略语义裁判（不破坏正常回答），仅保留机械核验结论；
        4. 汇总 `passed` 与清晰的中文修正建议 `feedback`（指出具体伪造引用、缺失引用或无据结论）。
        """
        # 1) 消融开关
        if not self.enabled:
            return VerificationReport(passed=True, skipped=True)

        # 2) Stage 1：机械引用核验（零 Token）
        cited_handles = extract_cited_handles(answer)
        available_handles = extract_evidence_handles(state, messages)
        available_set = set(available_handles)
        fabricated_citations = [h for h in cited_handles if h not in available_set]

        retrieval_performed = _detect_retrieval(state, messages)
        has_chunk_evidence = any(_CHUNK_HANDLE_RE.fullmatch(h) for h in available_handles)
        missing_citations = bool(
            self.require_citations_when_retrieved
            and retrieval_performed
            and has_chunk_evidence
            and not cited_handles
        )

        # 3) Stage 2：FAST 模型语义忠实度裁判（仅在机械核验无错误且确有工具证据时启用）
        unsupported_claims: list[str] = []
        judge_feedback = ""
        semantic_supported = True
        judge_used = False

        if (
            self._llm is not None
            and _has_tool_evidence(state, messages)
            and not fabricated_citations
            and not missing_citations
            and _needs_semantic_judge(answer, state)
        ):
            judge_used = True
            try:
                evidence_text = _collect_evidence_text(state, messages)
                if self.max_evidence_chars > 0:
                    evidence_text = evidence_text[: self.max_evidence_chars]

                judge_messages = [
                    Message(role=Role.SYSTEM, content=_SEMANTIC_JUDGE_SYSTEM_PROMPT),
                    Message(
                        role=Role.USER,
                        content=(
                            f"【工具证据】\n{evidence_text}\n\n"
                            f"【用户问题】\n{state.query}\n\n"
                            f"【候选回答】\n{answer}"
                        ),
                    ),
                ]
                judge_resp = await asyncio.wait_for(
                    self._llm.stream_chat(
                        judge_messages,
                        tier=ModelTier.FAST,
                        tools=None,
                        temperature=0.0,
                    ),
                    timeout=self.judge_timeout_sec,
                )
                payload = _parse_json_object(getattr(judge_resp, "content", "") or "")
                if payload is not None:
                    supported = _normalize_supported(payload.get("supported"))
                    if supported is False:
                        semantic_supported = False
                        raw_claims = payload.get("unsupported_claims") or []
                        if isinstance(raw_claims, list):
                            unsupported_claims = [
                                str(item).strip()
                                for item in raw_claims
                                if str(item).strip()
                            ]
                        judge_feedback = str(payload.get("feedback") or "").strip()
            except Exception:  # noqa: BLE001 - 语义裁判绝不应阻塞正常回答
                unsupported_claims = []
                semantic_supported = True
                judge_feedback = ""

        # 4) 汇总判定与中文修正建议
        passed = (
            (not fabricated_citations)
            and (not missing_citations)
            and (not unsupported_claims and semantic_supported)
        )

        feedback_parts: list[str] = []
        if fabricated_citations:
            feedback_parts.append(
                "回答引用了检索证据中不存在的伪造句柄："
                f"{_preview_handles(fabricated_citations)}。"
                "请只引用本轮工具证据中真实出现的句柄"
                f"（可用句柄：{_preview_handles(available_handles) or '无'}），或删除无效引用。"
            )
        if missing_citations:
            chunk_handles = [h for h in available_handles if _CHUNK_HANDLE_RE.fullmatch(h)]
            feedback_parts.append(
                "本轮已检索知识库并获得了合法分块证据"
                f"（如：{_preview_handles(chunk_handles)}），但回答没有标注任何 [cN] 引用。"
                "请在每个关键结论后补充对应分块引用（如 [c1]）。"
            )
        if not semantic_supported:
            detail = "；".join(unsupported_claims)
            message = "语义忠实度裁判认为回答与工具证据存在冲突或无据"
            if detail:
                message += f"：{detail}"
            feedback_parts.append(f"{message}。")
            if judge_feedback:
                feedback_parts.append(f"裁判修正建议：{judge_feedback}")

        feedback = "" if passed else "\n".join(feedback_parts)
        if not passed and not feedback:
            feedback = "回答未通过引用与忠实度核验，请严格依据本轮工具证据修正后重新输出完整答案。"

        return VerificationReport(
            passed=passed,
            skipped=False,
            cited_handles=cited_handles,
            available_handles=available_handles,
            fabricated_citations=fabricated_citations,
            missing_citations=missing_citations,
            unsupported_claims=unsupported_claims,
            feedback=feedback,
            judge_used=judge_used,
        )

    def as_engine_hook(self) -> AnswerVerifier:
        """适配 Step 3 `AgentEngine(verifier=...)` 协议：通过返回 None，未通过返回修正反馈文本。"""

        async def _hook(
            answer: str,
            state: AgentState,
            messages: list[Message],
        ) -> str | None:
            report = await self.verify(answer, state, messages)
            if report.passed:
                return None
            return report.feedback or "回答未通过引用与忠实度核验，请依据工具证据修正后重新输出完整答案。"

        return _hook
