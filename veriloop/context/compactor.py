"""渐进式上下文压缩器与压缩点持久化（ContextCompactor）。

核心工程设计（借鉴 WeKnora `internal/agent/compaction/`）：
1. 协议安全切点（find_safe_cut_index）：按 Token 预算保留尾部最近原文，但**绝不拆开**
   `assistant(tool_calls)` 与其对应的 `tool` 结果消息，避免发往 API 报 400。
2. 机械提取关键引用（extract_tracked_refs）：类似 WeKnora `fileops.go`，在压缩前机械提取
   被摘要消息中出现过的文件路径与短句柄（`art://N`、`dN`、`cN`）附入摘要，防止模型遗忘产物或来源。
3. 强弱模型降本 + 失败降级归档：优先调用 `ModelTier.FAST` 生成结构化摘要；若摘要模型不可用
   或调用失败，自动降级为有预算上限的原始文本归档并标记 `degraded=True`，绝不阻塞主流程。
4. 压缩点持久化（Checkpoint）：当切点恰好落在某个已落库轮次边界（`last_compacted.turn_id` 非空
   且与保留尾部首条消息的 `turn_id` 不同）时，将摘要写回 SQLite `turns.context_checkpoint`，
   后续轮次直接从压缩点恢复，不再对同一段历史重复摘要。
5. 最小收益保护：非强制模式下若压缩释放空间不足 5%，放弃替换本轮上下文，但若已产生有效轮次边界
   压缩点仍落盘保存。
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from veriloop.context.token_estimator import CalibratedTokenEstimator
from veriloop.core.types import Message, ModelTier, Role
from veriloop.storage.db import SQLiteStorage


# 常见代码 / 文档 / 数据产物后缀。使用内联忽略大小写，避免影响短句柄（cN / dN 必须小写）。
_FILE_EXTENSIONS = (
    r"py|pyi|ipynb|js|jsx|ts|tsx|java|c|cc|cpp|cxx|h|hh|hpp|cs|go|rs|rb|php|"
    r"swift|kt|kts|scala|sh|bash|zsh|ps1|bat|cmd|sql|json|jsonl|yaml|yml|"
    r"toml|ini|cfg|conf|xml|html?|css|scss|less|md|markdown|rst|txt|log|"
    r"csv|tsv|pdf|docx?|xlsx?|pptx?|epub|png|jpe?g|gif|svg|webp|bmp|zip|"
    r"tar|gz|tgz|bz2|xz|7z|rar|parquet|feather|pkl|npy|npz|h5|hdf5|onnx|"
    r"pt|pth|ckpt|bin|tex|bib"
)

_TRACKED_REF_RE = re.compile(
    # 短句柄：必须在独立词边界上，c1 不命中 c10，d1 不命中 md1 / android1。
    r"(?<![A-Za-z0-9_])(?:art://\d+|[cd]\d+)(?![A-Za-z0-9_])"
    r"|"
    # Unix / Windows / 相对路径，或裸文件名（如 paper.py）。
    r"(?<![A-Za-z0-9_])"
    r"(?:[A-Za-z]:[\\/]|/|\.{1,2}[\\/])?"
    r"(?:[\w.\-]+[\\/])*"
    r"[\w.\-]+"
    r"\.(?i:" + _FILE_EXTENSIONS + r")"
    r"(?![A-Za-z0-9_])"
)

_SUMMARY_SYSTEM_PROMPT = (
    "你是一个上下文压缩器。请把较早的对话历史压缩成简洁、结构化的中文摘要，"
    "必须保留：关键事实与结论、重要数字、未完成的任务、用户约束，以及出现的文件路径、"
    "文档/分块/产物句柄（如 d1、c2、art://3）。不要编造信息，不要调用工具。"
)

_SUMMARY_USER_PROMPT = (
    "请压缩以下早期对话历史。输出应是可直接替代原文的精炼摘要，"
    "不得遗漏上述关键引用：\n\n{transcript}"
)


class CompactionResult(BaseModel):
    """单次上下文压缩的执行结果与遥测信息。"""

    compacted: bool = False
    messages: list[Message] = Field(default_factory=list)
    before_tokens: int = 0
    after_tokens: int = 0
    summary_text: str = ""
    checkpoint_turn_id: str | None = None
    degraded: bool = False
    extracted_refs: list[str] = Field(default_factory=list)


def extract_tracked_refs(messages: list[Message]) -> list[str]:
    """从待压缩消息中机械提取文件路径与短句柄（`art://N`, `dN`, `cN`），去重保序返回。"""

    refs: list[str] = []
    seen: set[str] = set()

    def _collect(text: str | None) -> None:
        if not text:
            return
        for match in _TRACKED_REF_RE.finditer(text):
            ref = match.group(0)
            if ref not in seen:
                seen.add(ref)
                refs.append(ref)

    for message in messages:
        _collect(message.content)
        _collect(message.reasoning_content)
        for tool_call in message.tool_calls:
            _collect(tool_call.arguments_raw)

    return refs


def find_safe_cut_index(
    messages: list[Message],
    estimator: CalibratedTokenEstimator,
    keep_recent_tokens: int,
) -> int:
    """计算安全的上下文切分下标 `cut_idx`（保留 `messages[0]` 与 `messages[cut_idx:]`，压缩 `messages[1:cut_idx]`）。

    约束：
    - `messages[0]`（System Prompt）永远不参与压缩；
    - 从尾部往前累加 Token 直到超过 `keep_recent_tokens` 确定候选切点；
    - 若候选切点落在 `Role.TOOL` 消息上，必须继续前移至配对的 `Role.ASSISTANT(tool_calls)` 之前，
      确保不会把工具调用和工具结果拆散；
    - 若无法切出任何可压缩消息，返回 `<= 1`（通常为 1）。
    """
    if len(messages) <= 2:
        return 1

    cut_idx = len(messages)
    accumulated = 0

    # 从末尾往前装填尾部保留窗口。最后一条消息无论如何都保留（最新上下文不可丢）。
    for index in range(len(messages) - 1, 0, -1):
        message_tokens = estimator.estimate_message(messages[index])
        if cut_idx < len(messages) and accumulated + message_tokens > keep_recent_tokens:
            break
        accumulated += message_tokens
        cut_idx = index

    # 安全边界修正：切点不能落在 TOOL 消息上，否则保留尾部会以孤儿工具结果开头。
    # 向左越过整段连续 TOOL，停在紧邻前方的 ASSISTANT(tool_calls) 上，使其完整保留。
    if cut_idx < len(messages) and messages[cut_idx].role == Role.TOOL:
        while cut_idx > 1 and messages[cut_idx].role == Role.TOOL:
            cut_idx -= 1
        if cut_idx <= 1:
            return 1
        if messages[cut_idx].role == Role.TOOL:
            return 1

    return cut_idx if cut_idx > 1 else 1


def _render_message_for_summary(message: Message) -> str:
    """把一条消息渲染为供摘要模型 / 降级归档读取的纯文本。"""
    parts: list[str] = [f"[{message.role.value}]"]
    if message.content:
        parts.append(message.content)
    if message.reasoning_content:
        parts.append(f"(reasoning) {message.reasoning_content}")
    for tool_call in message.tool_calls:
        parts.append(f"(tool_call {tool_call.name}) {tool_call.arguments_raw}")
    if message.role == Role.TOOL:
        if message.name:
            parts.append(f"(tool_name) {message.name}")
        if message.tool_call_id:
            parts.append(f"(tool_call_id) {message.tool_call_id}")
    return "\n".join(parts)


def _build_summary_prompt(messages: list[Message]) -> list[Message]:
    """构造弱模型摘要请求（System 约束 + 待压缩历史正文）。"""
    transcript = "\n\n".join(_render_message_for_summary(message) for message in messages)
    return [
        Message(role=Role.SYSTEM, content=_SUMMARY_SYSTEM_PROMPT),
        Message(role=Role.USER, content=_SUMMARY_USER_PROMPT.format(transcript=transcript)),
    ]


class ContextCompactor:
    """上下文窗口预算管理与渐进式压缩器。"""

    def __init__(
        self,
        *,
        llm_client: Any | None,
        estimator: CalibratedTokenEstimator,
        max_context_tokens: int = 64_000,
        keep_recent_tokens: int = 12_000,
        reserve_tokens: int = 8_000,
        enabled: bool = True,
    ) -> None:
        self._llm = llm_client
        self._estimator = estimator
        self.max_context_tokens = max_context_tokens
        self.keep_recent_tokens = keep_recent_tokens
        self.reserve_tokens = reserve_tokens
        self.enabled = enabled

    @property
    def trigger_threshold(self) -> int:
        return max(1, self.max_context_tokens - self.reserve_tokens)

    def should_compact(
        self,
        messages: list[Message],
        *,
        current_tokens: int | None = None,
    ) -> bool:
        """判断当前上下文是否已超过触发阈值（disabled 时永远返回 False）。"""
        if not self.enabled:
            return False
        tokens = (
            current_tokens
            if current_tokens is not None
            else self._estimator.estimate_messages(messages)
        )
        return tokens > self.trigger_threshold

    def _build_degraded_summary(self, messages: list[Message]) -> str:
        """摘要模型不可用时的兜底：按字符预算保留最近片段并注明省略条数。"""
        budget_chars = max(240, min(4000, self.keep_recent_tokens * 2))
        parts: list[str] = []
        used = 0
        omitted = 0

        for position in range(len(messages) - 1, -1, -1):
            part = _render_message_for_summary(messages[position])
            if used + len(part) <= budget_chars:
                parts.append(part)
                used += len(part)
                continue

            if not parts:
                # 单条最新消息就超出预算：只保留其末尾片段（近期信息优先）。
                parts.append(part[-budget_chars:])
                omitted = position
            else:
                omitted = position + 1
            break

        parts.reverse()
        note = f"（已省略早期 {omitted} 条消息）"
        header = (
            "[Degraded Archive] 摘要模型不可用，以下为按字符预算保留的近期原始对话片段。"
        )
        return header + note + "\n" + "\n\n".join(parts)

    async def compact(
        self,
        messages: list[Message],
        *,
        storage: SQLiteStorage | None = None,
        force: bool = False,
    ) -> CompactionResult:
        """执行上下文压缩，必要时持久化 Checkpoint 并返回压缩结果。"""
        before_tokens = self._estimator.estimate_messages(messages)

        def _unchanged() -> CompactionResult:
            return CompactionResult(
                compacted=False,
                messages=list(messages),
                before_tokens=before_tokens,
                after_tokens=before_tokens,
            )

        if (not self.enabled and not force) or (
            not force and before_tokens <= self.trigger_threshold
        ):
            return _unchanged()

        effective_keep = min(
            self.keep_recent_tokens,
            max(1, self.trigger_threshold // 2),
        )
        cut_idx = find_safe_cut_index(messages, self._estimator, effective_keep)
        if cut_idx <= 1:
            return _unchanged()

        to_compact = messages[1:cut_idx]
        kept_tail = messages[cut_idx:]
        if not to_compact:
            return _unchanged()

        refs = extract_tracked_refs(to_compact)

        degraded = False
        summary_body = ""
        if self._llm is None:
            degraded = True
            summary_body = self._build_degraded_summary(to_compact)
        else:
            try:
                response = await self._llm.stream_chat(
                    _build_summary_prompt(to_compact),
                    tier=ModelTier.FAST,
                    tools=None,
                    temperature=0.2,
                )
                summary_body = (response.content or "").strip()
                if not summary_body:
                    raise ValueError("summary model returned empty content")
            except Exception:
                degraded = True
                summary_body = self._build_degraded_summary(to_compact)

        if refs:
            summary_body += "\n\n[Tracked Files & Handles]: " + ", ".join(refs)

        summary_msg = Message(
            role=Role.USER,
            content=f"[Conversation Context Checkpoint]\n{summary_body}",
        )
        new_messages = [messages[0], summary_msg, *kept_tail]

        checkpoint_turn_id: str | None = None
        last_compacted_turn_id = to_compact[-1].turn_id
        if last_compacted_turn_id and (
            not kept_tail or kept_tail[0].turn_id != last_compacted_turn_id
        ):
            checkpoint_turn_id = last_compacted_turn_id
            if storage is not None:
                await storage.update_turn_checkpoint(
                    checkpoint_turn_id,
                    summary_body,
                    degraded=degraded,
                )

        after_tokens = self._estimator.estimate_messages(new_messages)

        # 最小收益保护：释放不足 5% 时不替换上下文，但已产生的压缩点仍然有效。
        if not force and after_tokens >= before_tokens * 0.95:
            return CompactionResult(
                compacted=False,
                messages=list(messages),
                before_tokens=before_tokens,
                after_tokens=before_tokens,
                summary_text=summary_body,
                checkpoint_turn_id=checkpoint_turn_id,
                degraded=degraded,
                extracted_refs=refs,
            )

        return CompactionResult(
            compacted=True,
            messages=new_messages,
            before_tokens=before_tokens,
            after_tokens=after_tokens,
            summary_text=summary_body,
            checkpoint_turn_id=checkpoint_turn_id,
            degraded=degraded,
            extracted_refs=refs,
        )
