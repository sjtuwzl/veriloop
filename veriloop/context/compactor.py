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

from typing import Any

from pydantic import BaseModel, Field

from veriloop.context.token_estimator import CalibratedTokenEstimator
from veriloop.core.types import Message
from veriloop.storage.db import SQLiteStorage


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
    raise NotImplementedError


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
    raise NotImplementedError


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
        raise NotImplementedError

    async def compact(
        self,
        messages: list[Message],
        *,
        storage: SQLiteStorage | None = None,
        force: bool = False,
    ) -> CompactionResult:
        """执行上下文压缩，必要时持久化 Checkpoint 并返回压缩结果。"""
        raise NotImplementedError
