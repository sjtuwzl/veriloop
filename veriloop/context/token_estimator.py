"""自校准 Token 估算器（CalibratedTokenEstimator）。

核心工程设计（借鉴 WeKnora `internal/agent/token/` 与 `calibration.go`）：
1. 零外部词表依赖的基线估算：中文字符约 1.0 raw token/字、英文与符号约 len/4，贴近 cl100k_base 特性。
2. 权威 Usage 优先：已有上一轮 API 返回的 `last_usage.total_tokens` 时，以它为基线，
   仅对新增消息做增量估算，消除累计误差。
3. 动态分词校准（scale ∈ [0.5, 1.5]）：
   DeepSeek / Qwen 中文分词常为 ~0.6 token/字，而基线按 1.0 估算会偏大近一倍。
   通过相邻两轮请求之间真实 `prompt_tokens` 增量除以新增消息文本的基线估算，自动学习校准系数
   `context_token_scale` 并持久化到 SQLite，让历史加载器与上下文压缩器使用同一把尺子。
4. 固定开销不乘系数：每条消息的固定格式开销（3 token）与对话尾开销（3 token）不参与 scale 缩放。
"""

from __future__ import annotations

from veriloop.core.types import Message, TokenUsage

PER_MESSAGE_OVERHEAD = 3
CONVERSATION_TAIL_OVERHEAD = 3
MIN_TOKEN_SCALE = 0.5
MAX_TOKEN_SCALE = 1.5
_MIN_VALID_RATIO = 0.3
_MAX_VALID_RATIO = 3.0


def estimate_raw_text_tokens(text: str) -> int:
    """不乘校准系数的基线文本 Token 估算（CJK 字符按 1.0，其余 ASCII/符号按 ~len/4）。"""
    raise NotImplementedError


class CalibratedTokenEstimator:
    """带自校准系数的上下文窗口 Token 估算器。"""

    def __init__(self, scale: float = 1.0) -> None:
        self._scale = 1.0
        self._calibration_count = 0
        self.set_scale(scale)

    @property
    def scale(self) -> float:
        return self._scale

    def set_scale(self, scale: float) -> float:
        """设置校准系数，自动钳制在 [MIN_TOKEN_SCALE, MAX_TOKEN_SCALE] 内并返回最终值。"""
        raise NotImplementedError

    def estimate_text(self, text: str) -> int:
        """估算一段文本的 Token 数（应用当前校准系数 scale）。"""
        raise NotImplementedError

    def estimate_message(self, message: Message) -> int:
        """估算单条消息的 Token 数（固定开销不乘 scale，文本/思考/工具调用参数乘 scale）。"""
        raise NotImplementedError

    def estimate_messages(self, messages: list[Message]) -> int:
        """全量估算整个消息列表的 Token 数。"""
        raise NotImplementedError

    def estimate_current_tokens(
        self,
        messages: list[Message],
        *,
        last_usage: TokenUsage | None = None,
        last_sent_msg_count: int = 0,
    ) -> int:
        """权威基线优先：若存在上一轮真实 Usage 且消息未被缩减，则基于 last_usage.total_tokens 做增量估算。"""
        raise NotImplementedError

    def calibrate_from_delta(
        self,
        *,
        prev_prompt_tokens: int,
        curr_prompt_tokens: int,
        added_messages: list[Message],
        min_sample_tokens: int = 256,
    ) -> float | None:
        """利用相邻两次 LLM 请求的真实 prompt_tokens 增量校准 scale。

        规则：
        1. 计算 `actual_delta = curr_prompt_tokens - prev_prompt_tokens`；
        2. 计算 `added_messages` 的纯文本基线 token 总和 `raw_text_delta`（不乘 scale）
           与固定消息开销 `overhead_delta = PER_MESSAGE_OVERHEAD * len(added_messages)`；
        3. 若 `raw_text_delta < min_sample_tokens` 或 `actual_delta <= overhead_delta`，放弃本次样本返回 None；
        4. 计算 `measured = (actual_delta - overhead_delta) / raw_text_delta`；
           若 `measured < 0.3` 或 `measured > 3.0` 视为离群样本返回 None；
        5. 将 `measured` 钳制到 `[0.5, 1.5]` 得到 `clamped`：
           首次校准（`_calibration_count == 0`）直接采用 `clamped`，
           后续采用指数平滑 `round(0.5 * self._scale + 0.5 * clamped, 4)`，递增 `_calibration_count` 并返回新 scale。
        """
        raise NotImplementedError
