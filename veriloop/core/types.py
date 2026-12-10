"""核心领域数据契约（Core Domain Contracts）。

设计原则：
1. 全项目所有子模块（Engine、Context、Tools、Governance、Eval）只依赖本文件的强类型协议，避免循环依赖。
2. 完整记录 reasoning_content、cached_tokens、ttft_ms、latency_ms 和 turn_id：
   - reasoning_content: 原生支持思考链模型（如 DeepSeek-R1 / Qwen Thinking）
   - cached_tokens: 量化 Prompt Cache 命中率（消融实验核心指标）
   - turn_id: 标记消息归属的落库轮次，供后续上下文压缩判断“是否落在轮次边界以持久化 Checkpoint”
3. 事件驱动输出协议（AgentEvent）：让引擎与 CLI / SSE / Eval 彻底解耦。
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import StrEnum
from typing import Any
from pydantic import BaseModel, Field


class Role(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ModelTier(StrEnum):
    """异构模型层级：根据子任务复杂度路由，平衡质量、成本与延迟。"""

    STRONG = "strong"
    FAST = "fast"


class EventType(StrEnum):
    """引擎对外发射的标准化事件类型（CLI / SSE / Eval 共用）。"""

    THOUGHT_DELTA = "thought_delta"      # 思考过程流式增量
    ANSWER_DELTA = "answer_delta"        # 最终正文流式增量
    TOOL_CALL_START = "tool_call_start"  # 开始调用工具
    TOOL_RESULT = "tool_result"          # 工具执行结果
    CONTEXT_COMPACTED = "context_compacted"  # 触发上下文压缩
    VERIFY_RESULT = "verify_result"      # Verifier 反思核验结果
    HITL_REQUIRED = "hitl_required"      # 需要人工审批/挂起
    ERROR = "error"                      # 不可恢复错误
    COMPLETE = "complete"                # 单轮问答终态完成


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0  # 命中供应商 Prompt Cache 的 token 数

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            prompt_tokens=self.prompt_tokens + other.prompt_tokens,
            completion_tokens=self.completion_tokens + other.completion_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
            cached_tokens=self.cached_tokens + other.cached_tokens,
        )


class ToolCall(BaseModel):
    """模型发起的一次工具调用请求。"""

    id: str
    name: str
    arguments_raw: str = ""
    arguments: dict[str, Any] | None = None


class ToolResult(BaseModel):
    """工具执行后的标准化返回。"""

    tool_call_id: str
    tool_name: str
    success: bool
    output: str
    error: str | None = None
    truncated: bool = False
    duration_ms: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class Message(BaseModel):
    """统一对话消息模型，内部携带元数据，对外可干净序列化为 OpenAI 协议格式。"""

    role: Role
    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None

    # --- 仅内部引擎使用的元数据（不发送给 LLM API）---
    turn_id: str | None = None  # 关联已落库轮次 ID，用于 Checkpoint 边界判定
    is_transient: bool = False  # 临时运行时提醒（如 nudge），不持久化到对话历史

    def to_openai_dict(self) -> dict[str, Any]:
        """转换为标准 OpenAI Chat Completions 消息字典。"""
        payload: dict[str, Any] = {"role": self.role.value}

        if self.role == Role.ASSISTANT and self.tool_calls:
            payload["content"] = self.content or None
            payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.arguments_raw,
                    },
                }
                for tc in self.tool_calls
            ]
        elif self.role == Role.TOOL:
            payload["tool_call_id"] = self.tool_call_id or ""
            if self.name:
                payload["name"] = self.name
            payload["content"] = self.content
        else:
            payload["content"] = self.content

        return payload


class LLMResponse(BaseModel):
    """单次 LLM 流式调用的完整聚合结果。"""

    content: str = ""
    reasoning_content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    finish_reason: str = ""
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str = ""
    ttft_ms: float = 0.0     # Time To First Token (毫秒)
    latency_ms: float = 0.0  # 端到端耗时 (毫秒)


class AgentEvent(BaseModel):
    """引擎发射的单条事件。"""

    type: EventType
    round_index: int = 0
    data: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class AgentStep(BaseModel):
    """ReAct 单轮（Round）的结构化轨迹记录，既用于落库重放，也用于轨迹级 Eval。"""

    round_index: int
    thought: str = ""
    preamble: str = ""  # 工具调用前模型输出的过渡性正文
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_results: list[ToolResult] = Field(default_factory=list)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    ttft_ms: float = 0.0
    latency_ms: float = 0.0
    finish_reason: str = ""


class AgentState(BaseModel):
    """单次 Agent.execute() 期间的内存运行态（跨轮无状态，每轮新建）。"""

    session_id: str
    request_id: str
    query: str
    current_round: int = 0
    is_complete: bool = False
    final_answer: str = ""
    truncated: bool = False
    steps: list[AgentStep] = Field(default_factory=list)
    total_usage: TokenUsage = Field(default_factory=TokenUsage)
    # 引文溯源映射：短句柄（cN / dN）-> 可点击弹窗所需的文档/分块结构化元数据。
    citation_map: dict[str, dict[str, Any]] = Field(default_factory=dict)

    def has_tool_results(self) -> bool:
        """判断是否已经获取过有效工具结果（决定异常时能否走优雅降级合成）。"""
        return any(len(step.tool_results) > 0 for step in self.steps)
