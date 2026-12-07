"""异步流式 LLM 客户端（适配硅基流动 OpenAI 兼容协议）。

核心工程设计（借鉴 WeKnora `internal/agent/think.go` 并针对 Python 异步生态重构）：
1. 强弱模型异构路由：调用方只需传 `ModelTier.STRONG` 或 `ModelTier.FAST`，由客户端映射具体模型。
2. 停顿超时（Stall Timeout）而非总时长超时：对每个流式 chunk 单独计时，连续 N 秒无输出才中断，
   既能快速捕获僵死连接，又不会误杀长思考链或长代码输出。
3. 双通道思考分离：同时支持 API 原生 `reasoning_content` 字段，以及部分模型内嵌在正文的
   `<think>...</think>` 标签（通过状态机流式切分，不把思考标签泄漏到最终正文）。
4. 瞬时错误指数退避重试：仅在尚未向下游吐出流式增量前重试 429/5xx/超时，保证事件流不重复、不撕裂。
5. 完整遥测指标：自动采集 TTFT、总耗时与含 `cached_tokens` 在内的精准 TokenUsage。
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI, RateLimitError

from veriloop.config.settings import Settings
from veriloop.core.types import LLMResponse, Message, ModelTier, TokenUsage, ToolCall

DeltaCallback = Callable[[str], Awaitable[None]]

_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"


class ThinkTagSplitter:
    """流式 `<think>...</think>` 状态机切分器。

    为什么要做缓冲尾缀？
    因为流式 token 可能把 `<think>` 拆成 `<thi` 和 `nk>` 两个 chunk；
    如果直接输出，标签就会漏进正文。保留最多 `len(tag) - 1` 字符作为待定缓冲区，
    即可在流式场景下精确分离思考与正文。
    """

    def __init__(self) -> None:
        self._in_think = False
        self._buffer = ""

    def feed(self, chunk: str) -> tuple[str, str]:
        """输入新文本块，返回 `(thought_delta, answer_delta)`。"""
        if not chunk:
            return "", ""

        self._buffer += chunk
        thought_parts: list[str] = []
        answer_parts: list[str] = []

        while self._buffer:
            if not self._in_think:
                idx = self._buffer.find(_THINK_OPEN)
                if idx != -1:
                    if idx > 0:
                        answer_parts.append(self._buffer[:idx])
                    self._buffer = self._buffer[idx + len(_THINK_OPEN) :]
                    self._in_think = True
                    continue

                # 保留可能匹配 `<think>` 前缀的尾部字符
                hold = _partial_tag_suffix_len(self._buffer, _THINK_OPEN)
                emit_len = len(self._buffer) - hold
                if emit_len > 0:
                    answer_parts.append(self._buffer[:emit_len])
                    self._buffer = self._buffer[emit_len:]
                break
            else:
                idx = self._buffer.find(_THINK_CLOSE)
                if idx != -1:
                    if idx > 0:
                        thought_parts.append(self._buffer[:idx])
                    self._buffer = self._buffer[idx + len(_THINK_CLOSE) :]
                    self._in_think = False
                    continue

                hold = _partial_tag_suffix_len(self._buffer, _THINK_CLOSE)
                emit_len = len(self._buffer) - hold
                if emit_len > 0:
                    thought_parts.append(self._buffer[:emit_len])
                    self._buffer = self._buffer[emit_len:]
                break

        return "".join(thought_parts), "".join(answer_parts)

    def flush(self) -> tuple[str, str]:
        """流结束时冲刷剩余缓冲。"""
        rem = self._buffer
        self._buffer = ""
        if not rem:
            return "", ""
        return (rem, "") if self._in_think else ("", rem)


def _partial_tag_suffix_len(text: str, tag: str) -> int:
    """计算 text 末尾最长有多少字符恰好是 tag 的真前缀。"""
    max_check = min(len(text), len(tag) - 1)
    for length in range(max_check, 0, -1):
        if text.endswith(tag[:length]):
            return length
    return 0


class LLMStallTimeoutError(TimeoutError):
    """流式响应连续超过阈值未收到任何新 chunk。"""


class LLMClient:
    """面向硅基流动（及任何 OpenAI 兼容服务）的异步流式 LLM 客户端。"""

    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None) -> None:
        self._settings = settings
        self._client = client or AsyncOpenAI(
            api_key=settings.siliconflow_api_key or "missing-api-key",
            base_url=settings.siliconflow_base_url,
            # 将底层 HTTP 重试交给本类统一控制（以便精确区分已吐出流和未吐出流）
            max_retries=0,
        )

    def resolve_model(self, tier: ModelTier, model_override: str | None = None) -> str:
        """按模型层级解析实际调用的模型 ID。"""
        if model_override:
            return model_override
        if tier == ModelTier.FAST:
            return self._settings.fast_model
        return self._settings.strong_model

    async def stream_chat(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.STRONG,
        model_override: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        temperature: float = 0.3,
        max_tokens: int | None = None,
        on_thought: DeltaCallback | None = None,
        on_answer: DeltaCallback | None = None,
    ) -> LLMResponse:
        """发起带停顿超时与瞬时错误重试的异步流式对话。"""
        model = self.resolve_model(tier, model_override)
        request_kwargs: dict[str, Any] = {
            "model": model,
            "messages": [m.to_openai_dict() for m in messages],
            "temperature": temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if max_tokens is not None:
            request_kwargs["max_tokens"] = max_tokens
        if tools:
            request_kwargs["tools"] = tools
            if tool_choice is not None:
                request_kwargs["tool_choice"] = tool_choice

        last_err: Exception | None = None
        for attempt in range(self._settings.llm_max_retries + 1):
            try:
                return await self._execute_stream_once(
                    request_kwargs=request_kwargs,
                    model=model,
                    on_thought=on_thought,
                    on_answer=on_answer,
                )
            except Exception as exc:
                last_err = exc
                # 注意：只有尚未向下游吐出可见输出、且属于瞬时错误时才重试
                can_retry = (
                    attempt < self._settings.llm_max_retries
                    and not getattr(exc, "_veriloop_emitted", False)
                    and _is_transient_error(exc)
                )
                if not can_retry:
                    raise
                backoff = float(2**attempt)  # 1s, 2s ...
                await asyncio.sleep(backoff)

        assert last_err is not None
        raise last_err

    async def _execute_stream_once(
        self,
        *,
        request_kwargs: dict[str, Any],
        model: str,
        on_thought: DeltaCallback | None,
        on_answer: DeltaCallback | None,
    ) -> LLMResponse:
        started = time.perf_counter()
        first_token_at: float | None = None
        emitted_any = False

        content_parts: list[str] = []
        thought_parts: list[str] = []
        tool_call_acc: dict[int, dict[str, str]] = {}
        finish_reason = ""
        usage = TokenUsage()
        splitter = ThinkTagSplitter()

        stall_timeout = self._settings.llm_stall_timeout_sec

        try:
            stream = await asyncio.wait_for(
                self._client.chat.completions.create(**request_kwargs),
                timeout=stall_timeout,
            )
        except TimeoutError as exc:
            raise LLMStallTimeoutError(
                f"LLM connection stalled after {stall_timeout}s before stream started"
            ) from exc

        stream_iter = stream.__aiter__()
        try:
            while True:
                try:
                    chunk = await asyncio.wait_for(
                        stream_iter.__anext__(),
                        timeout=stall_timeout,
                    )
                except StopAsyncIteration:
                    break
                except TimeoutError as exc:
                    err = LLMStallTimeoutError(
                        f"LLM stream stalled with no token for {stall_timeout}s"
                    )
                    setattr(err, "_veriloop_emitted", emitted_any)
                    raise err from exc

                # 1. 提取末尾 chunk 携带的 Usage（含 Prompt Cache 命中统计）
                if chunk.usage is not None:
                    usage = _extract_usage(chunk.usage)

                if not chunk.choices:
                    continue

                choice = chunk.choices[0]
                if choice.finish_reason:
                    finish_reason = choice.finish_reason

                delta = choice.delta
                if delta is None:
                    continue

                # 2. 原生 reasoning_content 通道（DeepSeek-R1 / Qwen Thinking 等）
                raw_reasoning = getattr(delta, "reasoning_content", None) or ""
                if raw_reasoning:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    thought_parts.append(raw_reasoning)
                    emitted_any = True
                    if on_thought:
                        await on_thought(raw_reasoning)

                # 3. 普通文本通道（兼容内嵌 <think> 标签切分）
                raw_content = delta.content or ""
                if raw_content:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    t_delta, a_delta = splitter.feed(raw_content)
                    if t_delta:
                        thought_parts.append(t_delta)
                        emitted_any = True
                        if on_thought:
                            await on_thought(t_delta)
                    if a_delta:
                        content_parts.append(a_delta)
                        emitted_any = True
                        if on_answer:
                            await on_answer(a_delta)

                # 4. 流式 Tool Calls 增量拼接（按 index 聚合）
                if delta.tool_calls:
                    if first_token_at is None:
                        first_token_at = time.perf_counter()
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        slot = tool_call_acc.setdefault(
                            idx, {"id": "", "name": "", "arguments": ""}
                        )
                        if tc_delta.id:
                            slot["id"] = tc_delta.id
                        if tc_delta.function:
                            if tc_delta.function.name:
                                slot["name"] += tc_delta.function.name
                            if tc_delta.function.arguments:
                                slot["arguments"] += tc_delta.function.arguments

            # 流结束后冲刷 ThinkTagSplitter 残留缓冲
            t_tail, a_tail = splitter.flush()
            if t_tail:
                thought_parts.append(t_tail)
                if on_thought:
                    await on_thought(t_tail)
            if a_tail:
                content_parts.append(a_tail)
                if on_answer:
                    await on_answer(a_tail)
        except Exception as exc:
            if not hasattr(exc, "_veriloop_emitted"):
                setattr(exc, "_veriloop_emitted", emitted_any)
            raise

        ended = time.perf_counter()
        ttft_ms = (first_token_at - started) * 1000.0 if first_token_at is not None else 0.0
        latency_ms = (ended - started) * 1000.0

        tool_calls = [
            ToolCall(
                id=slot["id"] or f"call_{idx}",
                name=slot["name"],
                arguments_raw=slot["arguments"],
            )
            for idx, slot in sorted(tool_call_acc.items())
            if slot["name"]
        ]

        return LLMResponse(
            content="".join(content_parts),
            reasoning_content="".join(thought_parts),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            model=model,
            ttft_ms=round(ttft_ms, 2),
            latency_ms=round(latency_ms, 2),
        )


def _extract_usage(raw_usage: Any) -> TokenUsage:
    """兼容 OpenAI / 硅基流动 / DeepSeek 的 usage 字段结构。"""
    cached = 0
    prompt_details = getattr(raw_usage, "prompt_tokens_details", None)
    if prompt_details is not None:
        cached = getattr(prompt_details, "cached_tokens", 0) or 0
    elif hasattr(raw_usage, "prompt_cache_hit_tokens"):
        cached = getattr(raw_usage, "prompt_cache_hit_tokens", 0) or 0

    return TokenUsage(
        prompt_tokens=getattr(raw_usage, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(raw_usage, "completion_tokens", 0) or 0,
        total_tokens=getattr(raw_usage, "total_tokens", 0) or 0,
        cached_tokens=cached,
    )


def _is_transient_error(exc: Exception) -> bool:
    """判断异常是否属于可重试的瞬时故障（429 / 5xx / 网络抖动 / 停顿超时）。"""
    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError, LLMStallTimeoutError)):
        return True
    if isinstance(exc, APIStatusError) and exc.status_code in {408, 429, 500, 502, 503, 504}:
        return True
    return False
