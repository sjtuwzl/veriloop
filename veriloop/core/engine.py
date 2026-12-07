"""无状态 ReAct 主循环引擎（AgentEngine）。

核心工程设计（借鉴 WeKnora `internal/agent/engine.go` / `think.go` / `observe.go` / `finalize.go` / `steer.go`）：
1. 跨轮无状态（Stateless across turns）：引擎不维护跨轮缓存，每轮由调用方传入 history 重建上下文，
   天然支持对话分叉、回滚与多副本部署。
2. 四阶段闭环：Think（流式思考）→ Analyze（停止与异常判定）→ Act（并发/屏障执行）→ Observe（结果入上下文）。
3. 生产级韧性保护：
   - 消息清洗（sanitize_messages）：修复孤儿 tool 结果与连续同角色消息，避免严格 API 报 400；
   - 空回复 Nudge 重试（不消耗迭代轮次，最多 2 次）；
   - 死循环/重复响应检测（连续 2 轮输出相同内容且无工具调用则强制收敛）；
   - 输出截断识别（finish_reason == length，标注 truncated）；
   - 达到最大迭代或 LLM 失败但已有工具结果时，走无工具的抢救性优雅降级合成（finalize）。
4. 运行中纠偏（Mid-run Steer）：支持用户在 Agent 推理中途注入新要求，在轮次边界或即将收尾时无缝吸收。
5. Prompt Cache 友好：System Prompt 固定在 index=0 永不改动，所有临时提醒（Nudge/收尾）均追加在消息尾部。
6. 预留零侵入扩展位：context_preparer（Step 5/6 句柄与上下文压缩）与 verifier（Step 8 反思校验）。
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any

from veriloop.config.settings import Settings
from veriloop.core.llm import LLMClient
from veriloop.core.types import (
    AgentEvent,
    AgentState,
    AgentStep,
    EventType,
    LLMResponse,
    Message,
    ModelTier,
    Role,
    ToolResult,
)
from veriloop.tools.base import ToolExecutionContext
from veriloop.tools.registry import ToolRegistry

EventCallback = Callable[[AgentEvent], Awaitable[None]]
# Step 5/6 扩展钩子：每次 Think 前整理上下文（如短句柄编码、Token 估算与断点压缩）
ContextPreparer = Callable[[list[Message], AgentState], Awaitable[list[Message]]]
# Step 8 扩展钩子：自然收尾前校验答案（返回 None 表示通过；返回修正指令字符串表示需反思重写）
AnswerVerifier = Callable[[str, AgentState, list[Message]], Awaitable[str | None]]

DEFAULT_SYSTEM_PROMPT = """你是 VeriLoop，一个面向技术文档、论文研读与代码实验的严谨研究型 AI 助手。

工作原则：
1. 遇到需要查证资料、读取文档或执行计算的问题时，优先调用可用工具获取一手证据，不要凭记忆编造事实或引用。
2. 工具调用失败时，认真分析错误信息并调整参数或更换策略。
3. 回答应当结构清晰、结论有据可查；若现有工具和资料无法确定答案，请如实说明边界，不要猜测。
"""

_NATURAL_STOP_REASONS = frozenset({"stop", "end_turn", "stop_sequence", ""})
_TRUNCATED_REASONS = frozenset({"length", "max_tokens", "max_output_tokens"})

_MAX_EMPTY_RETRIES = 2
_MAX_REPEATED_ROUNDS = 2
_MAX_CONSECUTIVE_LENGTH_ROUNDS = 3
_MAX_STEER_OVERRUNS = 1
_MAX_VERIFIER_REVISIONS = 1

_EMPTY_NUDGE_PROMPT = "Please provide your complete answer now as plain text."
_EMPTY_FALLBACK_ANSWER = "抱歉，模型未能生成有效回复，请稍后重试或尝试换一种方式提问。"
_CONTENT_FILTER_FALLBACK = "由于内容安全策略限制，当前回复已被过滤。"
_LENGTH_FALLBACK_ANSWER = "生成内容多次触及单次输出长度上限，未能完整结束，请尝试缩小问题范围。"
_FINALIZE_PROMPT = (
    "你已达到最大工具调用轮次或需要立即收尾。请不再调用任何工具，"
    "仅基于目前已经获取到的全部证据，直接给出一份清晰、准确、诚实的最终回答。"
    "如果仍有信息缺失，请明确指出。"
)


class _IterOutcome(StrEnum):
    CONTINUE = "continue"  # 原地重试（如空回复 nudge / verifier 返工），不消耗主轮次计数
    NEXT = "next"          # 正常完成一轮 Act+Observe，进入下一轮
    BREAK = "break"        # 结束主循环


class AgentEngine:
    """无状态 ReAct 核心引擎。"""

    def __init__(
        self,
        *,
        settings: Settings,
        llm_client: LLMClient,
        tool_registry: ToolRegistry,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        context_preparer: ContextPreparer | None = None,
        verifier: AnswerVerifier | None = None,
    ) -> None:
        self._settings = settings
        self._llm = llm_client
        self._tools = tool_registry
        self._system_prompt = system_prompt
        self._context_preparer = context_preparer
        self._verifier = verifier

    async def execute(
        self,
        query: str,
        *,
        history: list[Message] | None = None,
        session_id: str = "default",
        request_id: str | None = None,
        workspace_dir: str = "",
        on_event: EventCallback | None = None,
        steer_queue: asyncio.Queue[str] | None = None,
        tier: ModelTier = ModelTier.STRONG,
    ) -> AgentState:
        """执行单次用户提问的完整 ReAct 闭环，返回包含全轨迹的 AgentState。"""
        req_id = request_id or uuid.uuid4().hex[:12]
        state = AgentState(
            session_id=session_id,
            request_id=req_id,
            query=query,
        )
        tool_ctx = ToolExecutionContext(
            session_id=session_id,
            request_id=req_id,
            workspace_dir=workspace_dir,
        )

        # 构建本轮初始上下文：固定 System Prompt（稳住 Prompt Cache）+ 历史 + 当前问题
        messages: list[Message] = [Message(role=Role.SYSTEM, content=self._system_prompt)]
        if history:
            messages.extend(history)
        messages.append(Message(role=Role.USER, content=query))

        openai_tools = self._tools.get_openai_tools() or None

        # 运行期局部保护计数器（严格限定在单次 execute 内，不跨轮泄漏）
        empty_retries = 0
        repeated_rounds = 0
        last_plain_text: str | None = None
        consecutive_length_rounds = 0
        steer_overruns = 0
        verifier_revisions = 0

        try:
            max_iters = self._settings.max_iterations
            while state.current_round < max_iters or (
                steer_overruns < _MAX_STEER_OVERRUNS and _has_pending_steer(steer_queue)
            ):
                # 若因中途 Steer 突破了上限，记录一次加时
                if state.current_round >= max_iters:
                    steer_overruns += 1

                # 轮次开始前排空用户中途追加的 Steer 消息
                _drain_steer_messages(steer_queue, messages)

                # Step 5/6 上下文工程钩子（句柄编码 / 自校准估算 / 断点压缩）
                if self._context_preparer is not None:
                    messages = await self._context_preparer(messages, state)

                # ---------- Phase 1: THINK ----------
                llm_messages = sanitize_messages(messages)
                try:
                    resp = await self._think(
                        llm_messages=llm_messages,
                        openai_tools=openai_tools,
                        tier=tier,
                        round_index=state.current_round,
                        on_event=on_event,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # 优雅降级：LLM 不可恢复失败，但此前已拿到工具结果 → 尝试抢救合成
                    if state.has_tool_results():
                        await self._finalize_answer(
                            messages=messages,
                            state=state,
                            tier=tier,
                            on_event=on_event,
                            reason="llm_error_salvage",
                        )
                        break
                    await _emit(
                        on_event,
                        AgentEvent(
                            type=EventType.ERROR,
                            round_index=state.current_round,
                            data={"error": str(exc)},
                        ),
                    )
                    raise

                state.total_usage = state.total_usage + resp.usage

                # ---------- 卡死/重复响应检测 ----------
                if not resp.tool_calls:
                    normalized = resp.content.strip()
                    if last_plain_text is not None and normalized == last_plain_text:
                        repeated_rounds += 1
                    else:
                        repeated_rounds = 1
                        last_plain_text = normalized

                    if repeated_rounds >= _MAX_REPEATED_ROUNDS:
                        state.final_answer = normalized or _EMPTY_FALLBACK_ANSWER
                        state.is_complete = True
                        state.steps.append(_build_step(state.current_round, resp))
                        break
                else:
                    repeated_rounds = 0
                    last_plain_text = None

                # ---------- Phase 2: ANALYZE ----------
                outcome, empty_retries, consecutive_length_rounds, verifier_revisions = (
                    await self._analyze(
                        resp=resp,
                        messages=messages,
                        state=state,
                        steer_queue=steer_queue,
                        on_event=on_event,
                        empty_retries=empty_retries,
                        consecutive_length_rounds=consecutive_length_rounds,
                        verifier_revisions=verifier_revisions,
                    )
                )

                if outcome == _IterOutcome.BREAK:
                    break
                if outcome == _IterOutcome.CONTINUE:
                    continue

                # ---------- Phase 3: ACT ----------
                tool_results = await self._act(
                    resp=resp,
                    tool_ctx=tool_ctx,
                    round_index=state.current_round,
                    on_event=on_event,
                )

                # ---------- Phase 4: OBSERVE ----------
                self._observe(
                    resp=resp,
                    tool_results=tool_results,
                    messages=messages,
                    state=state,
                )
                state.current_round += 1

            # 达到最大轮次仍未自然完成 → 禁用工具，基于已有证据兜底合成最终答案
            if not state.is_complete:
                await self._finalize_answer(
                    messages=messages,
                    state=state,
                    tier=tier,
                    on_event=on_event,
                    reason="max_iterations",
                )
        finally:
            # 无论正常结束、报错还是取消，均清理工具资源并保证发射恰好一次 COMPLETE 事件
            await self._tools.cleanup_all(tool_ctx)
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

    async def _think(
        self,
        *,
        llm_messages: list[Message],
        openai_tools: list[dict[str, Any]] | None,
        tier: ModelTier,
        round_index: int,
        on_event: EventCallback | None,
    ) -> LLMResponse:
        async def _on_thought(delta: str) -> None:
            await _emit(
                on_event,
                AgentEvent(
                    type=EventType.THOUGHT_DELTA,
                    round_index=round_index,
                    data={"delta": delta},
                ),
            )

        async def _on_answer(delta: str) -> None:
            await _emit(
                on_event,
                AgentEvent(
                    type=EventType.ANSWER_DELTA,
                    round_index=round_index,
                    data={"delta": delta},
                ),
            )

        return await self._llm.stream_chat(
            llm_messages,
            tier=tier,
            tools=openai_tools,
            on_thought=_on_thought,
            on_answer=_on_answer,
        )

    async def _analyze(
        self,
        *,
        resp: LLMResponse,
        messages: list[Message],
        state: AgentState,
        steer_queue: asyncio.Queue[str] | None,
        on_event: EventCallback | None,
        empty_retries: int,
        consecutive_length_rounds: int,
        verifier_revisions: int,
    ) -> tuple[_IterOutcome, int, int, int]:
        """判定本轮 LLM 响应的下一步走向：继续调工具、重试、返工，还是结束。"""
        # 情况 1：模型发起了工具调用 → 进入 Act
        if resp.tool_calls:
            if resp.finish_reason in _TRUNCATED_REASONS:
                consecutive_length_rounds += 1
                if consecutive_length_rounds >= _MAX_CONSECUTIVE_LENGTH_ROUNDS:
                    state.final_answer = resp.content.strip() or _LENGTH_FALLBACK_ANSWER
                    state.truncated = True
                    state.is_complete = True
                    state.steps.append(_build_step(state.current_round, resp))
                    return _IterOutcome.BREAK, empty_retries, consecutive_length_rounds, verifier_revisions
            else:
                consecutive_length_rounds = 0
            return _IterOutcome.NEXT, empty_retries, consecutive_length_rounds, verifier_revisions

        # 情况 2：内容被安全策略过滤
        if resp.finish_reason == "content_filter":
            state.final_answer = resp.content.strip() or _CONTENT_FILTER_FALLBACK
            state.is_complete = True
            state.steps.append(_build_step(state.current_round, resp))
            return _IterOutcome.BREAK, empty_retries, consecutive_length_rounds, verifier_revisions

        # 情况 3：触发单次输出上限截断
        if resp.finish_reason in _TRUNCATED_REASONS:
            consecutive_length_rounds += 1
            if resp.content.strip():
                state.final_answer = resp.content.strip()
                state.truncated = True
                state.is_complete = True
                state.steps.append(_build_step(state.current_round, resp))
                return _IterOutcome.BREAK, empty_retries, consecutive_length_rounds, verifier_revisions
            if consecutive_length_rounds >= _MAX_CONSECUTIVE_LENGTH_ROUNDS:
                state.final_answer = _LENGTH_FALLBACK_ANSWER
                state.truncated = True
                state.is_complete = True
                state.steps.append(_build_step(state.current_round, resp))
                return _IterOutcome.BREAK, empty_retries, consecutive_length_rounds, verifier_revisions
            # 思考耗尽了输出上限导致正文为空：按空回复 Nudge 重试
            messages.append(Message(role=Role.USER, content=_EMPTY_NUDGE_PROMPT, is_transient=True))
            return _IterOutcome.CONTINUE, empty_retries + 1, consecutive_length_rounds, verifier_revisions

        # 情况 4：自然停止（stop / end_turn / stop_sequence）
        if resp.finish_reason in _NATURAL_STOP_REASONS:
            answer = resp.content.strip()
            if not answer:
                if empty_retries < _MAX_EMPTY_RETRIES:
                    messages.append(
                        Message(role=Role.USER, content=_EMPTY_NUDGE_PROMPT, is_transient=True)
                    )
                    return _IterOutcome.CONTINUE, empty_retries + 1, 0, verifier_revisions
                state.final_answer = _EMPTY_FALLBACK_ANSWER
                state.is_complete = True
                state.steps.append(_build_step(state.current_round, resp))
                return _IterOutcome.BREAK, empty_retries, 0, verifier_revisions

            # 收尾前再次检查是否有用户中途 Steer 追加指令
            if _has_pending_steer(steer_queue):
                messages.append(Message(role=Role.ASSISTANT, content=answer))
                state.steps.append(_build_step(state.current_round, resp))
                _drain_steer_messages(steer_queue, messages)
                return _IterOutcome.CONTINUE, empty_retries, 0, verifier_revisions

            # Step 8 反思核验钩子（Verifier）：检查引用忠实度或逻辑漏洞，最多触发 1 次定向返工
            if self._verifier is not None and verifier_revisions < _MAX_VERIFIER_REVISIONS:
                feedback = await self._verifier(answer, state, messages)
                await _emit(
                    on_event,
                    AgentEvent(
                        type=EventType.VERIFY_RESULT,
                        round_index=state.current_round,
                        data={"passed": feedback is None, "feedback": feedback or ""},
                    ),
                )
                if feedback:
                    messages.append(Message(role=Role.ASSISTANT, content=answer))
                    messages.append(
                        Message(
                            role=Role.USER,
                            content=f"[Verification Feedback]\n{feedback}\n请修正上述问题并重新输出完整回答。",
                            is_transient=True,
                        )
                    )
                    state.steps.append(_build_step(state.current_round, resp))
                    return _IterOutcome.CONTINUE, empty_retries, 0, verifier_revisions + 1

            state.final_answer = answer
            state.is_complete = True
            state.steps.append(_build_step(state.current_round, resp))
            return _IterOutcome.BREAK, empty_retries, 0, verifier_revisions

        # 兜底：遇到未预期 finish_reason 时直接交付正文（若有）或报错终止
        state.final_answer = resp.content.strip() or _EMPTY_FALLBACK_ANSWER
        state.is_complete = True
        state.steps.append(_build_step(state.current_round, resp))
        return _IterOutcome.BREAK, empty_retries, 0, verifier_revisions

    async def _act(
        self,
        *,
        resp: LLMResponse,
        tool_ctx: ToolExecutionContext,
        round_index: int,
        on_event: EventCallback | None,
    ) -> list[ToolResult]:
        for tc in resp.tool_calls:
            await _emit(
                on_event,
                AgentEvent(
                    type=EventType.TOOL_CALL_START,
                    round_index=round_index,
                    data={
                        "tool_call_id": tc.id,
                        "tool_name": tc.name,
                        "arguments_raw": tc.arguments_raw,
                    },
                ),
            )

        results = await self._tools.execute_batch(resp.tool_calls, tool_ctx)

        for res in results:
            await _emit(
                on_event,
                AgentEvent(
                    type=EventType.TOOL_RESULT,
                    round_index=round_index,
                    data={
                        "tool_call_id": res.tool_call_id,
                        "tool_name": res.tool_name,
                        "success": res.success,
                        "truncated": res.truncated,
                        "duration_ms": res.duration_ms,
                        "error": res.error,
                        "output_preview": res.output[:300],
                    },
                ),
            )
        return results

    def _observe(
        self,
        *,
        resp: LLMResponse,
        tool_results: list[ToolResult],
        messages: list[Message],
        state: AgentState,
    ) -> None:
        """按 OpenAI 协议把 assistant(tool_calls) 与逐条 tool 结果写回本轮上下文。"""
        messages.append(
            Message(
                role=Role.ASSISTANT,
                content=resp.content,
                reasoning_content=resp.reasoning_content,
                tool_calls=resp.tool_calls,
            )
        )
        for res in tool_results:
            messages.append(
                Message(
                    role=Role.TOOL,
                    tool_call_id=res.tool_call_id,
                    name=res.tool_name,
                    content=res.output,
                )
            )
        state.steps.append(_build_step(state.current_round, resp, tool_results=tool_results))

    async def _finalize_answer(
        self,
        *,
        messages: list[Message],
        state: AgentState,
        tier: ModelTier,
        on_event: EventCallback | None,
        reason: str,
    ) -> None:
        """无工具兜底收尾：在达到最大迭代或异常降级时，基于既有证据合成最终答案。"""
        synth_messages = sanitize_messages(
            messages + [Message(role=Role.USER, content=_FINALIZE_PROMPT, is_transient=True)]
        )
        try:
            resp = await self._think(
                llm_messages=synth_messages,
                openai_tools=None,  # 关键：禁用一切工具，逼迫模型直接收敛输出
                tier=tier,
                round_index=state.current_round,
                on_event=on_event,
            )
            state.total_usage = state.total_usage + resp.usage
            state.final_answer = resp.content.strip() or _EMPTY_FALLBACK_ANSWER
            state.is_complete = True
            state.steps.append(
                _build_step(state.current_round, resp, finish_override=f"finalize:{reason}")
            )
        except Exception:
            # 连抢救合成都失败时，给出明确降级说明而不是丢掉之前已经记录的 steps
            state.final_answer = (
                "已执行多步检索/工具调用，但在最终汇总阶段发生模型调用异常，请稍后重试。"
            )
            state.is_complete = True


def sanitize_messages(messages: list[Message]) -> list[Message]:
    """发往 LLM 前的消息序列清洗器（借鉴 WeKnora `SanitizeMessages`）。

    修复两类最容易导致 DeepSeek / Qwen / OpenAI API 直接 400 的协议违规：
    1. 孤儿 tool 消息（前面没有对应的 assistant tool_calls）；
    2. 连续的同角色 user 消息（如 Steer 注入或 Nudge 重试紧跟在上一条 user 后面）自动合并。
    """
    cleaned: list[Message] = []
    valid_tool_call_ids: set[str] = set()

    for msg in messages:
        if msg.role == Role.ASSISTANT and msg.tool_calls:
            valid_tool_call_ids = {tc.id for tc in msg.tool_calls}
            cleaned.append(msg)
            continue

        if msg.role == Role.TOOL:
            if msg.tool_call_id and msg.tool_call_id in valid_tool_call_ids:
                cleaned.append(msg)
            continue

        # 非 tool 消息出现后，清空上一组 tool_call_ids 作用域
        valid_tool_call_ids = set()

        # 合并连续的 USER 消息，防止部分严格模型拒绝连续 user role
        if msg.role == Role.USER and cleaned and cleaned[-1].role == Role.USER:
            merged_content = f"{cleaned[-1].content}\n\n{msg.content}".strip()
            cleaned[-1] = cleaned[-1].model_copy(update={"content": merged_content})
            continue

        cleaned.append(msg)

    return cleaned


def _build_step(
    round_index: int,
    resp: LLMResponse,
    *,
    tool_results: list[ToolResult] | None = None,
    finish_override: str | None = None,
) -> AgentStep:
    return AgentStep(
        round_index=round_index,
        thought=resp.reasoning_content,
        preamble=resp.content if resp.tool_calls else "",
        tool_calls=list(resp.tool_calls),
        tool_results=list(tool_results or []),
        usage=resp.usage,
        ttft_ms=resp.ttft_ms,
        latency_ms=resp.latency_ms,
        finish_reason=finish_override or resp.finish_reason,
    )


def _has_pending_steer(steer_queue: asyncio.Queue[str] | None) -> bool:
    return steer_queue is not None and not steer_queue.empty()


def _drain_steer_messages(
    steer_queue: asyncio.Queue[str] | None,
    messages: list[Message],
) -> int:
    """一次性取出队列中所有用户中途追加的 Steer 消息，追加到当前上下文末尾。"""
    if steer_queue is None:
        return 0
    count = 0
    while not steer_queue.empty():
        try:
            text = steer_queue.get_nowait().strip()
        except asyncio.QueueEmpty:
            break
        if text:
            messages.append(Message(role=Role.USER, content=f"[用户中途补充要求]\n{text}"))
            count += 1
    return count


async def _emit(callback: EventCallback | None, event: AgentEvent) -> None:
    if callback is not None:
        await callback(event)
