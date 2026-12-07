"""工具注册表与调度管线（ToolRegistry）。

核心工程设计（借鉴 WeKnora `internal/agent/tools/registry.go`、`act.go`、`truncate.go`）：
1. First-Wins 防劫持注册：同名工具拒绝覆盖，防止外部 MCP/插件工具覆盖内置核心工具。
2. 字典序稳定导出：get_openai_tools() 按工具名排序，确保跨轮次 tools 载荷字节级一致，
   最大化供应商 Prompt Cache 命中率。
3. 韧性参数解析管线：JSON 容错修复（去 markdown 围栏、尾逗号、未闭合括号）
   → LLM 常见类型纠偏（"true" -> True, "10" -> 10, JSON 字符串转 list/dict）
   → Pydantic Schema 校验；失败时返回带纠错引导的 ToolResult，让模型自愈而非整轮崩溃。
4. 只读并发 + 写操作屏障调度（execute_batch）：
   连续的只读工具用 asyncio.gather 并发执行（best-effort，单个失败不取消兄弟调用）；
   遇到非只读/有副作用工具时作为屏障（Barrier）单独串行执行，最终严格按原始顺序返回结果。
5. 头 70% + 尾 30% 智能截断：兼顾开头的结构/背景与末尾的报错/总结，防止超长输出撑爆窗口。
6. 预留 pre_execute_hook 扩展点：供 Step 9 零侵入挂载 Policy / HITL / Fail-Closed 审校。
"""

from __future__ import annotations

import asyncio
import json
import re
import time
import types
from collections.abc import Awaitable, Callable
from typing import Any, Union, get_args, get_origin

from pydantic import BaseModel, ValidationError

from veriloop.core.types import ToolCall, ToolResult
from veriloop.tools.base import BaseTool, ToolExecutionContext

# 预执行拦截钩子签名：返回 None 表示放行；返回 ToolResult 表示拦截/拒绝并直接返回该结果
PreExecuteHook = Callable[
    [BaseTool, BaseModel, ToolCall, ToolExecutionContext],
    Awaitable[ToolResult | None],
]

_SELF_HEAL_HINT = "\n[Analyze the error above and try a different approach.]"
_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


class ToolRegistrationError(ValueError):
    """工具注册冲突或定义非法。"""


class ToolRegistry:
    """统一管理所有可用工具的注册、导出、校验、并发调度与资源清理。"""

    def __init__(self, pre_execute_hook: PreExecuteHook | None = None) -> None:
        self._tools: dict[str, BaseTool] = {}
        self._pre_execute_hook = pre_execute_hook

    def set_pre_execute_hook(self, hook: PreExecuteHook | None) -> None:
        """动态挂载/替换预执行安全治理钩子（Policy / HITL / Guardrail）。"""
        self._pre_execute_hook = hook

    def register(self, tool: BaseTool, *, ignore_duplicate: bool = False) -> bool:
        """注册工具（严格采用 First-Wins 策略，防止外部工具同名劫持内置工具）。"""
        if not tool.name or not tool.name.strip():
            raise ToolRegistrationError("Tool name cannot be empty")
        if tool.name in self._tools:
            if ignore_duplicate:
                return False
            raise ToolRegistrationError(
                f"Tool '{tool.name}' is already registered (first-wins policy rejects override)"
            )
        self._tools[tool.name] = tool
        return True

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def list_names(self) -> list[str]:
        return sorted(self._tools.keys())

    def get_openai_tools(self) -> list[dict[str, Any]]:
        """按工具名升序导出 Function Calling 定义，保证 Prompt Cache 前缀稳定。"""
        return [self._tools[name].to_openai_tool_def() for name in sorted(self._tools.keys())]

    async def execute_batch(
        self,
        tool_calls: list[ToolCall],
        ctx: ToolExecutionContext,
    ) -> list[ToolResult]:
        """按「只读并发波次 + 副作用屏障」调度整批工具调用，严格保持原始返回顺序。

        示例：若模型一轮依次发起 [search_1(读), search_2(读), write_file(写), read_doc(读)]
        调度计划为：
        - Wave 1 (并发): search_1, search_2
        - Barrier (串行): write_file
        - Wave 2 (并发): read_doc
        """
        if not tool_calls:
            return []

        results: list[ToolResult | None] = [None] * len(tool_calls)
        concurrent_batch: list[tuple[int, ToolCall]] = []

        async def _flush_concurrent() -> None:
            if not concurrent_batch:
                return
            batch_items = list(concurrent_batch)
            concurrent_batch.clear()
            # _execute_single 内部捕获所有异常转为 ToolResult，确保单个失败不影响兄弟任务
            batch_results = await asyncio.gather(
                *(self._execute_single(tc, ctx) for _, tc in batch_items)
            )
            for (orig_idx, _), res in zip(batch_items, batch_results, strict=True):
                results[orig_idx] = res

        for idx, tc in enumerate(tool_calls):
            tool = self._tools.get(tc.name)
            if tool is not None and tool.can_run_concurrently:
                concurrent_batch.append((idx, tc))
            else:
                # 遇到屏障（写工具 / 高风险工具 / 未知工具）：先排空前面的并发波次，再单独串行执行
                await _flush_concurrent()
                results[idx] = await self._execute_single(tc, ctx)

        await _flush_concurrent()
        return [r for r in results if r is not None]

    async def _execute_single(
        self,
        tool_call: ToolCall,
        ctx: ToolExecutionContext,
    ) -> ToolResult:
        started = time.perf_counter()
        tool = self._tools.get(tool_call.name)
        if tool is None:
            available = ", ".join(self.list_names()) or "(none)"
            err_msg = f"Unknown tool '{tool_call.name}'. Available tools: {available}.{_SELF_HEAL_HINT}"
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                success=False,
                output=err_msg,
                error=f"Unknown tool '{tool_call.name}'",
            )

        # 1. JSON 解析与容错修复
        raw_dict, parse_err = _parse_arguments_dict(tool_call)
        if parse_err is not None or raw_dict is None:
            err_msg = f"Invalid JSON arguments for tool '{tool.name}': {parse_err}{_SELF_HEAL_HINT}"
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool.name,
                success=False,
                output=err_msg,
                error=parse_err,
            )

        # 2. LLM 常见类型偏差纠偏 + Pydantic Schema 强校验
        coerced = _coerce_args_for_model(raw_dict, tool.args_schema)
        try:
            validated_args = tool.args_schema.model_validate(coerced)
        except ValidationError as exc:
            brief = _format_validation_error(exc)
            err_msg = f"Parameter validation failed for tool '{tool.name}': {brief}{_SELF_HEAL_HINT}"
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool.name,
                success=False,
                output=err_msg,
                error=brief,
            )

        # 回填已校验参数字典，方便上层 Trace 记录干净参数
        tool_call.arguments = validated_args.model_dump()

        # 3. 预执行安全治理钩子（Step 9 接入 Policy / HITL / Fail-Closed Guardrail）
        if self._pre_execute_hook is not None:
            blocked = await self._pre_execute_hook(tool, validated_args, tool_call, ctx)
            if blocked is not None:
                return blocked

        # 4. 带独立超时执行工具本体
        try:
            raw_result = await asyncio.wait_for(
                tool.execute(validated_args, ctx),
                timeout=tool.timeout_sec,
            )
        except TimeoutError:
            elapsed = (time.perf_counter() - started) * 1000.0
            err_msg = f"Tool '{tool.name}' timed out after {tool.timeout_sec}s.{_SELF_HEAL_HINT}"
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool.name,
                success=False,
                output=err_msg,
                error=f"timeout after {tool.timeout_sec}s",
                duration_ms=round(elapsed, 2),
            )
        except Exception as exc:
            elapsed = (time.perf_counter() - started) * 1000.0
            err_msg = f"Tool '{tool.name}' execution failed: {exc}{_SELF_HEAL_HINT}"
            return ToolResult(
                tool_call_id=tool_call.id,
                tool_name=tool.name,
                success=False,
                output=err_msg,
                error=str(exc),
                duration_ms=round(elapsed, 2),
            )

        # 5. 解包输出 + 头 70% / 尾 30% 智能截断
        if isinstance(raw_result, tuple):
            raw_text, metadata = raw_result
        else:
            raw_text, metadata = raw_result, {}

        output_text, truncated = truncate_output(raw_text, max_chars=tool.max_output_chars)
        elapsed = (time.perf_counter() - started) * 1000.0

        return ToolResult(
            tool_call_id=tool_call.id,
            tool_name=tool.name,
            success=True,
            output=output_text,
            truncated=truncated,
            duration_ms=round(elapsed, 2),
            metadata=metadata,
        )

    async def cleanup_all(self, ctx: ToolExecutionContext) -> None:
        """在 ReAct 主循环退出时统一释放所有工具持有的临时资源。"""
        for tool in self._tools.values():
            try:
                await tool.cleanup(ctx)
            except Exception:
                # 清理阶段采用 best-effort，不覆盖主流程结果或异常
                continue


def truncate_output(text: str, max_chars: int = 24_000) -> tuple[str, bool]:
    """头 70% + 尾 30% 截断策略。

    为什么不是简单切前 N 个字符？
    在代码运行日志、终端报错和长检索输出中，开头包含上下文/表头，而末尾往往包含真正的
    异常栈（Traceback）或最终汇总；保留 70% 头部 + 30% 尾部能最大程度保留有效信息。
    """
    if max_chars <= 0 or len(text) <= max_chars:
        return text, False

    head_len = int(max_chars * 0.7)
    tail_len = max_chars - head_len
    omitted = len(text) - max_chars
    marker = (
        f"\n\n... [output truncated: omitted {omitted} chars, "
        f"kept first {head_len} and last {tail_len} chars] ...\n\n"
    )
    return text[:head_len] + marker + (text[-tail_len:] if tail_len > 0 else ""), True


def repair_json_str(raw: str) -> str:
    """针对 LLM 常见 JSON 畸形输出做轻量确定性修复。

    覆盖高频错误：
    1. 包裹了 ```json ... ``` Markdown 代码块
    2. 末尾多写了尾逗号（{"a": 1,}）
    3. 因输出截断导致缺少闭合的 `}` 或 `]`
    """
    s = raw.strip()
    if not s:
        return "{}"

    # 1. 剥离 Markdown 代码围栏
    fence_match = _CODE_FENCE_RE.match(s)
    if fence_match:
        s = fence_match.group(1).strip()

    # 2. 移除对象/数组闭合前的非法尾逗号
    s = _TRAILING_COMMA_RE.sub(r"\1", s)

    # 3. 补全因截断缺失的闭合括号（基于简单引号感知栈）
    stack: list[str] = []
    in_string = False
    escape = False
    for ch in s:
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            stack.append("}")
        elif ch == "[":
            stack.append("]")
        elif ch in ("}", "]") and stack and stack[-1] == ch:
            stack.pop()

    if in_string:
        s += '"'
    if stack:
        s += "".join(reversed(stack))

    # 补全后再次清理可能暴露出的尾逗号
    return _TRAILING_COMMA_RE.sub(r"\1", s)


def _parse_arguments_dict(tool_call: ToolCall) -> tuple[dict[str, Any] | None, str | None]:
    """解析工具参数，优先直接 JSON 解析，失败后尝试 repair_json_str 修复再解析。"""
    if tool_call.arguments is not None:
        return tool_call.arguments, None

    raw = (tool_call.arguments_raw or "").strip()
    if not raw:
        return {}, None

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as first_err:
        repaired = repair_json_str(raw)
        try:
            parsed = json.loads(repaired)
        except json.JSONDecodeError:
            return None, f"{first_err.msg} at pos {first_err.pos}"

    if not isinstance(parsed, dict):
        return None, f"expected JSON object, got {type(parsed).__name__}"
    return parsed, None


def _coerce_args_for_model(raw: dict[str, Any], model_cls: type[BaseModel]) -> dict[str, Any]:
    """对 LLM 常见的弱类型偏差做温和纠偏（例如把数组写成 JSON 字符串 `'["a","b"]'`）。"""
    coerced = dict(raw)
    for field_name, field_info in model_cls.model_fields.items():
        if field_name not in coerced:
            continue
        val = coerced[field_name]
        if not isinstance(val, str):
            continue

        target_type = _unwrap_optional(field_info.annotation)
        origin = get_origin(target_type)

        # LLM 经常把 list/dict 参数二次序列化成字符串，如 `'["doc1", "doc2"]'`
        if origin in (list, dict) or target_type in (list, dict):
            stripped = val.strip()
            if (stripped.startswith("[") and stripped.endswith("]")) or (
                stripped.startswith("{") and stripped.endswith("}")
            ):
                try:
                    decoded = json.loads(stripped)
                    if isinstance(decoded, (list, dict)):
                        coerced[field_name] = decoded
                except json.JSONDecodeError:
                    pass
    return coerced


def _unwrap_optional(annotation: Any) -> Any:
    """将 `T | None` / `Optional[T]` 解包为核心类型 `T`。"""
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = [a for a in get_args(annotation) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return annotation


def _format_validation_error(exc: ValidationError) -> str:
    """将 Pydantic 冗长报错压缩为对 LLM 友好的精简字段错误说明。"""
    parts: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(x) for x in err.get("loc", ())) or "<root>"
        parts.append(f"{loc}: {err.get('msg', 'invalid')}")
    return "; ".join(parts)
