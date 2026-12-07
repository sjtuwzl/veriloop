"""极简 CLI 验证入口：演示 Step 1~3 组装起来的完整 ReAct 事件流。

运行方式（在 D:\\project_try\\veriloop 下配好 .env 后）：
    python -m veriloop.main "请帮我计算 (128 * 37) + 459，并解释每一步"
"""

from __future__ import annotations

import ast
import asyncio
import operator
import sys
from typing import Any

from pydantic import BaseModel, Field

from veriloop.config.settings import get_settings
from veriloop.core.engine import AgentEngine
from veriloop.core.llm import LLMClient
from veriloop.core.types import AgentEvent, EventType
from veriloop.tools.base import BaseTool, ToolExecutionContext, ToolRisk
from veriloop.tools.registry import ToolRegistry

_SAFE_OPS: dict[type[ast.AST], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
}


def _safe_eval_expr(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval_expr(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_expr(node.left), _safe_eval_expr(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval_expr(node.operand))
    raise ValueError("Only basic arithmetic expressions are allowed")


class CalcArgs(BaseModel):
    expression: str = Field(..., description="基础四则运算表达式，例如 '(128 * 37) + 459'")


class DemoCalculatorTool(BaseTool):
    """MVP 阶段用于验证 ReAct 工具调用闭环的只读安全计算器。"""

    name = "calculator"
    description = "安全计算数学四则运算表达式并返回精确结果。"
    args_schema = CalcArgs
    can_run_concurrently = True
    risk = ToolRisk.READ

    async def execute(self, args: BaseModel, ctx: ToolExecutionContext) -> str:
        assert isinstance(args, CalcArgs)
        tree = ast.parse(args.expression, mode="eval")
        val = _safe_eval_expr(tree)
        return f"{args.expression} = {val:g}"


async def _print_event(event: AgentEvent) -> None:
    if event.type == EventType.THOUGHT_DELTA:
        print(event.data["delta"], end="", flush=True)
    elif event.type == EventType.ANSWER_DELTA:
        print(event.data["delta"], end="", flush=True)
    elif event.type == EventType.TOOL_CALL_START:
        print(
            f"\n[Round {event.round_index}] -> ToolCall: "
            f"{event.data['tool_name']}({event.data['arguments_raw']})",
            flush=True,
        )
    elif event.type == EventType.TOOL_RESULT:
        status = "OK" if event.data["success"] else f"ERR: {event.data['error']}"
        print(
            f"[Round {event.round_index}] <- ToolResult ({status}, {event.data['duration_ms']}ms): "
            f"{event.data['output_preview']}\n",
            flush=True,
        )
    elif event.type == EventType.COMPLETE:
        usage = event.data["total_usage"]
        print(
            f"\n\n=== Complete | rounds={event.data['rounds']} | "
            f"tokens={usage['total_tokens']} (cached={usage['cached_tokens']}) ==="
        )


async def run_cli(query: str) -> None:
    settings = get_settings()
    registry = ToolRegistry()
    registry.register(DemoCalculatorTool())

    engine = AgentEngine(
        settings=settings,
        llm_client=LLMClient(settings),
        tool_registry=registry,
    )
    await engine.execute(query, on_event=_print_event)


def main() -> None:
    query = " ".join(sys.argv[1:]).strip()
    if not query:
        print('Usage: python -m veriloop.main "你的问题"')
        sys.exit(1)
    asyncio.run(run_cli(query))


if __name__ == "__main__":
    main()
