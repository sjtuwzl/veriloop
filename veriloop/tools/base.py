"""工具抽象基类与执行上下文（Tool Contract）。

设计要点：
1. 用 Pydantic BaseModel 定义工具参数（args_schema），自动生成 OpenAI JSON Schema 并获得强类型校验。
2. 显式声明 `can_run_concurrently`（默认 False，安全优先）和 `risk`（READ/WRITE/DESTRUCTIVE），
   供 ToolRegistry 做并发/屏障调度，并供后续 Step 9 的统一权限与安全审校网关消费。
3. 提供可选的 `cleanup()` 生命周期钩子（借鉴 WeKnora `types.Cleanable`），
   确保会话结束时释放临时 DuckDB 视图或沙箱句柄等资源。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class ToolRisk(StrEnum):
    """工具风险分级：后续由 Policy / Guardrail 统一裁决是否需要人工审批或安全审查。"""

    READ = "read"                # 只读查询（检索、读文档、列文件）
    WRITE = "write"              # 产生局部状态变更（写文件、改笔记）
    DESTRUCTIVE = "destructive"  # 高风险/外部副作用（执行 Shell 命令、删文件、外部写操作）


class ToolExecutionContext(BaseModel):
    """单次工具执行时注入的运行时上下文（让 Tool 实例本身保持无状态、易测试）。"""

    session_id: str = "default"
    request_id: str = ""
    workspace_dir: str = ""
    extra: dict[str, Any] = Field(default_factory=dict)


class BaseTool(ABC):
    """所有内置工具、Skill 工具及外部 MCP 适配工具的统一基类。"""

    name: str
    description: str
    args_schema: type[BaseModel]

    # 安全优先默认配置：只有明确声明为纯只读的工具才允许并发重叠执行
    can_run_concurrently: bool = False
    risk: ToolRisk = ToolRisk.READ
    timeout_sec: float = 60.0
    max_output_chars: int = 24_000

    def to_openai_tool_def(self) -> dict[str, Any]:
        """导出精简后的 OpenAI Function Calling 工具定义。"""
        schema = self.args_schema.model_json_schema()
        # 移除 Pydantic 自动生成的冗余 title 字段，减少无效 Prompt Token
        _strip_schema_titles(schema)
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": schema,
            },
        }

    @abstractmethod
    async def execute(
        self,
        args: BaseModel,
        ctx: ToolExecutionContext,
    ) -> str | tuple[str, dict[str, Any]]:
        """执行工具逻辑。

        返回值支持两种形式：
        - `str`：纯文本结果
        - `(str, dict)`：文本结果 + 结构化 metadata（如命中分块句柄、SQL 行数等）
        """

    async def cleanup(self, ctx: ToolExecutionContext) -> None:
        """可选的清理钩子，在单轮 Agent.execute() 结束时由 Registry 统一调用。"""
        return None


def _strip_schema_titles(node: Any) -> None:
    """递归移除 JSON Schema 中的冗余 `title` 键，压缩 tools token 占用。"""
    if isinstance(node, dict):
        node.pop("title", None)
        for value in node.values():
            _strip_schema_titles(value)
    elif isinstance(node, list):
        for item in node:
            _strip_schema_titles(item)
