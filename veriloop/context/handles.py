"""短句柄隔离注册表（HandleRegistry）。

核心工程设计（借鉴 WeKnora `internal/modelcontext/registry.go`）：
1. 在模型边界将 32 位真实 UUID 映射为紧凑短句柄：
   - 文档 ID -> `d1`, `d2`, ...
   - 分块 ID -> `c1`, `c2`, ...
   - 产物 ID -> `art://1`, `art://2`, ...
   既节省 Token，又大幅降低模型幻觉编造或抄错长 UUID 的概率。
2. 固定编码顺序（artifact -> chunk -> doc，同类内按真实 ID 长度降序），防止子串误替换。
3. 边界安全解码（decode_text）：替换 `c1` 时绝不能误伤 `c10`，替换 `d1` 时绝不能误伤 `md1` / `android1`。
4. 原生支持消融开关 `enabled`：当 `enabled=False` 时所有编解码方法退化为透明透传（no-op）。
"""

from __future__ import annotations

from typing import Any

from veriloop.core.types import Message


class HandleRegistry:
    """请求级/会话级的短句柄双向映射表。"""

    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled = enabled
        self._doc_to_alias: dict[str, str] = {}
        self._chunk_to_alias: dict[str, str] = {}
        self._artifact_to_alias: dict[str, str] = {}
        self._alias_to_real: dict[str, str] = {}

    def register_doc(self, doc_id: str) -> str:
        """幂等注册真实文档 ID，返回短别名 `dN`（disabled 时原样返回）。"""
        raise NotImplementedError

    def register_chunk(self, chunk_id: str) -> str:
        """幂等注册真实分块 ID，返回短别名 `cN`（disabled 时原样返回）。"""
        raise NotImplementedError

    def register_artifact(self, artifact_id: str) -> str:
        """幂等注册真实产物 ID，返回短别名 `art://N`（disabled 时原样返回）。"""
        raise NotImplementedError

    def register_from_tool_metadata(self, metadata: dict[str, Any]) -> None:
        """自动扫描标准 RAG 工具返回 metadata 中的 doc/chunk ID 字段并批量注册。

        识别的 key：
        - 文档 ID：`doc_id` (str), `doc_ids` (list[str]), `hit_doc_ids` (list[str])
        - 分块 ID：`chunk_id` (str), `hit_chunk_ids` (list[str]), `returned_chunk_ids` (list[str])
        - 产物 ID：`artifact_id` (str), `artifact_ids` (list[str])
        """
        raise NotImplementedError

    def get_alias(self, real_id: str) -> str | None:
        """查询已注册真实 ID 对应的短别名；未注册或 disabled 时返回 None。"""
        raise NotImplementedError

    def resolve_id(self, value: str) -> str:
        """若 value 是已注册短别名则返回真实 ID，否则原样透传。"""
        raise NotImplementedError

    def encode_text(self, text: str) -> str:
        """将文本中出现的已注册真实 ID 替换为短别名（固定顺序：artifact -> chunk -> doc）。"""
        raise NotImplementedError

    def decode_text(self, text: str) -> str:
        """将文本中独立边界的已注册短别名还原为真实 ID（禁止误伤 c10 / md1 等）。"""
        raise NotImplementedError

    def encode_messages(self, messages: list[Message]) -> list[Message]:
        """返回编码后的新消息列表（不原地修改输入 Message 与 ToolCall 对象）。

        需要对每条消息的 `content`、`reasoning_content` 以及每个 `tool_call.arguments_raw`
        调用 `encode_text`。
        """
        raise NotImplementedError

    def decode_tool_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """递归解码工具参数字典中的短别名（支持嵌套 dict / list / str），不原地修改输入字典。"""
        raise NotImplementedError
