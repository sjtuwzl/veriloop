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

import re
from typing import Any

from veriloop.core.types import Message

# 短别名必须作为独立词出现：`c1` 不能命中 `c10`，`d1` 不能命中 `md1` / `android1`。
_DECODE_ALIAS_RE = re.compile(r"(?<![A-Za-z0-9_])(?:art://\d+|[cd]\d+)(?![A-Za-z0-9_])")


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
        if not self.enabled or not doc_id:
            return doc_id
        alias = self._doc_to_alias.get(doc_id)
        if alias is None:
            alias = f"d{len(self._doc_to_alias) + 1}"
            self._doc_to_alias[doc_id] = alias
            self._alias_to_real[alias] = doc_id
        return alias

    def register_chunk(self, chunk_id: str) -> str:
        """幂等注册真实分块 ID，返回短别名 `cN`（disabled 时原样返回）。"""
        if not self.enabled or not chunk_id:
            return chunk_id
        alias = self._chunk_to_alias.get(chunk_id)
        if alias is None:
            alias = f"c{len(self._chunk_to_alias) + 1}"
            self._chunk_to_alias[chunk_id] = alias
            self._alias_to_real[alias] = chunk_id
        return alias

    def register_artifact(self, artifact_id: str) -> str:
        """幂等注册真实产物 ID，返回短别名 `art://N`（disabled 时原样返回）。"""
        if not self.enabled or not artifact_id:
            return artifact_id
        alias = self._artifact_to_alias.get(artifact_id)
        if alias is None:
            alias = f"art://{len(self._artifact_to_alias) + 1}"
            self._artifact_to_alias[artifact_id] = alias
            self._alias_to_real[alias] = artifact_id
        return alias

    def register_from_tool_metadata(self, metadata: dict[str, Any]) -> None:
        """自动扫描标准 RAG 工具返回 metadata 中的 doc/chunk ID 字段并批量注册。

        识别的 key：
        - 文档 ID：`doc_id` (str), `doc_ids` (list[str]), `hit_doc_ids` (list[str])
        - 分块 ID：`chunk_id` (str), `hit_chunk_ids` (list[str]), `returned_chunk_ids` (list[str])
        - 产物 ID：`artifact_id` (str), `artifact_ids` (list[str])
        """
        if not self.enabled or not metadata:
            return

        for key in ("doc_id", "doc_ids", "hit_doc_ids"):
            for real_id in self._iter_metadata_ids(metadata.get(key)):
                self.register_doc(real_id)

        for key in ("chunk_id", "hit_chunk_ids", "returned_chunk_ids"):
            for real_id in self._iter_metadata_ids(metadata.get(key)):
                self.register_chunk(real_id)

        for key in ("artifact_id", "artifact_ids"):
            for real_id in self._iter_metadata_ids(metadata.get(key)):
                self.register_artifact(real_id)

    @staticmethod
    def _iter_metadata_ids(value: Any) -> list[str]:
        """把 metadata 中的单个 ID 或 ID 列表统一展开为非空字符串列表。"""
        if isinstance(value, str):
            return [value] if value else []
        if isinstance(value, (list, tuple, set, frozenset)):
            return [item for item in value if isinstance(item, str) and item]
        return []

    def get_alias(self, real_id: str) -> str | None:
        """查询已注册真实 ID 对应的短别名；未注册或 disabled 时返回 None。"""
        if not self.enabled or not real_id:
            return None
        return (
            self._doc_to_alias.get(real_id)
            or self._chunk_to_alias.get(real_id)
            or self._artifact_to_alias.get(real_id)
        )

    def resolve_id(self, value: str) -> str:
        """若 value 是已注册短别名则返回真实 ID，否则原样透传。"""
        if not self.enabled or not value:
            return value
        return self._alias_to_real.get(value, value)

    def encode_text(self, text: str) -> str:
        """将文本中出现的已注册真实 ID 替换为短别名（固定顺序：artifact -> chunk -> doc）。"""
        if not self.enabled or not isinstance(text, str) or not text:
            return text

        # 固定顺序不可调换：artifact 的真实 slug 可能内嵌 doc_id，必须先编码 artifact。
        for mapping in (
            self._artifact_to_alias,
            self._chunk_to_alias,
            self._doc_to_alias,
        ):
            # 同类内按真实 ID 长度降序替换，避免短 ID 破坏包含它的长 ID。
            for real_id in sorted(mapping, key=len, reverse=True):
                if real_id in text:
                    text = text.replace(real_id, mapping[real_id])
        return text

    def decode_text(self, text: str) -> str:
        """将文本中独立边界的已注册短别名还原为真实 ID（禁止误伤 c10 / md1 等）。"""
        if not self.enabled or not isinstance(text, str) or not text:
            return text
        return _DECODE_ALIAS_RE.sub(
            lambda match: self._alias_to_real.get(match.group(0), match.group(0)),
            text,
        )

    def encode_messages(self, messages: list[Message]) -> list[Message]:
        """返回编码后的新消息列表（不原地修改输入 Message 与 ToolCall 对象）。

        需要对每条消息的 `content`、`reasoning_content` 以及每个 `tool_call.arguments_raw`
        调用 `encode_text`。
        """
        if not self.enabled:
            return list(messages)

        encoded_messages: list[Message] = []
        for message in messages:
            encoded_tool_calls = [
                tool_call.model_copy(
                    update={"arguments_raw": self.encode_text(tool_call.arguments_raw)},
                    deep=True,
                )
                for tool_call in message.tool_calls
            ]
            encoded_messages.append(
                message.model_copy(
                    update={
                        "content": self.encode_text(message.content),
                        "reasoning_content": self.encode_text(message.reasoning_content),
                        "tool_calls": encoded_tool_calls,
                    },
                    deep=True,
                )
            )
        return encoded_messages

    def decode_tool_arguments(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """递归解码工具参数字典中的短别名（支持嵌套 dict / list / str），不原地修改输入字典。"""
        if not self.enabled:
            return arguments

        decoded = self._decode_value(arguments)
        return decoded if isinstance(decoded, dict) else {}

    def _decode_value(self, value: Any) -> Any:
        """递归构造全新的 dict / list，确保绝不原地修改调用方参数。"""
        if isinstance(value, str):
            # 精确别名优先整体还原；否则解码字符串中独立出现的内嵌别名。
            resolved = self.resolve_id(value)
            if resolved != value:
                return resolved
            return self.decode_text(value)
        if isinstance(value, dict):
            return {key: self._decode_value(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self._decode_value(item) for item in value]
        return value
