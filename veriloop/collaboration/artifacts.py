"""跨子任务共享产物注册表（ArtifactStore）。

针对 WeKnora 多智能体协作短板的改进：
- WeKnora 标注“跨子会话交付物发布”尚未实现，子任务长回答容易直接灌入父上下文导致膨胀。
- 本模块将子 Agent 产出的大段分析、表格或代码摘要注册为结构化产物，并通过 `HandleRegistry`
  分配短句柄 `art://N`；父 Agent 或下游子 Agent 按需通过 `read_artifact` 读取。
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, Field

from veriloop.context.handles import HandleRegistry


class Artifact(BaseModel):
    artifact_id: str
    handle: str
    title: str
    content: str
    producer: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="microseconds")
    )


class ArtifactStore:
    """会话级共享产物存储（支持按短句柄 `art://N` 或真实 `artifact_id` 读取）。"""

    def __init__(self, handle_registry: HandleRegistry | None = None) -> None:
        self._handles = handle_registry or HandleRegistry(enabled=True)
        self._by_id: dict[str, Artifact] = {}
        self._by_handle: dict[str, Artifact] = {}

    def publish(
        self,
        *,
        title: str,
        content: str,
        producer: str = "",
        metadata: dict[str, Any] | None = None,
    ) -> Artifact:
        """发布一条新产物，分配 `art://N` 短句柄并建立双向索引。"""
        artifact_id = uuid.uuid4().hex
        handle = self._handles.register_artifact(artifact_id)
        artifact = Artifact(
            artifact_id=artifact_id,
            handle=handle,
            title=title,
            content=content,
            producer=producer,
            metadata=dict(metadata or {}),
        )
        self._by_id[artifact_id] = artifact
        self._by_handle[handle] = artifact
        return artifact

    def get(self, handle_or_id: str) -> Artifact | None:
        """支持用 `art://N` 短句柄或真实 `artifact_id` 检索产物。"""
        artifact = self._by_handle.get(handle_or_id)
        if artifact is not None:
            return artifact

        artifact = self._by_id.get(handle_or_id)
        if artifact is not None:
            return artifact

        resolved_id = self._handles.resolve_id(handle_or_id)
        if resolved_id != handle_or_id:
            return self._by_id.get(resolved_id)
        return None

    def list_artifacts(self) -> list[Artifact]:
        """按发布顺序返回所有产物。"""
        return list(self._by_id.values())
