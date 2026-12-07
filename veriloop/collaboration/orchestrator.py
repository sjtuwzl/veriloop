"""事件驱动多智能体协作编排器（SubAgentOrchestrator）。

针对 WeKnora 多智能体协作两大短板的差异化升级：
1. 消灭 250ms 数据库轮询：基于 `asyncio.Event` + `asyncio.Semaphore` 实现真正毫秒级事件唤醒与并发槽位控制；
2. 强弱模型异构协同：支持子任务默认路由给 `ModelTier.FAST`（或按需指定 `STRONG`），显著降低多路并行检索/摘要的成本与延迟；
3. 共享产物交换：子任务完成结果自动发布到 `ArtifactStore`（生成 `art://N`），父任务按需通过 `read_artifact` 展开全文。
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from veriloop.collaboration.artifacts import ArtifactStore
from veriloop.core.types import ModelTier
from veriloop.tools.base import BaseTool, ToolExecutionContext, ToolRisk

# 子任务执行器回调签名：(task_name, instruction, tier) -> str (子任务最终输出文本)
SubAgentRunner = Callable[[str, str, ModelTier], Awaitable[str]]


class SubAgentStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELED = "canceled"


_TERMINAL_STATUSES: frozenset[SubAgentStatus] = frozenset(
    {SubAgentStatus.COMPLETED, SubAgentStatus.FAILED, SubAgentStatus.CANCELED}
)


class SubAgentTask(BaseModel):
    task_id: str
    task_name: str
    instruction: str
    tier: ModelTier = ModelTier.FAST
    status: SubAgentStatus = SubAgentStatus.QUEUED
    artifact_handle: str | None = None
    summary: str = ""
    error: str | None = None


class SubAgentOrchestrator:
    """基于 asyncio 事件驱动的父子多 Agent 调度器（带并发槽位上限与产物发布）。"""

    def __init__(
        self,
        *,
        runner: SubAgentRunner,
        artifact_store: ArtifactStore,
        max_concurrency: int = 3,
    ) -> None:
        self._runner = runner
        self._artifacts = artifact_store
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))
        self._tasks: dict[str, SubAgentTask] = {}
        self._bg_handles: dict[str, asyncio.Task[None]] = {}
        self._done_events: dict[str, asyncio.Event] = {}
        self._any_done_event = asyncio.Event()

    async def spawn(
        self,
        *,
        task_name: str,
        instruction: str,
        tier: ModelTier = ModelTier.FAST,
    ) -> SubAgentTask:
        """创建并异步派发一个受并发槽位约束的子任务，立即返回 task_id。"""
        task_id = uuid.uuid4().hex[:12]
        task = SubAgentTask(
            task_id=task_id,
            task_name=task_name,
            instruction=instruction,
            tier=tier,
            status=SubAgentStatus.QUEUED,
        )
        done_event = asyncio.Event()

        self._tasks[task_id] = task
        self._done_events[task_id] = done_event
        self._bg_handles[task_id] = asyncio.create_task(self._run_task(task))
        return task

    async def _run_task(self, task: SubAgentTask) -> None:
        """后台执行单个子任务，并在终态时唤醒所有事件驱动等待者。"""
        done_event = self._done_events[task.task_id]
        try:
            async with self._semaphore:
                task.status = SubAgentStatus.RUNNING
                output = await self._runner(task.task_name, task.instruction, task.tier)

            artifact = self._artifacts.publish(
                title=task.task_name,
                content=output,
                producer=task.task_id,
            )
            task.artifact_handle = artifact.handle
            task.summary = output[:240]
            task.status = SubAgentStatus.COMPLETED
        except asyncio.CancelledError:
            task.status = SubAgentStatus.CANCELED
            raise
        except Exception as exc:
            task.status = SubAgentStatus.FAILED
            task.error = str(exc)
        finally:
            done_event.set()
            self._any_done_event.set()

    async def wait(
        self,
        *,
        task_ids: list[str] | None = None,
        timeout_sec: float = 30.0,
    ) -> list[SubAgentTask]:
        """事件驱动等待指定子任务（或全部活跃子任务）完成，支持超时返回当前快照。"""
        if task_ids is None:
            tasks = list(self._tasks.values())
        else:
            # 过滤不存在的 task_id，同时保持调用方给定的顺序。
            tasks = []
            for tid in task_ids:
                task = self._tasks.get(tid)
                if task is not None:
                    tasks.append(task)

        pending_events = [
            self._done_events[task.task_id]
            for task in tasks
            if task.status not in _TERMINAL_STATUSES
            and task.task_id in self._done_events
        ]

        if pending_events:
            try:
                await asyncio.wait_for(
                    asyncio.gather(*(event.wait() for event in pending_events)),
                    timeout=timeout_sec,
                )
            except TimeoutError:
                # 超时不报错，直接返回当前状态快照供调用方决策。
                pass

        return tasks

    async def cancel(self, task_id: str) -> bool:
        """取消指定未完成子任务，返回是否成功发起取消。"""
        task = self._tasks.get(task_id)
        if task is None or task.status in _TERMINAL_STATUSES:
            return False

        handle = self._bg_handles.get(task_id)
        if handle is None or handle.done():
            return False

        handle.cancel()
        # 防御：若任务尚未开始执行，协程体（含 finally）可能不会运行。
        # 此时由取消方直接推进终态并唤醒等待者，避免 wait 无谓地等到超时。
        task.status = SubAgentStatus.CANCELED
        self._done_events[task_id].set()
        self._any_done_event.set()
        return True

    def list_tasks(self) -> list[SubAgentTask]:
        return list(self._tasks.values())

    def get_task(self, task_id: str) -> SubAgentTask | None:
        return self._tasks.get(task_id)


class SpawnSubAgentArgs(BaseModel):
    task_name: str = Field(..., description="子任务简短名称，如 'read_paper_a'。")
    instruction: str = Field(..., description="发给子 Agent 的明确独立任务指令。")
    tier: ModelTier = Field(default=ModelTier.FAST, description="模型层级：常规检索/摘要用 fast，复杂推理用 strong。")


class SpawnSubAgentTool(BaseTool):
    name = "spawn_subagent"
    description = "异步派发一个独立子 Agent 并发执行子任务（默认使用轻量 FAST 模型降本提速），返回 task_id。"
    args_schema = SpawnSubAgentArgs
    can_run_concurrently = True
    risk = ToolRisk.READ

    def __init__(self, orchestrator: SubAgentOrchestrator) -> None:
        self._orch = orchestrator

    async def execute(self, args: BaseModel, ctx: ToolExecutionContext) -> tuple[str, dict[str, Any]]:
        assert isinstance(args, SpawnSubAgentArgs)
        task = await self._orch.spawn(
            task_name=args.task_name,
            instruction=args.instruction,
            tier=args.tier,
        )
        text = (
            f"Spawned sub-agent '{task.task_name}' (task_id={task.task_id}, "
            f"tier={task.tier.value}, status={task.status.value}). "
            "Use wait_subagents with this task_id to wait for completion, "
            "then read_artifact with its artifact_handle to read the full output."
        )
        return text, {
            "task_id": task.task_id,
            "tier": task.tier.value,
            "status": task.status.value,
        }


class WaitSubAgentsArgs(BaseModel):
    task_ids: list[str] | None = Field(default=None, description="要等待的 task_id 列表；省略则等待全部子任务。")
    timeout_sec: float = Field(default=30.0, ge=0.1, le=120.0, description="最长等待秒数。")


class WaitSubAgentsTool(BaseTool):
    name = "wait_subagents"
    description = "事件驱动等待子 Agent 完成并返回状态、摘要与共享产物句柄 `art://N`。"
    args_schema = WaitSubAgentsArgs
    can_run_concurrently = False
    risk = ToolRisk.READ

    def __init__(self, orchestrator: SubAgentOrchestrator) -> None:
        self._orch = orchestrator

    async def execute(self, args: BaseModel, ctx: ToolExecutionContext) -> tuple[str, dict[str, Any]]:
        assert isinstance(args, WaitSubAgentsArgs)
        tasks = await self._orch.wait(
            task_ids=args.task_ids,
            timeout_sec=args.timeout_sec,
        )

        lines = [f"Sub-agent status snapshot ({len(tasks)} task(s)):"]
        for task in tasks:
            lines.append(
                f"- task_id={task.task_id} | task_name={task.task_name} | "
                f"status={task.status.value} | "
                f"artifact_handle={task.artifact_handle or '-'} | "
                f"summary={task.summary or '-'} | error={task.error or '-'}"
            )
        if not tasks:
            lines.append("- (no matching sub-agent tasks)")

        return "\n".join(lines), {
            "tasks": [task.model_dump(mode="json") for task in tasks]
        }


class ReadArtifactArgs(BaseModel):
    handle: str = Field(..., description="产物句柄（如 `art://1`）或真实 artifact_id。")
    max_chars: int = Field(default=8000, ge=100, le=32000, description="最多返回的字符数。")


class ReadArtifactTool(BaseTool):
    name = "read_artifact"
    description = "按短句柄 `art://N` 读取子 Agent 发布的完整结构化产物内容。"
    args_schema = ReadArtifactArgs
    can_run_concurrently = True
    risk = ToolRisk.READ

    def __init__(self, artifact_store: ArtifactStore) -> None:
        self._store = artifact_store

    async def execute(self, args: BaseModel, ctx: ToolExecutionContext) -> tuple[str, dict[str, Any]]:
        assert isinstance(args, ReadArtifactArgs)
        artifact = self._store.get(args.handle)
        if artifact is None:
            raise ValueError(f"Artifact not found for handle or id: {args.handle}")
        return artifact.content[: args.max_chars], {
            "handle": artifact.handle,
            "artifact_id": artifact.artifact_id,
            "title": artifact.title,
        }
