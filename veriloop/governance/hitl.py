"""两段式人机协同审批与挂起恢复（HITLBroker）。

核心工程设计（借鉴 WeKnora `docs/design/agent-hitl-suspend-resume.md`）：
1. 进入交互的瞬间（而非超时后）即把 `ApprovalRequest` 与完整恢复快照落库到 SQLite，防止进程崩溃丢状态。
2. 两段式等待：
   - **短等待阶段（Hot）**：协程在内存里通过 `asyncio.Event` 等待最多 `hot_wait_timeout_sec`，
     用户在线审批时零额外延迟原地继续执行；
   - **长挂起阶段（Suspended）**：超过短等待阈值且 `suspendable=True` 时，以 CAS 方式将状态推进为
     `SUSPENDED` 并抛出 `HITLSuspendedError`，释放协程占用；用户数小时后审批完成，任意新实例可从
     SQLite 快照恢复执行；若 `suspendable=False`，超时直接转 `EXPIRED` 并返回拒绝。
3. 严格单次终态：已进入终态（APPROVED / REJECTED / EXPIRED / CANCELED）的请求禁止重复 resolve，防止副作用重放。
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import uuid
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from veriloop.tools.base import ToolRisk


class PromptStatus(StrEnum):
    PENDING = "pending"
    SUSPENDED = "suspended"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPIRED = "expired"
    CANCELED = "canceled"


class ApprovalRequest(BaseModel):
    prompt_id: str
    session_id: str
    request_id: str
    tool_call_id: str
    tool_name: str
    risk: ToolRisk
    arguments: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    suspendable: bool = True
    status: PromptStatus = PromptStatus.PENDING
    snapshot_json: str = ""
    decision_reason: str = ""
    modified_args: dict[str, Any] | None = None
    allow_in_session: bool = False
    created_at: str = ""
    resolved_at: str | None = None


class ApprovalResolution(BaseModel):
    approved: bool
    reason: str = ""
    modified_args: dict[str, Any] | None = None
    allow_in_session: bool = False


class HITLSuspendedError(RuntimeError):
    """交互请求超出短等待阈值已安全落库挂起，调用方应暂停当前运行并释放协程。"""

    def __init__(self, prompt_id: str, message: str | None = None) -> None:
        self.prompt_id = prompt_id
        super().__init__(message or f"HITL prompt '{prompt_id}' suspended awaiting user decision")


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS hitl_prompts (
    prompt_id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    request_id TEXT NOT NULL,
    tool_call_id TEXT NOT NULL DEFAULT '',
    tool_name TEXT NOT NULL DEFAULT '',
    risk TEXT NOT NULL DEFAULT 'read',
    arguments_json TEXT NOT NULL DEFAULT '{}',
    summary TEXT NOT NULL DEFAULT '',
    suspendable INTEGER NOT NULL DEFAULT 1,
    status TEXT NOT NULL DEFAULT 'pending',
    snapshot_json TEXT NOT NULL DEFAULT '',
    decision_reason TEXT NOT NULL DEFAULT '',
    modified_args_json TEXT,
    allow_in_session INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT '',
    resolved_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_hitl_prompts_session_status
    ON hitl_prompts(session_id, status);
"""


def _utc_now_iso() -> str:
    """精确到微秒的 UTC ISO 时间戳，与项目其余持久化层保持一致。"""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class HITLBroker:
    """基于 SQLite + asyncio.Event 的两段式人工审批代理。"""

    def __init__(
        self,
        db_path: str | Path,
        *,
        hot_wait_timeout_sec: float = 120.0,
    ) -> None:
        self._db_path = Path(db_path)
        self.hot_wait_timeout_sec = hot_wait_timeout_sec
        self._lock = asyncio.Lock()
        self._waiters: dict[str, asyncio.Event] = {}
        self._resolutions: dict[str, ApprovalResolution] = {}
        # 所有数据库访问都经 self._lock 串行化后丢进线程池；连接以
        # check_same_thread=False 创建，避免跨线程复用时报错。
        self._conn: sqlite3.Connection | None = None

    # ------------------------------------------------------------------
    # 连接与建表
    # ------------------------------------------------------------------

    async def init_db(self) -> None:
        """初始化 SQLite `hitl_prompts` 表与索引（幂等）。"""
        async with self._lock:
            await asyncio.to_thread(self._init_sync)

    def _init_sync(self) -> None:
        conn = self._get_conn()
        conn.executescript(_SCHEMA_SQL)
        conn.commit()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            self._conn = self._open_connection()
        return self._conn

    def _open_connection(self) -> sqlite3.Connection:
        db_str = str(self._db_path)
        if db_str == ":memory:":
            # 内存库必须复用同一个持久连接，否则每次连接都会得到空数据库。
            conn = sqlite3.connect(":memory:", timeout=30.0, check_same_thread=False)
        else:
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(db_str, timeout=30.0, check_same_thread=False)
            # 文件库开启 WAL，降低审批读请求与 resolve 写请求之间的锁竞争。
            conn.execute("PRAGMA journal_mode=WAL")
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(_SCHEMA_SQL)
        conn.commit()
        return conn

    # ------------------------------------------------------------------
    # 两段式等待
    # ------------------------------------------------------------------

    async def request_and_wait(
        self,
        *,
        session_id: str,
        request_id: str,
        tool_call_id: str,
        tool_name: str,
        risk: ToolRisk,
        arguments: dict[str, Any],
        summary: str = "",
        suspendable: bool = True,
        snapshot: dict[str, Any] | None = None,
        hot_wait_timeout_sec: float | None = None,
    ) -> ApprovalResolution:
        """发起审批请求并进入两段式等待：先落库快照，热等超时后按 suspendable 决定挂起或过期拒绝。"""
        prompt_id = uuid.uuid4().hex
        snapshot_json = json.dumps(snapshot or {}, ensure_ascii=False, default=str)
        event = asyncio.Event()
        request = ApprovalRequest(
            prompt_id=prompt_id,
            session_id=session_id,
            request_id=request_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            risk=risk,
            arguments=dict(arguments or {}),
            summary=summary,
            suspendable=suspendable,
            status=PromptStatus.PENDING,
            snapshot_json=snapshot_json,
            created_at=_utc_now_iso(),
        )

        # 关键：进入等待前先落库完整请求与恢复快照，并登记内存 waiter。
        # 两者都在锁内完成，避免 resolve 在「已落库、未登记 waiter」的窗口丢失唤醒。
        async with self._lock:
            self._waiters[prompt_id] = event
            await asyncio.to_thread(self._insert_request_sync, request)

        wait_sec = (
            self.hot_wait_timeout_sec
            if hot_wait_timeout_sec is None
            else hot_wait_timeout_sec
        )

        timed_out = False
        if wait_sec > 0:
            try:
                await asyncio.wait_for(event.wait(), timeout=wait_sec)
            except TimeoutError:
                timed_out = True
            except asyncio.CancelledError:
                # 调用方取消时清理内存 waiter，避免留下永不释放的 Event。
                async with self._lock:
                    self._waiters.pop(prompt_id, None)
                    self._resolutions.pop(prompt_id, None)
                raise
        else:
            # 非正超时表示立即进入挂起/过期分支，无需创建等待计时器。
            timed_out = True

        if not timed_out:
            # Hot Path：resolve 已在锁内写入内存裁决并 set() 事件。
            async with self._lock:
                self._waiters.pop(prompt_id, None)
                resolution = self._resolutions.pop(prompt_id, None)
            if resolution is not None:
                return resolution

            # 极端防御：事件被唤醒但内存裁决缺失时，以数据库终态为准。
            stored = await self.get_prompt(prompt_id)
            if stored is not None:
                return self._resolution_from_request(stored)
            return ApprovalResolution(
                approved=False,
                reason="approval waiter woke without a persisted resolution",
            )

        # Timeout Path：CAS 只会把 PENDING 推进到 SUSPENDED / EXPIRED。
        async with self._lock:
            self._waiters.pop(prompt_id, None)
            cas_hit = await asyncio.to_thread(
                self._timeout_sync,
                prompt_id,
                suspendable,
                _utc_now_iso(),
            )
            if cas_hit:
                # 已无存活 waiter，清理可能的迟到裁决，防止内存泄漏。
                self._resolutions.pop(prompt_id, None)
            else:
                # CAS 未命中说明 resolve 恰好并发完成，优先返回其内存裁决。
                resolution = self._resolutions.pop(prompt_id, None)
                if resolution is not None:
                    return resolution

        if cas_hit:
            if suspendable:
                raise HITLSuspendedError(prompt_id)
            return ApprovalResolution(approved=False, reason="approval timed out")

        # CAS 未命中且内存无裁决：重查数据库，返回并发 resolve 的最终结果。
        stored = await self.get_prompt(prompt_id)
        if stored is None:
            if suspendable:
                raise HITLSuspendedError(prompt_id)
            return ApprovalResolution(approved=False, reason="approval timed out")
        return self._resolution_from_request(stored)

    def _insert_request_sync(self, request: ApprovalRequest) -> None:
        conn = self._get_conn()
        arguments_json = json.dumps(
            request.arguments or {}, ensure_ascii=False, default=str
        )
        with conn:
            conn.execute(
                """
                INSERT INTO hitl_prompts
                    (prompt_id, session_id, request_id, tool_call_id, tool_name,
                     risk, arguments_json, summary, suspendable, status,
                     snapshot_json, decision_reason, modified_args_json,
                     allow_in_session, created_at, resolved_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    request.prompt_id,
                    request.session_id,
                    request.request_id,
                    request.tool_call_id,
                    request.tool_name,
                    request.risk.value,
                    arguments_json,
                    request.summary,
                    1 if request.suspendable else 0,
                    request.status.value,
                    request.snapshot_json,
                    request.decision_reason,
                    None,
                    1 if request.allow_in_session else 0,
                    request.created_at,
                    request.resolved_at,
                ),
            )

    def _timeout_sync(
        self,
        prompt_id: str,
        suspendable: bool,
        now: str,
    ) -> bool:
        """热等待超时后的 CAS 状态推进；返回是否真正命中 PENDING 行。"""
        conn = self._get_conn()
        if suspendable:
            cursor = conn.execute(
                """
                UPDATE hitl_prompts
                SET status = ?
                WHERE prompt_id = ? AND status = ?
                """,
                (
                    PromptStatus.SUSPENDED.value,
                    prompt_id,
                    PromptStatus.PENDING.value,
                ),
            )
        else:
            cursor = conn.execute(
                """
                UPDATE hitl_prompts
                SET status = ?, decision_reason = ?, resolved_at = ?
                WHERE prompt_id = ? AND status = ?
                """,
                (
                    PromptStatus.EXPIRED.value,
                    "approval timed out",
                    now,
                    prompt_id,
                    PromptStatus.PENDING.value,
                ),
            )
        conn.commit()
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # 用户裁决与查询
    # ------------------------------------------------------------------

    async def resolve(
        self,
        prompt_id: str,
        resolution: ApprovalResolution,
    ) -> ApprovalRequest:
        """用户批准或拒绝指定审批请求（CAS 更新数据库状态并唤醒内存 waiter）。

        仅允许处于 `PENDING` 或 `SUSPENDED` 状态的请求被裁决；若不存在或已终态则抛 `ValueError`。
        """
        async with self._lock:
            request = await asyncio.to_thread(
                self._resolve_sync, prompt_id, resolution
            )
            # 先写内存裁决，再 set() 事件；等待方被唤醒时裁决必然已可见。
            self._resolutions[prompt_id] = resolution
            waiter = self._waiters.get(prompt_id)
            if waiter is not None:
                waiter.set()
        return request

    def _resolve_sync(
        self,
        prompt_id: str,
        resolution: ApprovalResolution,
    ) -> ApprovalRequest:
        conn = self._get_conn()
        now = _utc_now_iso()
        status = (
            PromptStatus.APPROVED
            if resolution.approved
            else PromptStatus.REJECTED
        )
        modified_args_json = (
            json.dumps(resolution.modified_args, ensure_ascii=False, default=str)
            if resolution.modified_args is not None
            else None
        )

        with conn:
            cursor = conn.execute(
                """
                UPDATE hitl_prompts
                SET status = ?, decision_reason = ?, modified_args_json = ?,
                    allow_in_session = ?, resolved_at = ?
                WHERE prompt_id = ? AND status IN (?, ?)
                """,
                (
                    status.value,
                    resolution.reason,
                    modified_args_json,
                    1 if resolution.allow_in_session else 0,
                    now,
                    prompt_id,
                    PromptStatus.PENDING.value,
                    PromptStatus.SUSPENDED.value,
                ),
            )
            if cursor.rowcount == 0:
                raise ValueError(
                    f"HITL prompt '{prompt_id}' does not exist or is already in a terminal state"
                )
            row = conn.execute(
                "SELECT * FROM hitl_prompts WHERE prompt_id = ?",
                (prompt_id,),
            ).fetchone()

        if row is None:
            raise ValueError(f"HITL prompt '{prompt_id}' disappeared after resolve")
        return self._row_to_request(row)

    async def get_prompt(self, prompt_id: str) -> ApprovalRequest | None:
        """查询单条审批请求详情。"""
        async with self._lock:
            return await asyncio.to_thread(self._get_prompt_sync, prompt_id)

    def _get_prompt_sync(self, prompt_id: str) -> ApprovalRequest | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM hitl_prompts WHERE prompt_id = ?",
            (prompt_id,),
        ).fetchone()
        if row is None:
            return None
        return self._row_to_request(row)

    async def list_pending(self, *, session_id: str | None = None) -> list[ApprovalRequest]:
        """列出所有仍等待人工处理的请求（状态为 `PENDING` 或 `SUSPENDED`）。"""
        async with self._lock:
            return await asyncio.to_thread(self._list_pending_sync, session_id)

    def _list_pending_sync(self, session_id: str | None) -> list[ApprovalRequest]:
        conn = self._get_conn()
        sql = (
            "SELECT * FROM hitl_prompts "
            "WHERE status IN (?, ?)"
        )
        params: list[Any] = [
            PromptStatus.PENDING.value,
            PromptStatus.SUSPENDED.value,
        ]
        if session_id is not None:
            sql += " AND session_id = ?"
            params.append(session_id)
        sql += " ORDER BY created_at ASC, prompt_id ASC"

        rows = conn.execute(sql, params).fetchall()
        return [self._row_to_request(row) for row in rows]

    async def load_resume_snapshot(self, prompt_id: str) -> dict[str, Any] | None:
        """读取审批请求持久化的恢复快照字典，供挂起后重建运行态使用。"""
        async with self._lock:
            return await asyncio.to_thread(self._load_snapshot_sync, prompt_id)

    def _load_snapshot_sync(self, prompt_id: str) -> dict[str, Any] | None:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT snapshot_json FROM hitl_prompts WHERE prompt_id = ?",
            (prompt_id,),
        ).fetchone()
        if row is None:
            return None
        try:
            snapshot = json.loads(row["snapshot_json"] or "{}")
        except (TypeError, ValueError):
            return None
        return snapshot if isinstance(snapshot, dict) else None

    # ------------------------------------------------------------------
    # 行反序列化
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_request(row: sqlite3.Row) -> ApprovalRequest:
        try:
            arguments = json.loads(row["arguments_json"] or "{}")
        except (TypeError, ValueError):
            arguments = {}
        if not isinstance(arguments, dict):
            arguments = {}

        try:
            risk = ToolRisk(row["risk"])
        except (TypeError, ValueError):
            risk = ToolRisk.READ

        try:
            status = PromptStatus(row["status"])
        except (TypeError, ValueError):
            status = PromptStatus.PENDING

        modified_args: dict[str, Any] | None = None
        raw_modified = row["modified_args_json"]
        if raw_modified:
            try:
                parsed_modified = json.loads(raw_modified)
            except (TypeError, ValueError):
                parsed_modified = None
            if isinstance(parsed_modified, dict):
                modified_args = parsed_modified

        return ApprovalRequest(
            prompt_id=row["prompt_id"],
            session_id=row["session_id"],
            request_id=row["request_id"],
            tool_call_id=row["tool_call_id"] or "",
            tool_name=row["tool_name"] or "",
            risk=risk,
            arguments=arguments,
            summary=row["summary"] or "",
            suspendable=bool(row["suspendable"]),
            status=status,
            snapshot_json=row["snapshot_json"] or "",
            decision_reason=row["decision_reason"] or "",
            modified_args=modified_args,
            allow_in_session=bool(row["allow_in_session"]),
            created_at=row["created_at"] or "",
            resolved_at=row["resolved_at"],
        )

    @staticmethod
    def _resolution_from_request(request: ApprovalRequest) -> ApprovalResolution:
        """把数据库中的终态请求还原为审批裁决结果。"""
        approved = request.status == PromptStatus.APPROVED
        if request.status == PromptStatus.EXPIRED:
            reason = request.decision_reason or "approval timed out"
        elif request.status == PromptStatus.CANCELED:
            reason = request.decision_reason or "approval canceled"
        else:
            reason = request.decision_reason or (
                "approved" if approved else "rejected"
            )
        return ApprovalResolution(
            approved=approved,
            reason=reason,
            modified_args=request.modified_args,
            allow_in_session=request.allow_in_session,
        )
