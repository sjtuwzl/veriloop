"""持久化异步任务队列与 Worker 池（AsyncJobQueue）。

设计要点（对标生产消息队列与异步任务平台）：
1. 幂等提交（Idempotency-Key）：重复提交相同 key 直接返回已有 JobRecord，防止网络重试导致重复入库或重复计费。
2. 完整任务状态机：QUEUED -> RUNNING -> SUCCEEDED / RETRYING -> DEAD_LETTER（达到最大重试次数转入死信状态）。
3. 指数退避重试：瞬时故障按 `base_retry_delay_sec * (2 ** (attempts - 1))` 自动重试。
4. 持久化状态：所有任务元数据与结果落盘 SQLite `async_jobs` 表，支持随时按 `job_id` 查询或按状态统计。
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, Field

JobHandler = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    RETRYING = "retrying"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    DEAD_LETTER = "dead_letter"


class JobRecord(BaseModel):
    job_id: str
    job_type: str
    kb_id: str = "default"
    idempotency_key: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    status: JobStatus = JobStatus.QUEUED
    attempts: int = 0
    max_retries: int = 2
    result: dict[str, Any] | None = None
    error: str | None = None
    duration_ms: float = 0.0
    created_at: str = ""
    updated_at: str = ""


_JOBS_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS async_jobs (
    job_id TEXT PRIMARY KEY,
    job_type TEXT NOT NULL,
    kb_id TEXT NOT NULL DEFAULT 'default',
    idempotency_key TEXT UNIQUE,
    payload_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'queued',
    attempts INTEGER NOT NULL DEFAULT 0,
    max_retries INTEGER NOT NULL DEFAULT 2,
    result_json TEXT,
    error TEXT,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_async_jobs_status
    ON async_jobs(status, created_at DESC);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


class AsyncJobQueue:
    """支持幂等、并发 Worker、指数退避重试与死信状态的持久化异步任务队列。"""

    def __init__(
        self,
        db_path: str | Path,
        *,
        concurrency: int = 4,
        base_retry_delay_sec: float = 0.05,
    ) -> None:
        self._db_path = Path(db_path)
        self._concurrency = max(1, concurrency)
        self._base_retry_delay_sec = max(0.001, base_retry_delay_sec)
        self._db_lock = asyncio.Lock()
        self._conn: sqlite3.Connection | None = None
        self._queue: asyncio.Queue[str] = asyncio.Queue()
        self._handlers: dict[str, JobHandler] = {}
        self._workers: list[asyncio.Task[None]] = []
        self._running = False

    def register_handler(self, job_type: str, handler: JobHandler) -> None:
        self._handlers[job_type] = handler

    async def init_db(self) -> None:
        async with self._db_lock:
            await asyncio.to_thread(self._init_sync)

    def _init_sync(self) -> None:
        conn = self._get_conn()
        conn.executescript(_JOBS_SCHEMA_SQL)
        conn.commit()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            db_str = str(self._db_path)
            if db_str == ":memory:":
                conn = sqlite3.connect(":memory:", timeout=30.0, check_same_thread=False)
            else:
                self._db_path.parent.mkdir(parents=True, exist_ok=True)
                conn = sqlite3.connect(db_str, timeout=30.0, check_same_thread=False)
                conn.execute("PRAGMA journal_mode=WAL")
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.executescript(_JOBS_SCHEMA_SQL)
            conn.commit()
            self._conn = conn
        return self._conn

    async def start_workers(self) -> None:
        await self.init_db()
        if self._running:
            return
        self._running = True
        for idx in range(self._concurrency):
            task = asyncio.create_task(self._worker_loop(idx), name=f"veriloop-worker-{idx}")
            self._workers.append(task)

    async def stop_workers(self) -> None:
        self._running = False
        for task in self._workers:
            task.cancel()
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        async with self._db_lock:
            if self._conn is not None:
                await asyncio.to_thread(self._conn.close)
                self._conn = None

    async def submit(
        self,
        job_type: str,
        payload: dict[str, Any],
        *,
        kb_id: str = "default",
        idempotency_key: str | None = None,
        max_retries: int = 2,
    ) -> tuple[JobRecord, bool]:
        """提交异步任务，返回 `(JobRecord, deduplicated)`。"""
        await self.init_db()
        clean_key = idempotency_key.strip() if idempotency_key else None
        async with self._db_lock:
            record, deduplicated = await asyncio.to_thread(
                self._submit_sync,
                job_type,
                payload,
                kb_id,
                clean_key,
                max(0, max_retries),
            )
        if not deduplicated:
            await self._queue.put(record.job_id)
        return record, deduplicated

    def _submit_sync(
        self,
        job_type: str,
        payload: dict[str, Any],
        kb_id: str,
        idempotency_key: str | None,
        max_retries: int,
    ) -> tuple[JobRecord, bool]:
        conn = self._get_conn()
        if idempotency_key:
            existing = conn.execute(
                "SELECT * FROM async_jobs WHERE idempotency_key = ?",
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                return self._row_to_record(existing), True

        now = _utc_now_iso()
        job_id = f"job-{uuid.uuid4().hex[:12]}"
        with conn:
            conn.execute(
                """
                INSERT INTO async_jobs
                    (job_id, job_type, kb_id, idempotency_key, payload_json,
                     status, attempts, max_retries, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    job_id,
                    job_type,
                    kb_id,
                    idempotency_key,
                    json.dumps(payload, ensure_ascii=False, default=str),
                    JobStatus.QUEUED.value,
                    max_retries,
                    now,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM async_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_record(row), False

    async def get_job(self, job_id: str) -> JobRecord | None:
        await self.init_db()
        async with self._db_lock:
            return await asyncio.to_thread(self._get_job_sync, job_id)

    def _get_job_sync(self, job_id: str) -> JobRecord | None:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM async_jobs WHERE job_id = ?", (job_id,)).fetchone()
        return self._row_to_record(row) if row is not None else None

    async def list_jobs(self, *, limit: int = 50, status: JobStatus | None = None) -> list[JobRecord]:
        await self.init_db()
        async with self._db_lock:
            return await asyncio.to_thread(self._list_jobs_sync, limit, status)

    def _list_jobs_sync(self, limit: int, status: JobStatus | None) -> list[JobRecord]:
        conn = self._get_conn()
        if status is not None:
            rows = conn.execute(
                "SELECT * FROM async_jobs WHERE status = ? ORDER BY created_at DESC LIMIT ?",
                (status.value, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM async_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_record(r) for r in rows]

    async def wait_until_idle(self, *, timeout_sec: float = 30.0) -> None:
        await asyncio.wait_for(self._queue.join(), timeout=timeout_sec)

    async def stats(self) -> dict[str, Any]:
        await self.init_db()
        async with self._db_lock:
            counts = await asyncio.to_thread(self._status_counts_sync)
        return {
            "concurrency": self._concurrency,
            "workers_running": len(self._workers),
            "pending_in_queue": self._queue.qsize(),
            "status_counts": counts,
        }

    def _status_counts_sync(self) -> dict[str, int]:
        conn = self._get_conn()
        rows = conn.execute(
            "SELECT status, COUNT(*) AS cnt FROM async_jobs GROUP BY status"
        ).fetchall()
        return {row["status"]: int(row["cnt"]) for row in rows}

    async def _update_job(
        self,
        job_id: str,
        *,
        status: JobStatus,
        attempts: int,
        result: dict[str, Any] | None = None,
        error: str | None = None,
        duration_ms: float | None = None,
    ) -> None:
        async with self._db_lock:
            await asyncio.to_thread(
                self._update_job_sync,
                job_id,
                status,
                attempts,
                result,
                error,
                duration_ms,
            )

    def _update_job_sync(
        self,
        job_id: str,
        status: JobStatus,
        attempts: int,
        result: dict[str, Any] | None,
        error: str | None,
        duration_ms: float | None,
    ) -> None:
        conn = self._get_conn()
        now = _utc_now_iso()
        with conn:
            conn.execute(
                """
                UPDATE async_jobs
                SET status = ?,
                    attempts = ?,
                    result_json = COALESCE(?, result_json),
                    error = ?,
                    duration_ms = COALESCE(?, duration_ms),
                    updated_at = ?
                WHERE job_id = ?
                """,
                (
                    status.value,
                    attempts,
                    json.dumps(result, ensure_ascii=False, default=str) if result is not None else None,
                    error,
                    duration_ms,
                    now,
                    job_id,
                ),
            )

    async def _worker_loop(self, worker_idx: int) -> None:
        while self._running:
            job_id = await self._queue.get()
            try:
                await self._execute_job(job_id)
            finally:
                self._queue.task_done()

    async def _execute_job(self, job_id: str) -> None:
        record = await self.get_job(job_id)
        if record is None:
            return

        handler = self._handlers.get(record.job_type)
        if handler is None:
            await self._update_job(
                job_id,
                status=JobStatus.FAILED,
                attempts=record.attempts + 1,
                error=f"No handler registered for job_type='{record.job_type}'",
            )
            return

        attempts = record.attempts + 1
        t0 = time.perf_counter()
        await self._update_job(job_id, status=JobStatus.RUNNING, attempts=attempts, error=None)

        try:
            res = await handler(record.payload)
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            await self._update_job(
                job_id,
                status=JobStatus.SUCCEEDED,
                attempts=attempts,
                result=res,
                error=None,
                duration_ms=elapsed_ms,
            )
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            err_msg = f"{type(exc).__name__}: {exc}"
            if attempts <= record.max_retries:
                await self._update_job(
                    job_id,
                    status=JobStatus.RETRYING,
                    attempts=attempts,
                    error=err_msg,
                    duration_ms=elapsed_ms,
                )
                delay = self._base_retry_delay_sec * (2 ** (attempts - 1))
                await asyncio.sleep(delay)
                await self._queue.put(job_id)
            else:
                await self._update_job(
                    job_id,
                    status=JobStatus.DEAD_LETTER,
                    attempts=attempts,
                    error=err_msg,
                    duration_ms=elapsed_ms,
                )

    @staticmethod
    def _row_to_record(row: sqlite3.Row) -> JobRecord:
        try:
            payload = json.loads(row["payload_json"] or "{}")
        except (TypeError, ValueError):
            payload = {}
        result = None
        if row["result_json"]:
            try:
                result = json.loads(row["result_json"])
            except (TypeError, ValueError):
                result = None
        return JobRecord(
            job_id=row["job_id"],
            job_type=row["job_type"],
            kb_id=row["kb_id"],
            idempotency_key=row["idempotency_key"],
            payload=payload if isinstance(payload, dict) else {},
            status=JobStatus(row["status"]),
            attempts=int(row["attempts"] or 0),
            max_retries=int(row["max_retries"] or 0),
            result=result if isinstance(result, dict) else None,
            error=row["error"],
            duration_ms=float(row["duration_ms"] or 0.0),
            created_at=row["created_at"] or "",
            updated_at=row["updated_at"] or "",
        )
