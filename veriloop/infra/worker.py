"""VeriLoop 独立后台 Worker 启动入口。

启动方式：
    python -m veriloop.infra.worker

Worker 复用 WebRuntimeManager 的任务队列与处理器注册，持续消费持久化任务；
收到 SIGINT/SIGTERM 时优雅关闭 Worker 池并释放 SQLite 连接。
"""

from __future__ import annotations

import asyncio
import os
import signal
from pathlib import Path

from veriloop.web.server import WebRuntimeManager

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _default_data_dir() -> Path:
    configured = os.environ.get("VERILOOP_DATA_DIR", "").strip()
    return Path(configured) if configured else (_PROJECT_ROOT / "data")


async def run_worker(data_dir: Path | None = None) -> None:
    """启动后台 Worker 并等待终止信号。"""
    runtime = WebRuntimeManager(data_dir=data_dir or _default_data_dir())
    await runtime.job_queue.start_workers()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            # Windows 事件循环不支持 add_signal_handler，由 KeyboardInterrupt 兜底退出
            pass

    try:
        await stop_event.wait()
    finally:
        await runtime.job_queue.stop_workers()


def main() -> None:
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
