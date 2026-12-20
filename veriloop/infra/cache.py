"""生产级后端韧性组件：Redis/内存自适应缓存、滑动窗口限流、熔断器与 Prometheus 指标采集器。

设计要点：
1. 零运维降级：配置 `VERILOOP_REDIS_URL` 且安装 `redis` 时自动使用 Redis 异步客户端；
   未配置或连接不可用时透明降级为线程/协程安全的 `MemoryCacheBackend`（LRU + TTL），
   保证离线单测与单机开发 100% 开箱即用。
2. 滑动窗口限流（RateLimiter）：按 client/key 限制单位时间窗口内的最大请求数，防止突发流量打垮上游 LLM。
3. 三态熔断器（CircuitBreaker）：CLOSED -> OPEN -> HALF_OPEN，连续失败超过阈值自动快速失败/降级，
   冷却期后半开探测恢复。
4. 可观测指标（MetricsCollector）：记录计数器、仪表盘与分位数延迟（P50/P95/P99），支持 JSON 与 Prometheus 文本导出。
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections import OrderedDict, defaultdict, deque
from enum import Enum
from typing import Any, Awaitable, Callable, Protocol, TypeVar

T = TypeVar("T")


# ---------------------------------------------------------------------------
# 1. Cache Backend (Memory LRU+TTL / Optional Redis)
# ---------------------------------------------------------------------------


class CacheBackend(Protocol):
    async def get(self, key: str) -> Any | None: ...
    async def set(self, key: str, value: Any, *, ttl_sec: float = 300.0) -> None: ...
    async def delete(self, key: str) -> None: ...
    def stats(self) -> dict[str, Any]: ...


class MemoryCacheBackend:
    """进程内 LRU + TTL 异步缓存（Redis 不可用或离线模式下的默认实现）。"""

    def __init__(self, *, max_entries: int = 4096) -> None:
        self._max_entries = max(16, max_entries)
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = asyncio.Lock()
        self.hits = 0
        self.misses = 0

    async def get(self, key: str) -> Any | None:
        now = time.monotonic()
        async with self._lock:
            entry = self._store.get(key)
            if entry is None:
                self.misses += 1
                return None
            expires_at, val = entry
            if expires_at > 0 and now >= expires_at:
                self._store.pop(key, None)
                self.misses += 1
                return None
            self._store.move_to_end(key)
            self.hits += 1
            return val

    async def set(self, key: str, value: Any, *, ttl_sec: float = 300.0) -> None:
        expires_at = time.monotonic() + ttl_sec if ttl_sec > 0 else 0.0
        async with self._lock:
            self._store[key] = (expires_at, value)
            self._store.move_to_end(key)
            while len(self._store) > self._max_entries:
                self._store.popitem(last=False)

    async def delete(self, key: str) -> None:
        async with self._lock:
            self._store.pop(key, None)

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "backend": "memory",
            "entries": len(self._store),
            "max_entries": self._max_entries,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
        }


class RedisCacheBackend:
    """基于 `redis.asyncio` 的分布式缓存，异常时自动降级到本地内存兜底。"""

    def __init__(self, redis_url: str, *, key_prefix: str = "veriloop:") -> None:
        import redis.asyncio as aioredis  # type: ignore[import-not-found]

        self._redis = aioredis.from_url(redis_url, decode_responses=True)
        self._prefix = key_prefix
        self._fallback = MemoryCacheBackend()
        self.hits = 0
        self.misses = 0
        self.fallback_count = 0

    async def get(self, key: str) -> Any | None:
        try:
            raw = await self._redis.get(f"{self._prefix}{key}")
            if raw is None:
                self.misses += 1
                return None
            self.hits += 1
            return json.loads(raw)
        except Exception:
            self.fallback_count += 1
            return await self._fallback.get(key)

    async def set(self, key: str, value: Any, *, ttl_sec: float = 300.0) -> None:
        try:
            payload = json.dumps(value, ensure_ascii=False, default=str)
            ex = max(1, int(ttl_sec)) if ttl_sec > 0 else None
            await self._redis.set(f"{self._prefix}{key}", payload, ex=ex)
        except Exception:
            self.fallback_count += 1
            await self._fallback.set(key, value, ttl_sec=ttl_sec)

    async def delete(self, key: str) -> None:
        try:
            await self._redis.delete(f"{self._prefix}{key}")
        except Exception:
            await self._fallback.delete(key)

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "backend": "redis",
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total > 0 else 0.0,
            "fallback_count": self.fallback_count,
        }


def build_cache_backend(redis_url: str = "", *, max_entries: int = 4096) -> CacheBackend:
    """根据配置构造缓存实例：优先 Redis，未配置或未安装驱动时降级为 MemoryCacheBackend。"""
    if redis_url.strip():
        try:
            return RedisCacheBackend(redis_url.strip())
        except Exception:
            pass
    return MemoryCacheBackend(max_entries=max_entries)


# ---------------------------------------------------------------------------
# 2. Sliding-Window Rate Limiter
# ---------------------------------------------------------------------------


class RateLimiter:
    """基于滑动时间窗口的轻量 API 限流器（按 client_id / route 维度控制突发流量）。"""

    def __init__(self, *, max_requests: int = 60, window_sec: float = 60.0) -> None:
        self.max_requests = max(1, max_requests)
        self.window_sec = max(0.1, window_sec)
        self._buckets: dict[str, deque[float]] = defaultdict(deque)
        self._lock = asyncio.Lock()
        self.allowed_total = 0
        self.rejected_total = 0

    async def allow(self, key: str) -> tuple[bool, int]:
        """检查是否放行；返回 `(allowed, remaining_quota)`。"""
        now = time.monotonic()
        cutoff = now - self.window_sec
        async with self._lock:
            q = self._buckets[key]
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                self.rejected_total += 1
                return False, 0
            q.append(now)
            self.allowed_total += 1
            return True, max(0, self.max_requests - len(q))

    def stats(self) -> dict[str, Any]:
        return {
            "max_requests": self.max_requests,
            "window_sec": self.window_sec,
            "allowed_total": self.allowed_total,
            "rejected_total": self.rejected_total,
        }


# ---------------------------------------------------------------------------
# 3. Three-State Circuit Breaker
# ---------------------------------------------------------------------------


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitOpenError(RuntimeError):
    """熔断器处于 OPEN 状态时快速失败抛出的异常。"""


class CircuitBreaker:
    """服务级三态熔断器（CLOSED -> OPEN -> HALF_OPEN），保护上游 LLM / Embedding / Rerank 链路。"""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        recovery_timeout_sec: float = 30.0,
    ) -> None:
        self.name = name
        self.failure_threshold = max(1, failure_threshold)
        self.recovery_timeout_sec = max(0.1, recovery_timeout_sec)
        self._state = CircuitState.CLOSED
        self._consecutive_failures = 0
        self._opened_at = 0.0
        self._total_calls = 0
        self._total_failures = 0
        self._total_short_circuits = 0

    @property
    def state(self) -> CircuitState:
        if self._state == CircuitState.OPEN:
            if (time.monotonic() - self._opened_at) >= self.recovery_timeout_sec:
                return CircuitState.HALF_OPEN
        return self._state

    def allow_request(self) -> bool:
        cur = self.state
        if cur == CircuitState.OPEN:
            self._total_short_circuits += 1
            return False
        if cur == CircuitState.HALF_OPEN:
            self._state = CircuitState.HALF_OPEN
        return True

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._state = CircuitState.CLOSED

    def record_failure(self) -> None:
        self._total_failures += 1
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.failure_threshold:
            self._state = CircuitState.OPEN
            self._opened_at = time.monotonic()

    async def call(self, fn: Callable[[], Awaitable[T]]) -> T:
        self._total_calls += 1
        if not self.allow_request():
            raise CircuitOpenError(f"Circuit breaker '{self.name}' is OPEN")
        try:
            result = await fn()
            self.record_success()
            return result
        except Exception:
            self.record_failure()
            raise

    def stats(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state.value,
            "consecutive_failures": self._consecutive_failures,
            "failure_threshold": self.failure_threshold,
            "total_calls": self._total_calls,
            "total_failures": self._total_failures,
            "total_short_circuits": self._total_short_circuits,
        }


# ---------------------------------------------------------------------------
# 4. Prometheus-Compatible Metrics Collector
# ---------------------------------------------------------------------------


def _percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = int(math.ceil(len(sorted_vals) * p)) - 1
    idx = max(0, min(idx, len(sorted_vals) - 1))
    return round(sorted_vals[idx], 2)


class MetricsCollector:
    """轻量指标采集器：统计请求数、错误数、延迟分位数（P50/P95/P99）并支持 Prometheus 文本导出。"""

    def __init__(self, *, max_samples_per_metric: int = 2000) -> None:
        self._max_samples = max_samples_per_metric
        self._counters: dict[str, int] = defaultdict(int)
        self._latencies: dict[str, deque[float]] = defaultdict(
            lambda: deque(maxlen=self._max_samples)
        )
        self._started_at = time.time()

    def inc(self, name: str, value: int = 1) -> None:
        self._counters[name] += value

    def observe_latency(self, name: str, latency_ms: float) -> None:
        self._latencies[name].append(float(latency_ms))

    def snapshot(self) -> dict[str, Any]:
        latency_summary: dict[str, dict[str, Any]] = {}
        for name, vals in self._latencies.items():
            ordered = sorted(vals)
            latency_summary[name] = {
                "count": len(ordered),
                "avg_ms": round(sum(ordered) / len(ordered), 2) if ordered else 0.0,
                "p50_ms": _percentile(ordered, 0.50),
                "p95_ms": _percentile(ordered, 0.95),
                "p99_ms": _percentile(ordered, 0.99),
            }
        return {
            "uptime_sec": round(time.time() - self._started_at, 1),
            "counters": dict(self._counters),
            "latencies": latency_summary,
        }

    def render_prometheus(self) -> str:
        """导出标准 Prometheus 文本格式，便于直接对接 Grafana / Prometheus 抓取。"""
        snap = self.snapshot()
        lines: list[str] = [
            "# HELP veriloop_uptime_seconds Process uptime in seconds",
            "# TYPE veriloop_uptime_seconds gauge",
            f"veriloop_uptime_seconds {snap['uptime_sec']}",
        ]
        for name, val in sorted(snap["counters"].items()):
            safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
            lines.append(f"# TYPE veriloop_{safe}_total counter")
            lines.append(f"veriloop_{safe}_total {val}")
        for name, stats in sorted(snap["latencies"].items()):
            safe = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
            lines.append(f"# TYPE veriloop_{safe}_ms summary")
            lines.append(f'veriloop_{safe}_ms{{quantile="0.5"}} {stats["p50_ms"]}')
            lines.append(f'veriloop_{safe}_ms{{quantile="0.95"}} {stats["p95_ms"]}')
            lines.append(f'veriloop_{safe}_ms{{quantile="0.99"}} {stats["p99_ms"]}')
            lines.append(f"veriloop_{safe}_ms_count {stats['count']}")
        return "\n".join(lines) + "\n"
