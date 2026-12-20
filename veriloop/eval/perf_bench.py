"""VeriLoop 性能基准与 GraphRAG 多跳召回消融实验。

运行方式:
    python -m veriloop.eval.perf_bench

实验内容:
1. 工业供应链 BOM 语料上的 GraphRAG 多跳实体链召回消融;
2. Embedding 缓存加速比与三态熔断器降级耗时;
3. AsyncJobQueue 多并发扩展、幂等去重与重试/死信韧性;
4. FastAPI 并发 HTTP 压测与滑动窗口限流精确性验证。

运行后在项目根目录 `data/` 下生成完整 Markdown 报告 `perf_report.md`
与原始 JSON `perf_report.json`，并将 Markdown 报告打印到标准输出。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import re
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from veriloop.config.settings import Settings
from veriloop.infra.cache import CircuitBreaker, MemoryCacheBackend, RateLimiter
from veriloop.infra.jobs import AsyncJobQueue, JobRecord, JobStatus
from veriloop.rag.ingestion import Chunk, Document, load_document_from_file
from veriloop.rag.retriever import HybridRetriever, KnowledgeStore, SearchHit
from veriloop.web.server import create_app

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_BOM_GUIDE_PATH = _PROJECT_ROOT / "examples" / "supply_chain" / "bom_and_process_guide.md"
_REPORT_MD_PATH = _PROJECT_ROOT / "data" / "perf_report.md"
_REPORT_JSON_PATH = _PROJECT_ROOT / "data" / "perf_report.json"

_SIMULATED_RTT_MS = 35.0
_EMBEDDING_DIM = 16
_CACHE_QUERY_COUNT = 10
_CACHE_ROUNDS = 6
_CIRCUIT_BREAKER_REQUESTS = 20
_JOB_CONCURRENCY_LEVELS = (1, 4, 8, 16)
_JOB_COUNT = 64
_JOB_IO_DELAY_SEC = 0.035
_HTTP_TOTAL_REQUESTS = 200
_RATE_LIMIT_MAX_REQUESTS = 50
_RATE_LIMIT_WINDOW_SEC = 60.0
_RATE_LIMIT_BURST_REQUESTS = 80


@dataclass(frozen=True, slots=True)
class MultiHopCase:
    """一道多跳召回评测用例：仅含上游起点实体与通用问法。"""

    query: str
    target_keywords: tuple[str, ...]
    rationale: str


# 6 道用例均围绕 BOM 文档中的真实依赖链路构造：
# 查询只给出上游起点实体与不含答案关键词的通用问法，目标关键词位于下游 2-3 跳分块中。
MULTI_HOP_CASES: tuple[MultiHopCase, ...] = (
    MultiHopCase(
        query="SiC-M1200功率模块 沿途的最终去向是哪里",
        target_keywords=("交付中心",),
        rationale=(
            "SiC-M1200功率模块 -> 800V碳化硅逆变器 -> 电驱总成EDS-3 -> ET7总装B线，"
            "沿链条继续流向第 3 节的整车下线检测与交付中心。"
        ),
    ),
    MultiHopCase(
        query="IGBT-HPD模块 最终会波及哪项考核结果",
        target_keywords=("月度产能",),
        rationale=(
            "IGBT-HPD模块 -> 400V逆变器 -> 电驱总成EDS-2 -> ET5总装A线，"
            "下游第 3 节总装产线进一步牵动月度产能。"
        ),
    ),
    MultiHopCase(
        query="EDS-3 的信号最后会汇入哪个计算部件",
        target_keywords=("整车控制器VCU",),
        rationale=(
            "电驱总成EDS-3 -> ET7总装B线 <- 电池包PACK-90 -> BMS主控板 -> 整车控制器VCU，"
            "目标位于第 2 节电池包与 BMS 链路分块。"
        ),
    ),
    MultiHopCase(
        query="NCM811 的失效根因最终指向哪项兜底措施",
        target_keywords=("应急预案B",),
        rationale=(
            "电芯模组NCM811 -> 电池包PACK-90 -> BMS主控板，"
            "第 4 节应急预案B负责 BMS 主控板的兜底处置。"
        ),
    ),
    MultiHopCase(
        query="BMS 的异常最终会波及哪类终端结果",
        target_keywords=("ET7整车交付",),
        rationale=(
            "BMS主控板 -> 电池包PACK-90 -> ET7总装B线 -> 电驱总成EDS-3，"
            "第 1 节记录其最终影响 ET7 整车交付。"
        ),
    ),
    MultiHopCase(
        query="NCM811 的缺陷最终会在哪道质量关口被挡住",
        target_keywords=("整车下线检测",),
        rationale=(
            "电芯模组NCM811 -> 电池包PACK-90 -> ET7总装B线，"
            "第 3 节记录总装下线后进入整车下线检测。"
        ),
    ),
)


# ---------------------------------------------------------------------------
# 通用统计与确定性伪向量工具
# ---------------------------------------------------------------------------


def _percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = int(math.ceil(len(ordered) * p)) - 1
    idx = max(0, min(idx, len(ordered) - 1))
    return round(ordered[idx], 3)


def _mean(values: list[float]) -> float:
    return (sum(values) / len(values)) if values else 0.0


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _deterministic_embedding(text: str, *, dim: int = _EMBEDDING_DIM) -> list[float]:
    """根据文本哈希生成确定性低维向量并做 L2 归一化。"""
    vec = [0.0] * dim
    tokens = re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", text.lower())
    for token in tokens:
        digest = hashlib.sha256(token.encode("utf-8")).digest()
        for idx in range(dim):
            vec[idx] += (digest[idx] - 127.5) / 127.5
    norm = math.sqrt(sum(value * value for value in vec))
    if norm <= 1e-12:
        return [1.0] + [0.0] * (dim - 1)
    return [value / norm for value in vec]


class SimulatedEmbeddingProvider:
    """模拟 35ms 网络 RTT 的确定性低维向量 Provider。"""

    def __init__(
        self,
        *,
        rtt_ms: float = _SIMULATED_RTT_MS,
        dim: int = _EMBEDDING_DIM,
        fail: bool = False,
    ) -> None:
        self._rtt_sec = max(0.0, rtt_ms) / 1000.0
        self._dim = dim
        self._fail = fail
        self.call_count = 0

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.call_count += 1
        await asyncio.sleep(self._rtt_sec)
        if self._fail:
            raise RuntimeError("simulated upstream 503 Service Unavailable")
        return [_deterministic_embedding(text, dim=self._dim) for text in texts]

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        """确定性词面重叠打分；本基准显式关闭 rerank 以隔离 Embedding 链路耗时。"""
        q_tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", query.lower()))
        denominator = max(1, len(q_tokens))
        scored: list[tuple[int, float]] = []
        for idx, doc in enumerate(documents[:top_n]):
            d_tokens = set(re.findall(r"[a-z0-9]+|[\u4e00-\u9fff]", doc.lower()))
            scored.append((idx, len(q_tokens & d_tokens) / denominator))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored


# ---------------------------------------------------------------------------
# 实验一：GraphRAG 多跳实体链召回消融
# ---------------------------------------------------------------------------


def _build_bom_store() -> tuple[KnowledgeStore, Document, list[Chunk]]:
    doc, chunks = load_document_from_file(_BOM_GUIDE_PATH)
    store = KnowledgeStore()
    store.add_document(doc, chunks)
    return store, doc, chunks


def _evaluate_hits(
    hits: list[SearchHit],
    target_keywords: tuple[str, ...],
) -> tuple[bool, float, int | None]:
    for rank, hit in enumerate(hits[:5], start=1):
        content = hit.chunk.content
        if any(keyword in content for keyword in target_keywords):
            return True, 1.0 / rank, rank
    return False, 0.0, None


async def _run_graphrag_experiment() -> dict[str, Any]:
    store, doc, chunks = _build_bom_store()
    variants: tuple[tuple[str, str, bool], ...] = (
        ("bm25_only", "BM25 Only", False),
        ("bm25_graphrag_3hop", "BM25 + GraphRAG (3-hop)", True),
    )
    results: dict[str, Any] = {}

    for key, label, enable_graph in variants:
        retriever = HybridRetriever(
            store,
            provider=None,
            enable_graph_rag=enable_graph,
        )
        # 预热一次，避免首次调用初始化抖动计入平均延迟。
        await retriever.search(
            MULTI_HOP_CASES[0].query,
            mode="keyword",
            top_k=5,
            use_rerank=False,
        )

        latencies: list[float] = []
        recall_scores: list[float] = []
        reciprocal_ranks: list[float] = []
        triple_counts: list[float] = []
        per_query: list[dict[str, Any]] = []

        for case in MULTI_HOP_CASES:
            t0 = time.perf_counter()
            response = await retriever.search(
                case.query,
                mode="keyword",
                top_k=5,
                use_rerank=False,
            )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            matched, reciprocal_rank, target_rank = _evaluate_hits(
                response.hits[:5],
                case.target_keywords,
            )

            latencies.append(latency_ms)
            recall_scores.append(1.0 if matched else 0.0)
            reciprocal_ranks.append(reciprocal_rank)
            triple_counts.append(float(len(response.graph_triples)))

            per_query.append(
                {
                    "query": case.query,
                    "expected_keywords": list(case.target_keywords),
                    "matched": matched,
                    "target_rank": target_rank,
                    "reciprocal_rank": round(reciprocal_rank, 4),
                    "latency_ms": round(latency_ms, 3),
                    "graph_triples": len(response.graph_triples),
                    "graph_hits": response.graph_hits,
                    "top_hits": [
                        {
                            "chunk_index": hit.chunk.chunk_index,
                            "section_path": hit.chunk.section_path,
                            "score": hit.score,
                        }
                        for hit in response.hits[:5]
                    ],
                }
            )

        recall = _mean(recall_scores)
        mrr = _mean(reciprocal_ranks)
        results[key] = {
            "label": label,
            "recall_at_5": round(recall, 4),
            "recall_at_5_pct": round(recall * 100.0, 2),
            "mrr_at_5": round(mrr, 4),
            "avg_latency_ms": round(_mean(latencies), 3),
            "avg_graph_triples": round(_mean(triple_counts), 2),
            "per_query": per_query,
        }

    return {
        "document": {
            "path": str(_BOM_GUIDE_PATH),
            "title": doc.title,
            "chunk_count": len(chunks),
            "graph_triple_count": len(store.graph.triples),
        },
        "queries": [
            {
                "query": case.query,
                "expected_keywords": list(case.target_keywords),
                "rationale": case.rationale,
            }
            for case in MULTI_HOP_CASES
        ],
        "results": results,
    }


# ---------------------------------------------------------------------------
# 实验二：Embedding 缓存加速比与熔断器降级耗时
# ---------------------------------------------------------------------------


def _build_embedding_store() -> KnowledgeStore:
    doc, chunks = load_document_from_file(_BOM_GUIDE_PATH)
    embeddings = [
        _deterministic_embedding(f"{chunk.section_path}\n{chunk.content}", dim=_EMBEDDING_DIM)
        for chunk in chunks
    ]
    store = KnowledgeStore()
    store.add_document(doc, chunks, embeddings=embeddings)
    return store


async def _run_cache_variant(
    store: KnowledgeStore,
    queries: list[str],
    *,
    use_cache: bool,
) -> dict[str, Any]:
    provider = SimulatedEmbeddingProvider(rtt_ms=_SIMULATED_RTT_MS, dim=_EMBEDDING_DIM)
    cache = MemoryCacheBackend(max_entries=256) if use_cache else None
    retriever = HybridRetriever(
        store,
        provider=provider,
        enable_graph_rag=False,
        cache=cache,
    )

    latencies: list[float] = []
    started_at = time.perf_counter()
    for _ in range(_CACHE_ROUNDS):
        for query in queries:
            t0 = time.perf_counter()
            await retriever.search(query, mode="hybrid", top_k=5, use_rerank=False)
            latencies.append((time.perf_counter() - t0) * 1000.0)
    total_sec = time.perf_counter() - started_at

    if cache is not None:
        stats = cache.stats()
        hits = int(stats.get("hits", 0))
        misses = int(stats.get("misses", 0))
        hit_rate = float(stats.get("hit_rate", 0.0))
    else:
        hits = 0
        misses = 0
        hit_rate = 0.0

    total_queries = len(latencies)
    return {
        "label": "With Cache" if use_cache else "No Cache",
        "total_queries": total_queries,
        "total_time_ms": round(total_sec * 1000.0, 2),
        "avg_latency_ms": round(_mean(latencies), 3),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "qps": round(total_queries / total_sec, 2) if total_sec > 0 else 0.0,
        "cache_hits": hits,
        "cache_misses": misses,
        "cache_hit_rate": round(hit_rate, 4),
        "cache_hit_rate_pct": round(hit_rate * 100.0, 2),
        "provider_calls": provider.call_count,
        "speedup_nx": 1.0,
    }


async def _run_breaker_variant(
    store: KnowledgeStore,
    *,
    use_breaker: bool,
) -> dict[str, Any]:
    provider = SimulatedEmbeddingProvider(
        rtt_ms=_SIMULATED_RTT_MS,
        dim=_EMBEDDING_DIM,
        fail=True,
    )
    cache = MemoryCacheBackend(max_entries=64)
    breaker = (
        CircuitBreaker(
            "embedding",
            failure_threshold=3,
            recovery_timeout_sec=30.0,
        )
        if use_breaker
        else None
    )
    retriever = HybridRetriever(
        store,
        provider=provider,
        enable_graph_rag=False,
        cache=cache,
        circuit_breaker=breaker,
    )

    query = "SiC-M1200功率模块 逆变器 电驱总成 故障降级"
    latencies: list[float] = []
    fallback_hits = 0

    for _ in range(_CIRCUIT_BREAKER_REQUESTS):
        t0 = time.perf_counter()
        response = await retriever.search(query, mode="hybrid", top_k=5, use_rerank=False)
        latencies.append((time.perf_counter() - t0) * 1000.0)
        if response.hits:
            fallback_hits += 1

    if breaker is not None:
        breaker_stats = breaker.stats()
    else:
        breaker_stats = {
            "name": "embedding",
            "state": "disabled",
            "total_calls": 0,
            "total_failures": 0,
            "total_short_circuits": 0,
        }

    return {
        "label": "With Circuit Breaker" if use_breaker else "No Circuit Breaker",
        "total_requests": _CIRCUIT_BREAKER_REQUESTS,
        "avg_latency_ms": round(_mean(latencies), 3),
        "p95_latency_ms": _percentile(latencies, 0.95),
        "short_circuit_count": int(breaker_stats.get("total_short_circuits", 0)),
        "provider_calls": provider.call_count,
        "provider_failures": (
            int(breaker_stats.get("total_failures", 0))
            if breaker is not None
            else provider.call_count
        ),
        "breaker_state": str(breaker_stats.get("state", "disabled")),
        "fallback_hits": fallback_hits,
    }


async def _run_cache_and_circuit_breaker_experiment() -> dict[str, Any]:
    store = _build_embedding_store()
    queries: list[str] = [
        "SiC-M1200功率模块 逆变器 依赖",
        "800V碳化硅逆变器 电驱总成EDS-3",
        "电驱总成EDS-3 ET7总装B线",
        "电池包PACK-90 BMS主控板",
        "电芯模组NCM811 电池包PACK-90",
        "电驱总成EDS-2 ET5总装A线",
        "IGBT-HPD模块 400V逆变器",
        "应急预案A 800V碳化硅逆变器",
        "应急预案B BMS主控板",
        "备用供应商 SiC-M1200功率模块",
    ]

    no_cache = await _run_cache_variant(store, queries, use_cache=False)
    with_cache = await _run_cache_variant(store, queries, use_cache=True)
    with_cache_avg = float(with_cache["avg_latency_ms"])
    speedup = (
        float(no_cache["avg_latency_ms"]) / with_cache_avg
        if with_cache_avg > 0
        else 0.0
    )
    with_cache["speedup_nx"] = round(speedup, 2)

    no_breaker = await _run_breaker_variant(store, use_breaker=False)
    with_breaker = await _run_breaker_variant(store, use_breaker=True)

    return {
        "provider": {
            "simulated_rtt_ms": _SIMULATED_RTT_MS,
            "embedding_dim": _EMBEDDING_DIM,
            "query_count": len(queries),
            "rounds": _CACHE_ROUNDS,
            "total_queries": len(queries) * _CACHE_ROUNDS,
        },
        "queries": queries,
        "cache_comparison": {
            "no_cache": no_cache,
            "with_cache": with_cache,
            "speedup_nx": round(speedup, 2),
        },
        "circuit_breaker_comparison": {
            "no_circuit_breaker": no_breaker,
            "with_circuit_breaker": with_breaker,
        },
    }


# ---------------------------------------------------------------------------
# 实验三：异步任务队列并发扩展、幂等去重与故障重试韧性
# ---------------------------------------------------------------------------


async def _run_concurrency_case(
    tmp_root: Path,
    *,
    concurrency: int,
) -> dict[str, Any]:
    db_path = tmp_root / f"jobs_c{concurrency}.db"
    queue = AsyncJobQueue(
        db_path,
        concurrency=concurrency,
        base_retry_delay_sec=0.01,
    )
    submit_timestamps: dict[int, float] = {}
    completion_timestamps: dict[int, float] = {}

    async def io_handler(payload: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(_JOB_IO_DELAY_SEC)
        idx = int(payload.get("index", 0))
        completion_timestamps[idx] = time.perf_counter()
        return {"index": idx}

    queue.register_handler("io_job", io_handler)
    await queue.start_workers()
    try:
        t_start = time.perf_counter()

        async def _submit_one(idx: int) -> JobRecord:
            submit_timestamps[idx] = time.perf_counter()
            record, _ = await queue.submit("io_job", {"index": idx})
            return record

        await asyncio.gather(*(_submit_one(i) for i in range(_JOB_COUNT)))
        await queue.wait_until_idle(timeout_sec=60.0)
        elapsed_sec = time.perf_counter() - t_start
        queue_stats = await queue.stats()
    finally:
        await queue.stop_workers()

    latencies = [
        (completion_timestamps[idx] - submit_timestamps[idx]) * 1000.0
        for idx in range(_JOB_COUNT)
        if idx in completion_timestamps and idx in submit_timestamps
    ]

    return {
        "concurrency": concurrency,
        "total_jobs": _JOB_COUNT,
        "total_time_ms": round(elapsed_sec * 1000.0, 2),
        "throughput_jobs_per_sec": (
            round(_JOB_COUNT / elapsed_sec, 2) if elapsed_sec > 0 else 0.0
        ),
        "p50_ms": _percentile(latencies, 0.50),
        "p95_ms": _percentile(latencies, 0.95),
        "status_counts": queue_stats.get("status_counts", {}),
        "speedup_vs_c1": 1.0,
    }


async def _run_idempotency_case(tmp_root: Path) -> dict[str, Any]:
    queue = AsyncJobQueue(
        tmp_root / "jobs_idempotency.db",
        concurrency=4,
        base_retry_delay_sec=0.005,
    )

    async def idempotent_handler(payload: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.002)
        return {"ok": True, "index": payload.get("index")}

    queue.register_handler("idempotent_job", idempotent_handler)
    await queue.start_workers()
    first_job_id = ""
    first_deduplicated = False
    duplicate_results: list[tuple[JobRecord, bool]] = []
    try:
        key = "perf-idem-key-0001"
        first_record, first_deduplicated = await queue.submit(
            "idempotent_job",
            {"index": 0},
            idempotency_key=key,
        )
        first_job_id = first_record.job_id
        duplicate_results = list(
            await asyncio.gather(
                *(
                    queue.submit(
                        "idempotent_job",
                        {"index": idx},
                        idempotency_key=key,
                    )
                    for idx in range(1, 31)
                )
            )
        )
        await queue.wait_until_idle(timeout_sec=30.0)
    finally:
        await queue.stop_workers()

    duplicate_requests = len(duplicate_results)
    deduplicated_count = sum(1 for _, deduplicated in duplicate_results if deduplicated)
    dedup_rate = (
        deduplicated_count / duplicate_requests if duplicate_requests > 0 else 0.0
    )
    unique_job_ids = {first_job_id} | {
        record.job_id for record, _ in duplicate_results
    }

    return {
        "idempotency_key": key,
        "duplicate_requests": duplicate_requests,
        "deduplicated_count": deduplicated_count,
        "dedup_rate": round(dedup_rate, 4),
        "dedup_rate_pct": round(dedup_rate * 100.0, 2),
        "unique_job_ids": len(unique_job_ids),
        "original_was_deduplicated": bool(first_deduplicated),
    }


async def _run_resilience_case(tmp_root: Path) -> dict[str, Any]:
    queue = AsyncJobQueue(
        tmp_root / "jobs_resilience.db",
        concurrency=4,
        base_retry_delay_sec=0.01,
    )
    transient_attempts: dict[str, int] = {}
    permanent_attempts: dict[str, int] = {}

    async def transient_handler(payload: dict[str, Any]) -> dict[str, Any]:
        key = str(payload.get("id", "0"))
        transient_attempts[key] = transient_attempts.get(key, 0) + 1
        if transient_attempts[key] == 1:
            raise RuntimeError("simulated transient I/O timeout")
        return {"recovered": True, "attempt": transient_attempts[key]}

    async def permanent_handler(payload: dict[str, Any]) -> dict[str, Any]:
        key = str(payload.get("id", "0"))
        permanent_attempts[key] = permanent_attempts.get(key, 0) + 1
        raise RuntimeError("simulated permanent backend failure")

    queue.register_handler("transient_job", transient_handler)
    queue.register_handler("permanent_job", permanent_handler)

    transient_job_ids: list[str] = []
    permanent_job_ids: list[str] = []
    transient_records: list[JobRecord] = []
    permanent_records: list[JobRecord] = []

    await queue.start_workers()
    try:
        for idx in range(5):
            transient_record, _ = await queue.submit(
                "transient_job",
                {"id": idx},
                max_retries=2,
            )
            transient_job_ids.append(transient_record.job_id)
            permanent_record, _ = await queue.submit(
                "permanent_job",
                {"id": idx},
                max_retries=2,
            )
            permanent_job_ids.append(permanent_record.job_id)

        await queue.wait_until_idle(timeout_sec=30.0)
        for job_id in transient_job_ids:
            record = await queue.get_job(job_id)
            if record is not None:
                transient_records.append(record)
        for job_id in permanent_job_ids:
            record = await queue.get_job(job_id)
            if record is not None:
                permanent_records.append(record)
    finally:
        await queue.stop_workers()

    transient_succeeded = sum(
        1
        for record in transient_records
        if record.status == JobStatus.SUCCEEDED and record.attempts >= 2
    )
    transient_count = len(transient_records)
    retry_success_rate = (
        transient_succeeded / transient_count if transient_count > 0 else 0.0
    )
    dead_letter_count = sum(
        1 for record in permanent_records if record.status == JobStatus.DEAD_LETTER
    )
    dead_letter_isolation = (
        all(record.status == JobStatus.DEAD_LETTER for record in permanent_records)
        and all(
            record.status == JobStatus.SUCCEEDED for record in transient_records
        )
        and len(permanent_records) > 0
    )

    return {
        "transient_jobs": transient_count,
        "transient_succeeded": transient_succeeded,
        "retry_success_rate": round(retry_success_rate, 4),
        "retry_success_rate_pct": round(retry_success_rate * 100.0, 2),
        "permanent_jobs": len(permanent_records),
        "dead_letter_count": dead_letter_count,
        "dead_letter_isolation": dead_letter_isolation,
        "transient_attempts": dict(transient_attempts),
        "permanent_attempts": dict(permanent_attempts),
    }


async def _run_async_job_queue_experiment() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    idempotency: dict[str, Any] = {}
    resilience: dict[str, Any] = {}

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_root = Path(tmp_dir)
        for concurrency in _JOB_CONCURRENCY_LEVELS:
            rows.append(
                await _run_concurrency_case(
                    tmp_root,
                    concurrency=concurrency,
                )
            )

        c1_time = float(rows[0]["total_time_ms"]) if rows else 0.0
        for row in rows:
            total_time = float(row["total_time_ms"])
            row["speedup_vs_c1"] = (
                round(c1_time / total_time, 2)
                if total_time > 0 and c1_time > 0
                else 0.0
            )

        idempotency = await _run_idempotency_case(tmp_root)
        resilience = await _run_resilience_case(tmp_root)

    return {
        "job_count": _JOB_COUNT,
        "simulated_io_delay_ms": round(_JOB_IO_DELAY_SEC * 1000.0, 2),
        "concurrency_benchmark": rows,
        "idempotency": idempotency,
        "resilience": resilience,
    }


# ---------------------------------------------------------------------------
# 实验四：FastAPI 并发 HTTP 压测与限流验证
# ---------------------------------------------------------------------------


async def _run_http_and_rate_limit_experiment() -> dict[str, Any]:
    paths: tuple[str, ...] = (
        "/api/health",
        "/api/kbs",
        "/api/metrics",
        "/api/kbs/default/graph",
    )
    http_load: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        app = create_app(
            data_dir=Path(tmp_dir),
            base_settings=Settings(SILICONFLOW_API_KEY=""),
        )
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                async def _request_once(
                    path: str,
                ) -> tuple[int, float, str, str | None, str | None]:
                    t0 = time.perf_counter()
                    try:
                        response = await client.get(path)
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        return (
                            response.status_code,
                            latency_ms,
                            path,
                            response.headers.get("x-request-id"),
                            None,
                        )
                    except Exception as exc:  # pragma: no cover - 压测失败路径
                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        return (
                            0,
                            latency_ms,
                            path,
                            None,
                            f"{type(exc).__name__}: {exc}",
                        )

                t_start = time.perf_counter()
                outcomes = await asyncio.gather(
                    *(
                        _request_once(paths[idx % len(paths)])
                        for idx in range(_HTTP_TOTAL_REQUESTS)
                    )
                )
                elapsed_sec = time.perf_counter() - t_start

        latencies = [outcome[1] for outcome in outcomes]
        success_count = sum(1 for outcome in outcomes if outcome[0] == 200)
        request_id_count = sum(1 for outcome in outcomes if outcome[3])
        status_counts: dict[str, int] = {}
        endpoint_counts: dict[str, int] = {}
        errors: list[str] = []

        for status_code, _, path, request_id, error in outcomes:
            status_key = str(status_code)
            status_counts[status_key] = status_counts.get(status_key, 0) + 1
            endpoint_counts[path] = endpoint_counts.get(path, 0) + 1
            if error is not None:
                errors.append(error)
            if status_code != 200 and error is None:
                errors.append(f"HTTP {status_code} on {path}")
            if not request_id:
                errors.append(f"missing X-Request-ID on {path}")

        total_requests = len(outcomes)
        success_rate = success_count / total_requests if total_requests > 0 else 0.0
        request_id_coverage = (
            request_id_count / total_requests if total_requests > 0 else 0.0
        )

        http_load = {
            "total_requests": total_requests,
            "endpoint_counts": endpoint_counts,
            "status_counts": status_counts,
            "total_time_ms": round(elapsed_sec * 1000.0, 2),
            "throughput_rps": (
                round(total_requests / elapsed_sec, 2) if elapsed_sec > 0 else 0.0
            ),
            "avg_latency_ms": round(_mean(latencies), 3),
            "p50_latency_ms": _percentile(latencies, 0.50),
            "p95_latency_ms": _percentile(latencies, 0.95),
            "p99_latency_ms": _percentile(latencies, 0.99),
            "success_count": success_count,
            "success_rate": round(success_rate, 4),
            "success_rate_pct": round(success_rate * 100.0, 2),
            "x_request_id_count": request_id_count,
            "x_request_id_coverage": round(request_id_coverage, 4),
            "x_request_id_coverage_pct": round(request_id_coverage * 100.0, 2),
            "errors": errors,
        }

    limiter = RateLimiter(
        max_requests=_RATE_LIMIT_MAX_REQUESTS,
        window_sec=_RATE_LIMIT_WINDOW_SEC,
    )
    burst_results = await asyncio.gather(
        *(
            limiter.allow("perf-burst-client")
            for _ in range(_RATE_LIMIT_BURST_REQUESTS)
        )
    )
    allowed_count = sum(1 for allowed, _ in burst_results if allowed)
    rejected_count = _RATE_LIMIT_BURST_REQUESTS - allowed_count
    intercept_rate = (
        rejected_count / _RATE_LIMIT_BURST_REQUESTS
        if _RATE_LIMIT_BURST_REQUESTS > 0
        else 0.0
    )
    limiter_stats = limiter.stats()

    rate_limiter = {
        "max_requests": _RATE_LIMIT_MAX_REQUESTS,
        "window_sec": _RATE_LIMIT_WINDOW_SEC,
        "burst_requests": _RATE_LIMIT_BURST_REQUESTS,
        "allowed": allowed_count,
        "rejected": rejected_count,
        "intercept_rate": round(intercept_rate, 4),
        "intercept_rate_pct": round(intercept_rate * 100.0, 2),
        "allowed_total": int(limiter_stats.get("allowed_total", 0)),
        "rejected_total": int(limiter_stats.get("rejected_total", 0)),
        "exact_match_50_allowed_30_rejected": allowed_count == 50 and rejected_count == 30,
    }

    return {
        "http_load": http_load,
        "rate_limiter": rate_limiter,
    }


# ---------------------------------------------------------------------------
# 报告渲染与入口
# ---------------------------------------------------------------------------


async def run_all_experiments() -> dict[str, Any]:
    experiment1 = await _run_graphrag_experiment()
    experiment2 = await _run_cache_and_circuit_breaker_experiment()
    experiment3 = await _run_async_job_queue_experiment()
    experiment4 = await _run_http_and_rate_limit_experiment()
    return {
        "generated_at": _utc_now(),
        "experiment1_graphrag_ablation": experiment1,
        "experiment2_cache_and_circuit_breaker": experiment2,
        "experiment3_async_job_queue": experiment3,
        "experiment4_fastapi_http_and_rate_limiter": experiment4,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    exp1 = report["experiment1_graphrag_ablation"]
    exp2 = report["experiment2_cache_and_circuit_breaker"]
    exp3 = report["experiment3_async_job_queue"]
    exp4 = report["experiment4_fastapi_http_and_rate_limiter"]

    lines: list[str] = [
        "# VeriLoop 性能与 GraphRAG 消融实验报告",
        "",
        f"- 生成时间: `{report['generated_at']}`",
        (
            f"- BOM 语料: `{exp1['document']['path']}` "
            f"({exp1['document']['chunk_count']} 个分块, "
            f"{exp1['document']['graph_triple_count']} 条图谱三元组)"
        ),
        "",
        "## 实验一: GraphRAG 多跳实体链召回消融（工业供应链 BOM 语料）",
        "",
        "| Method | Recall@5 | MRR@5 | Avg Latency (ms) | Avg Graph Triples |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for key in ("bm25_only", "bm25_graphrag_3hop"):
        item = exp1["results"][key]
        lines.append(
            f"| {item['label']} | {item['recall_at_5_pct']:.2f}% | "
            f"{item['mrr_at_5']:.4f} | {item['avg_latency_ms']:.3f} | "
            f"{item['avg_graph_triples']:.2f} |"
        )

    lines.extend(
        [
            "",
            "### 多跳评测用例与逐题命中排名",
            "",
            "| # | Query | 目标答案关键词 | BM25 Only 命中排名 | BM25 + GraphRAG (3-hop) 命中排名 |",
            "| :---: | :--- | :--- | :---: | :---: |",
        ]
    )
    bm25_queries = exp1["results"]["bm25_only"]["per_query"]
    graph_queries = exp1["results"]["bm25_graphrag_3hop"]["per_query"]
    for idx, (bm25_row, graph_row) in enumerate(
        zip(bm25_queries, graph_queries, strict=False),
        start=1,
    ):
        bm25_rank = (
            str(bm25_row["target_rank"]) if bm25_row["target_rank"] is not None else "未命中"
        )
        graph_rank = (
            str(graph_row["target_rank"])
            if graph_row["target_rank"] is not None
            else "未命中"
        )
        keywords = ", ".join(bm25_row["expected_keywords"])
        lines.append(
            f"| {idx} | {bm25_row['query']} | {keywords} | {bm25_rank} | {graph_rank} |"
        )

    provider = exp2["provider"]
    lines.extend(
        [
            "",
            "## 实验二: Embedding 缓存加速比与熔断器降级耗时",
            "",
            (
                f"- 模拟网络 RTT: `{provider['simulated_rtt_ms']:.0f} ms`，"
                f"向量维度: `{provider['embedding_dim']}`，"
                f"查询总数: `{provider['total_queries']}` "
                f"({provider['query_count']} 个高频查询 x {provider['rounds']} 轮)"
            ),
            "",
            "### 缓存对比",
            "",
            "| Mode | Avg Latency (ms) | P95 Latency (ms) | QPS | Cache Hit Rate | Speedup (Nx) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for key in ("no_cache", "with_cache"):
        item = exp2["cache_comparison"][key]
        lines.append(
            f"| {item['label']} | {item['avg_latency_ms']:.3f} | "
            f"{item['p95_latency_ms']:.3f} | {item['qps']:.2f} | "
            f"{item['cache_hit_rate_pct']:.2f}% | {item['speedup_nx']:.2f}x |"
        )

    with_cache = exp2["cache_comparison"]["with_cache"]
    lines.extend(
        [
            "",
            (
                f"- 缓存命中明细: hits=`{with_cache['cache_hits']}`, "
                f"misses=`{with_cache['cache_misses']}`, "
                f"上游调用次数: `{with_cache['provider_calls']}`, "
                f"加速比: `{exp2['cache_comparison']['speedup_nx']:.2f}x`"
            ),
            "",
            "### 熔断降级对比（持续 503 故障，20 次连续请求）",
            "",
            "| Mode | Avg Latency (ms) | P95 Latency (ms) | Short-Circuit Count |",
            "| :--- | :---: | :---: | :---: |",
        ]
    )
    for key in ("no_circuit_breaker", "with_circuit_breaker"):
        item = exp2["circuit_breaker_comparison"][key]
        lines.append(
            f"| {item['label']} | {item['avg_latency_ms']:.3f} | "
            f"{item['p95_latency_ms']:.3f} | {item['short_circuit_count']} |"
        )

    with_breaker = exp2["circuit_breaker_comparison"]["with_circuit_breaker"]
    lines.extend(
        [
            "",
            (
                f"- 熔断器最终状态: `{with_breaker['breaker_state']}`，"
                f"实际上游请求次数: `{with_breaker['provider_calls']}`，"
                f"BM25 降级成功: `{with_breaker['fallback_hits']}/{with_breaker['total_requests']}`"
            ),
            "",
            "## 实验三: 异步任务队列（AsyncJobQueue）并发扩展、幂等与韧性",
            "",
            "### 多并发扩展（64 个 15ms I/O 异步任务）",
            "",
            "| Concurrency | Total Time (ms) | Throughput (jobs/s) | Speedup vs C=1 | P50 (ms) | P95 (ms) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for row in exp3["concurrency_benchmark"]:
        lines.append(
            f"| {row['concurrency']} | {row['total_time_ms']:.2f} | "
            f"{row['throughput_jobs_per_sec']:.2f} | {row['speedup_vs_c1']:.2f}x | "
            f"{row['p50_ms']:.2f} | {row['p95_ms']:.2f} |"
        )

    idempotency = exp3["idempotency"]
    resilience = exp3["resilience"]
    lines.extend(
        [
            "",
            "### 幂等去重与容错重试验证",
            "",
            (
                f"- 额外提交带重复 `Idempotency-Key` 的请求数: `{idempotency['duplicate_requests']}`，"
                f"去重命中: `{idempotency['deduplicated_count']}`，"
                f"`dedup_rate = {idempotency['dedup_rate_pct']:.2f}%`，"
                f"唯一任务数: `{idempotency['unique_job_ids']}`"
            ),
            (
                f"- 瞬时故障（首次失败、重试成功）: "
                f"`{resilience['transient_succeeded']}/{resilience['transient_jobs']}` "
                f"个任务重试成功，重试成功率: `{resilience['retry_success_rate_pct']:.2f}%`"
            ),
            (
                f"- 永久故障（进入 `DEAD_LETTER`）: "
                f"死信队列隔离数: `{resilience['dead_letter_count']}`，"
                f"死信隔离验证: `{resilience['dead_letter_isolation']}`"
            ),
            "",
            "## 实验四: FastAPI 并发 HTTP 压测与限流验证",
            "",
            (
                "- `create_app(data_dir=tmp_dir, "
                "base_settings=Settings(SILICONFLOW_API_KEY=''))` 共发起 "
                f"`{exp4['http_load']['total_requests']}` 次并发请求"
                "（混合 `/api/health`、`/api/kbs`、`/api/metrics`、`/api/kbs/default/graph`）"
            ),
            "",
            "| Metric | Value |",
            "| :--- | :---: |",
        ]
    )

    http_load = exp4["http_load"]
    lines.extend(
        [
            f"| Throughput (req/s) | {http_load['throughput_rps']:.2f} |",
            f"| P50 Latency (ms) | {http_load['p50_latency_ms']:.3f} |",
            f"| P95 Latency (ms) | {http_load['p95_latency_ms']:.3f} |",
            f"| P99 Latency (ms) | {http_load['p99_latency_ms']:.3f} |",
            (
                f"| Success Rate | {http_load['success_rate_pct']:.2f}% "
                f"({http_load['success_count']}/{http_load['total_requests']}) |"
            ),
            (
                f"| X-Request-ID Coverage | {http_load['x_request_id_coverage_pct']:.2f}% "
                f"({http_load['x_request_id_count']}/{http_load['total_requests']}) |"
            ),
            "",
        ]
    )

    rate_limiter = exp4["rate_limiter"]
    lines.extend(
        [
            (
                f"### 滑动窗口限流验证"
                f"（`RateLimiter(max_requests={rate_limiter['max_requests']}, "
                f"window_sec={rate_limiter['window_sec']:.1f})`，"
                f"突发 `{rate_limiter['burst_requests']}` 次）"
            ),
            "",
            "| Allowed | Rejected | Intercept Rate | Exact Match (50/30) |",
            "| :---: | :---: | :---: | :---: |",
            (
                f"| {rate_limiter['allowed']} | {rate_limiter['rejected']} | "
                f"{rate_limiter['intercept_rate_pct']:.2f}% | "
                f"{rate_limiter['exact_match_50_allowed_30_rejected']} |"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    report = asyncio.run(run_all_experiments())
    markdown = _render_markdown(report)

    _REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    _REPORT_MD_PATH.write_text(markdown, encoding="utf-8")
    _REPORT_JSON_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(markdown)


if __name__ == "__main__":
    main()
