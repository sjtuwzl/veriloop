"""后端生产组件、GraphRAG、StateGraph 与工业供应链 Demo 验收测试。"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from veriloop.config.settings import Settings
from veriloop.core.graph_runtime import END, StateGraph
from veriloop.infra.cache import (
    CircuitBreaker,
    CircuitOpenError,
    CircuitState,
    MemoryCacheBackend,
    MetricsCollector,
    RateLimiter,
)
from veriloop.infra.jobs import AsyncJobQueue, JobStatus
from veriloop.rag.ingestion import Chunk, Document
from veriloop.rag.retriever import HybridRetriever, KnowledgeStore
from veriloop.web.server import create_app


@pytest.mark.asyncio
async def test_infra_cache_ratelimit_circuit_breaker_and_metrics() -> None:
    cache = MemoryCacheBackend(max_entries=16)
    assert await cache.get("k1") is None
    await cache.set("k1", {"v": 42}, ttl_sec=60.0)
    assert await cache.get("k1") == {"v": 42}
    assert cache.stats()["hit_rate"] == 0.5

    limiter = RateLimiter(max_requests=2, window_sec=60.0)
    ok1, rem1 = await limiter.allow("client-a")
    ok2, rem2 = await limiter.allow("client-a")
    ok3, rem3 = await limiter.allow("client-a")
    assert (ok1, rem1) == (True, 1)
    assert (ok2, rem2) == (True, 0)
    assert (ok3, rem3) == (False, 0)

    cb = CircuitBreaker("embed", failure_threshold=2, recovery_timeout_sec=0.1)

    async def _boom() -> None:
        raise RuntimeError("upstream 503")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            await cb.call(_boom)
    assert cb.state == CircuitState.OPEN
    with pytest.raises(CircuitOpenError):
        await cb.call(_boom)

    await asyncio.sleep(0.12)
    assert cb.state == CircuitState.HALF_OPEN

    async def _ok() -> str:
        return "ok"

    assert await cb.call(_ok) == "ok"
    assert cb.state == CircuitState.CLOSED

    metrics = MetricsCollector()
    metrics.inc("http_requests", 3)
    metrics.observe_latency("http_latency", 12.5)
    metrics.observe_latency("http_latency", 45.0)
    prom = metrics.render_prometheus()
    assert "veriloop_http_requests_total 3" in prom
    assert 'quantile="0.95"' in prom


@pytest.mark.asyncio
async def test_async_job_queue_idempotency_retry_and_dlq(tmp_path: Path) -> None:
    q = AsyncJobQueue(tmp_path / "jobs.db", concurrency=2, base_retry_delay_sec=0.01)
    flaky_calls = {"n": 0}

    async def _flaky(payload: dict[str, Any]) -> dict[str, Any]:
        flaky_calls["n"] += 1
        if flaky_calls["n"] == 1:
            raise ValueError("transient network blip")
        return {"echo": payload["x"]}

    async def _always_fail(_payload: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("permanent error")

    q.register_handler("flaky", _flaky)
    q.register_handler("fail", _always_fail)
    await q.start_workers()
    try:
        j1, dedup1 = await q.submit("flaky", {"x": 7}, idempotency_key="idem-1", max_retries=2)
        j1_dup, dedup2 = await q.submit("flaky", {"x": 7}, idempotency_key="idem-1", max_retries=2)
        assert dedup1 is False and dedup2 is True
        assert j1.job_id == j1_dup.job_id

        j2, _ = await q.submit("fail", {}, max_retries=1)
        await q.wait_until_idle(timeout_sec=5.0)

        done1 = await q.get_job(j1.job_id)
        done2 = await q.get_job(j2.job_id)
        assert done1 is not None and done1.status == JobStatus.SUCCEEDED
        assert done1.result == {"echo": 7}
        assert done1.attempts == 2

        assert done2 is not None and done2.status == JobStatus.DEAD_LETTER
        assert done2.attempts == 2
    finally:
        await q.stop_workers()


@pytest.mark.asyncio
async def test_graph_rag_multihop_recall_beats_bm25_on_bom_chain() -> None:
    store = KnowledgeStore()
    doc = Document(title="BOM_Chain")
    c0 = Chunk(
        doc_id=doc.doc_id,
        doc_title=doc.title,
        chunk_index=0,
        section_path="1 BOM 链路",
        content="SiC-M1200功率模块 -> 800V碳化硅逆变器 -> 电驱总成EDS-3",
    )
    c1 = Chunk(
        doc_id=doc.doc_id,
        doc_title=doc.title,
        chunk_index=1,
        section_path="2 总装影响",
        content="电驱总成EDS-3 装配于 ET7总装B线，若停线将导致每日减产180台。",
    )
    store.add_document(doc, [c0, c1])

    # 查询仅提及起点实体 SiC-M1200功率模块，不包含 c1 中的任何词面字符
    ret_graph = HybridRetriever(store, provider=None, enable_graph_rag=True)
    resp_on = await ret_graph.search("SiC-M1200功率模块 断供后果", mode="keyword", top_k=5)
    hit_ids_on = [h.chunk.chunk_id for h in resp_on.hits]
    assert c1.chunk_id in hit_ids_on
    assert resp_on.graph_hits >= 1
    assert len(resp_on.graph_triples) >= 2

    ret_no_graph = HybridRetriever(store, provider=None, enable_graph_rag=False)
    resp_off = await ret_no_graph.search("SiC-M1200功率模块 断供后果", mode="keyword", top_k=5)
    hit_ids_off = [h.chunk.chunk_id for h in resp_off.hits]
    assert c1.chunk_id not in hit_ids_off


@pytest.mark.asyncio
async def test_explicit_state_graph_execution_and_trace() -> None:
    graph: StateGraph[dict[str, Any]] = StateGraph()

    async def _route(s: dict[str, Any]) -> dict[str, Any]:
        s["mode"] = "fast" if s.get("simple") else "deep"
        return s

    async def _fast(s: dict[str, Any]) -> dict[str, Any]:
        s["ans"] = "fast_answer"
        return s

    async def _deep(s: dict[str, Any]) -> dict[str, Any]:
        s["ans"] = "deep_answer"
        return s

    graph.add_node("route", _route)
    graph.add_node("fast", _fast)
    graph.add_node("deep", _deep)
    graph.set_entry_point("route")
    graph.add_conditional_edges("route", lambda s: s["mode"], {"fast": "fast", "deep": "deep"})
    graph.add_edge("fast", END)
    graph.add_edge("deep", END)

    compiled = graph.compile()
    out, trace = await compiled.ainvoke({"simple": False})
    assert out["ans"] == "deep_answer"
    assert [t["node"] for t in trace] == ["route", "deep"]


def test_web_metrics_jobs_graph_and_supply_chain_import(tmp_path: Path) -> None:
    app = create_app(
        data_dir=tmp_path,
        base_settings=Settings(SILICONFLOW_API_KEY=""),
    )
    with TestClient(app) as client:
        # 1. X-Request-ID 透传 + /api/metrics + /metrics
        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert "x-request-id" in {k.lower() for k in r_health.headers.keys()}

        m_json = client.get("/api/metrics")
        assert m_json.status_code == 200
        assert "counters" in m_json.json()
        assert "cache" in m_json.json()
        assert "jobs" in m_json.json()

        m_prom = client.get("/metrics")
        assert m_prom.status_code == 200
        assert "veriloop_uptime_seconds" in m_prom.text

        # 2. 导入工业化 & 供应链 Demo 并校验知识图谱抽取
        imp = client.post("/api/kbs/default/import-supply-chain")
        assert imp.status_code == 200
        assert imp.json()["imported_docs"] >= 1
        assert imp.json()["imported_datasets"] >= 1

        g_resp = client.get("/api/kbs/default/graph")
        assert g_resp.status_code == 200
        assert g_resp.json()["triple_count"] >= 5

        # 3. 异步任务提交（幂等去重 + 查询）
        j_resp = client.post(
            "/api/jobs",
            json={
                "job_type": "ingest_note",
                "kb_id": "default",
                "idempotency_key": "web-job-1",
                "payload": {"title": "AsyncNote", "content": "A -> B -> C"},
            },
        )
        assert j_resp.status_code == 200
        job_id = j_resp.json()["job"]["job_id"]
        assert j_resp.json()["deduplicated"] is False

        j_dup = client.post(
            "/api/jobs",
            json={
                "job_type": "ingest_note",
                "kb_id": "default",
                "idempotency_key": "web-job-1",
                "payload": {"title": "AsyncNote", "content": "A -> B -> C"},
            },
        )
        assert j_dup.status_code == 200
        assert j_dup.json()["deduplicated"] is True
        assert j_dup.json()["job"]["job_id"] == job_id

        listed = client.get("/api/jobs").json()["jobs"]
        assert any(j["job_id"] == job_id for j in listed)
