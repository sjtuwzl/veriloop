"""VeriLoop Web Console API 单元测试（自建库、API 配置、流式查询 SSE）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from veriloop.config.settings import Settings
from veriloop.core.types import LLMResponse, Message, ModelTier, TokenUsage
from veriloop.web.server import create_app


class _StubWebLLM:
    """离线测试用轻量 LLM 桩，支持 chat 与 stream_chat。"""

    def __init__(self, reply: str = "FlashAttention 利用 SRAM tiling 减少 HBM 读写 [c1]。") -> None:
        self._reply = reply

    async def chat(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.STRONG,
        **kwargs: Any,
    ) -> LLMResponse:
        if tier == ModelTier.FAST:
            return LLMResponse(content='{"mode": "fast_rag", "reason": "single hop"}', finish_reason="stop")
        return LLMResponse(
            content=self._reply,
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=60, completion_tokens=20, total_tokens=80),
        )

    async def stream_chat(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.STRONG,
        on_answer: Any = None,
        on_answer_delta: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        if tier == ModelTier.FAST:
            return LLMResponse(content='{"mode": "fast_rag", "reason": "single hop"}', finish_reason="stop")
        cb = on_answer or on_answer_delta
        if cb is not None:
            await cb(self._reply)
        return LLMResponse(
            content=self._reply,
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=80, completion_tokens=25, total_tokens=105, cached_tokens=40),
        )


def test_web_console_kb_config_and_sse_stream(tmp_path: Path) -> None:
    base_cfg = Settings(
        SILICONFLOW_API_KEY="",
        VERILOOP_ENABLE_VERIFIER=False,
    )
    app = create_app(
        data_dir=tmp_path,
        base_settings=base_cfg,
        llm_client_factory=lambda _cfg: _StubWebLLM(),
    )
    client = TestClient(app)

    # 1. Health & Index
    assert client.get("/api/health").json()["status"] == "ok"
    idx_resp = client.get("/")
    assert idx_resp.status_code == 200
    assert "VeriLoop" in idx_resp.text

    # 2. API & Ablation Config (API key must stay masked & never written to disk)
    cfg = client.get("/api/config").json()
    assert cfg["provider"] == "siliconflow"
    assert len(cfg["presets"]) >= 4

    updated = client.post(
        "/api/config",
        json={
            "provider": "openai",
            "base_url": "https://api.openai.com/v1",
            "api_key": "sk-test-secret-12345678",
            "strong_model": "gpt-4o",
            "fast_model": "gpt-4o-mini",
            "offline_bm25": True,
            "enable_guardrail": False,
        },
    ).json()
    assert updated["provider"] == "openai"
    assert updated["strong_model"] == "gpt-4o"
    assert updated["api_key_configured"] is True
    assert "sk-test-secret-12345678" not in updated["api_key_masked"]
    assert updated["enable_guardrail"] is False
    persisted_text = (tmp_path / "web_config.json").read_text(encoding="utf-8")
    assert "sk-test-secret-12345678" not in persisted_text

    # 3. Custom Knowledge Base: create, upload .md + .csv, paste note, inspect chunks
    kb = client.post(
        "/api/kbs",
        json={"name": "我的研究库", "description": "自定义论文与实验表"},
    ).json()
    kb_id = kb["kb_id"]

    up_resp = client.post(
        f"/api/kbs/{kb_id}/upload",
        files=[
            ("files", ("flash.md", b"# FlashAttention\nUses SRAM tiling to cut HBM IO.", "text/markdown")),
            ("files", ("bench.csv", b"model,tps\nFA2,120.5\nFA1,60.2\n", "text/csv")),
        ],
    )
    assert up_resp.status_code == 200
    uploaded = up_resp.json()["uploaded"]
    assert {u["kind"] for u in uploaded} == {"document", "dataset"}
    doc_id = next(u["doc_id"] for u in uploaded if u["kind"] == "document")

    note_resp = client.post(
        f"/api/kbs/{kb_id}/notes",
        json={"title": "实验笔记", "content": "## 结论\nPagedAttention 减少 KV Cache 碎片。"},
    )
    assert note_resp.status_code == 200

    items = client.get(f"/api/kbs/{kb_id}/items").json()
    assert len(items["documents"]) == 2
    assert len(items["datasets"]) == 1

    chunks_data = client.get(f"/api/kbs/{kb_id}/documents/{doc_id}").json()
    assert len(chunks_data["chunks"]) >= 1

    # 4. SSE Streaming Query + Session History Persistence
    sse_events: list[dict[str, Any]] = []
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"kb_id": kb_id, "session_id": "s-web-1", "query": "FlashAttention 如何减少 HBM 读写？"},
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data:"):
                sse_events.append(json.loads(line[5:].strip()))

    event_types = [e["type"] for e in sse_events]
    assert "meta" in event_types
    assert "answer_delta" in event_types
    assert "summary" in event_types
    summary_evt = next(e for e in sse_events if e["type"] == "summary")
    assert summary_evt["data"]["route_mode"] in ("fast_rag", "react_agent")
    assert "tiling" in summary_evt["data"]["final_answer"]

    hist = client.get(f"/api/kbs/{kb_id}/sessions/s-web-1").json()
    assert len(hist["turns"]) == 1

    # 5. Cleanup: delete doc, dataset, and custom KB
    assert client.delete(f"/api/kbs/{kb_id}/documents/{doc_id}").status_code == 200
    assert client.delete(f"/api/kbs/{kb_id}/datasets/bench").status_code == 200
    assert client.delete(f"/api/kbs/{kb_id}").status_code == 200
