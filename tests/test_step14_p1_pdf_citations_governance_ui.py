"""P1 验收测试：PDF 上传入库、SSE 引文溯源映射、Web 长期记忆与 HITL 审批接口。"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from pypdf import PdfWriter

from veriloop.config.settings import Settings
from veriloop.core.types import LLMResponse, Message, ModelTier, TokenUsage
from veriloop.web.server import create_app


class _StubP1LLM:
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
            content="根据论文记录 [c1]，FlashAttention 使用 SRAM 分块。",
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=50, completion_tokens=20, total_tokens=70),
        )

    async def stream_chat(
        self,
        messages: list[Message],
        *,
        tier: ModelTier = ModelTier.STRONG,
        on_answer: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        if tier == ModelTier.FAST:
            return LLMResponse(content='{"mode": "fast_rag", "reason": "single hop"}', finish_reason="stop")
        ans = "根据论文记录 [c1]，FlashAttention 使用 SRAM 分块。"
        if on_answer is not None:
            await on_answer(ans)
        return LLMResponse(
            content=ans,
            finish_reason="stop",
            usage=TokenUsage(prompt_tokens=50, completion_tokens=20, total_tokens=70),
        )


def _make_blank_pdf_bytes() -> bytes:
    """生成一个合法的单页最小 PDF 字节流用于验证上传路由。"""
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_p1_pdf_upload_citation_map_memory_and_hitl_endpoints(tmp_path: Path) -> None:
    app = create_app(
        data_dir=tmp_path,
        base_settings=Settings(SILICONFLOW_API_KEY="", VERILOOP_ENABLE_VERIFIER=False),
        llm_client_factory=lambda _cfg: _StubP1LLM(),
    )
    client = TestClient(app)

    # 1. PDF 上传路由支持 .pdf（不再报 Unsupported file type）
    pdf_resp = client.post(
        "/api/kbs/default/upload",
        files=[("files", ("empty_paper.pdf", _make_blank_pdf_bytes(), "application/pdf"))],
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.json()["uploaded"][0]["kind"] == "document"

    # 2. 上传一篇带正文的文档，验证 SSE summary 返回 citations 溯源映射
    md_resp = client.post(
        "/api/kbs/default/notes",
        json={"title": "FlashAttentionNote", "content": "# Tiling\nFlashAttention uses SRAM tiling to reduce HBM IO."},
    )
    assert md_resp.status_code == 200

    sse_events: list[dict[str, Any]] = []
    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"kb_id": "default", "session_id": "s-cite", "query": "FlashAttention SRAM tiling"},
    ) as resp:
        assert resp.status_code == 200
        for line in resp.iter_lines():
            if line.startswith("data:"):
                sse_events.append(json.loads(line[5:].strip()))

    summary_evt = next(e for e in sse_events if e["type"] == "summary")
    citations = summary_evt["data"].get("citations", {})
    assert isinstance(citations, dict)
    assert "c1" in citations
    assert citations["c1"]["doc_title"] == "FlashAttentionNote"
    assert "SRAM tiling" in citations["c1"]["content"]

    # 3. 长期记忆管理 API：新增 Pending 记忆 -> 列出 -> 确认 -> 拒绝另一条
    m1 = client.post(
        "/api/kbs/default/memories",
        json={"user_id": "default", "category": "preference", "content": "回答请优先给表格对比", "status": "pending"},
    )
    assert m1.status_code == 200
    mem_id_1 = m1.json()["memory_id"]

    m2 = client.post(
        "/api/kbs/default/memories",
        json={"user_id": "default", "category": "fact", "content": "一条待拒绝的错误记忆", "status": "pending"},
    )
    assert m2.status_code == 200
    mem_id_2 = m2.json()["memory_id"]

    listed = client.get("/api/kbs/default/memories?user_id=default").json()["memories"]
    assert len(listed) >= 2

    confirmed = client.post(f"/api/kbs/default/memories/{mem_id_1}/confirm").json()
    assert confirmed["status"] == "active"

    rejected = client.post(f"/api/kbs/default/memories/{mem_id_2}/reject").json()
    assert rejected["status"] == "rejected"

    # 4. HITL 审批列表 API（空列表正常返回 200）
    approvals = client.get("/api/kbs/default/approvals").json()
    assert "approvals" in approvals
    assert isinstance(approvals["approvals"], list)
