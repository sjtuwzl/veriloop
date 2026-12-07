"""Step 5 验收测试（由主 Agent 编写）：验证短句柄隔离注册表与 SQLite 异步持久化层。"""

from __future__ import annotations

from pathlib import Path

import pytest

from veriloop.context.handles import HandleRegistry
from veriloop.core.types import (
    AgentEvent,
    AgentState,
    AgentStep,
    EventType,
    Message,
    Role,
    TokenUsage,
    ToolCall,
    ToolResult,
)
from veriloop.rag.ingestion import Chunk, Document
from veriloop.storage.db import SQLiteStorage


# ---------------------------------------------------------------------------
# 1. HandleRegistry 测试
# ---------------------------------------------------------------------------


def test_handle_registry_idempotent_registration_and_lookup() -> None:
    reg = HandleRegistry(enabled=True)
    doc_uuid = "a54e0ea473ac46269e6835e66845c018"
    chunk_uuid = "b99e0ea473ac46269e6835e66845c099"
    art_uuid = "art_9999888877776666"

    d1 = reg.register_doc(doc_uuid)
    assert d1 == "d1"
    assert reg.register_doc(doc_uuid) == "d1"  # 幂等

    c1 = reg.register_chunk(chunk_uuid)
    assert c1 == "c1"

    a1 = reg.register_artifact(art_uuid)
    assert a1 == "art://1"

    assert reg.get_alias(doc_uuid) == "d1"
    assert reg.resolve_id("d1") == doc_uuid
    assert reg.resolve_id("c1") == chunk_uuid
    assert reg.resolve_id("art://1") == art_uuid
    assert reg.resolve_id("unknown_id") == "unknown_id"


def test_handle_registry_boundary_safe_decode_and_precedence() -> None:
    reg = HandleRegistry(enabled=True)
    # 故意注册 11 个 chunk，验证 c1 绝不误伤 c10，d1 不误伤 md1 / android1
    chunk_ids = [f"chunk-uuid-{i:04d}" for i in range(1, 12)]
    for cid in chunk_ids:
        reg.register_chunk(cid)

    doc_id = "doc-uuid-0001"
    reg.register_doc(doc_id)

    # 编码顺序测试：artifact slug 中内嵌了 doc_id，必须先编码 artifact 防止破坏
    embedded_art = f"summary-{doc_id}.md"
    reg.register_artifact(embedded_art)

    encoded = reg.encode_text(f"see {embedded_art} and {doc_id} and {chunk_ids[0]} and {chunk_ids[9]}")
    assert "art://1" in encoded
    assert "d1" in encoded
    assert "c1" in encoded
    assert "c10" in encoded

    # 边界安全解码：c1 不能把 c10 拆坏，d1 不能把 md1 / android1 拆坏
    decoded = reg.decode_text("compare c1 with c10, keep md1 and android1, open d1 and art://1")
    assert chunk_ids[0] in decoded
    assert chunk_ids[9] in decoded
    assert "md1" in decoded
    assert "android1" in decoded
    assert doc_id in decoded
    assert embedded_art in decoded


def test_handle_registry_encode_messages_and_decode_tool_args_immutably() -> None:
    reg = HandleRegistry(enabled=True)
    reg.register_from_tool_metadata(
        {
            "doc_id": "doc-real-1",
            "hit_chunk_ids": ["chunk-real-1", "chunk-real-2"],
        }
    )

    orig_msg = Message(
        role=Role.ASSISTANT,
        content="Found chunk-real-1 in doc-real-1",
        reasoning_content="Checking chunk-real-2",
        tool_calls=[
            ToolCall(id="tc1", name="read_document", arguments_raw='{"target_id": "chunk-real-1"}')
        ],
    )
    encoded_msgs = reg.encode_messages([orig_msg])

    # 原始对象不可被原地污染
    assert "chunk-real-1" in orig_msg.content
    assert "chunk-real-1" in orig_msg.tool_calls[0].arguments_raw

    # 编码后的副本全部替换为短句柄
    assert encoded_msgs[0].content == "Found c1 in d1"
    assert encoded_msgs[0].reasoning_content == "Checking c2"
    assert encoded_msgs[0].tool_calls[0].arguments_raw == '{"target_id": "c1"}'

    # 递归解码嵌套工具参数
    raw_args = {
        "target_id": "c1",
        "doc_ids": ["d1", "already-real"],
        "nested": {"note": "compare c2 and d1"},
    }
    decoded_args = reg.decode_tool_arguments(raw_args)
    assert raw_args["target_id"] == "c1"  # 不原地修改
    assert decoded_args["target_id"] == "chunk-real-1"
    assert decoded_args["doc_ids"] == ["doc-real-1", "already-real"]
    assert decoded_args["nested"]["note"] == "compare chunk-real-2 and doc-real-1"


def test_handle_registry_disabled_ablation_is_noop() -> None:
    reg = HandleRegistry(enabled=False)
    assert reg.register_doc("doc-real-1") == "doc-real-1"
    assert reg.register_chunk("chunk-real-1") == "chunk-real-1"
    assert reg.get_alias("doc-real-1") is None
    assert reg.encode_text("doc-real-1") == "doc-real-1"
    assert reg.decode_text("d1 c1") == "d1 c1"
    assert reg.decode_tool_arguments({"target_id": "d1"}) == {"target_id": "d1"}


# ---------------------------------------------------------------------------
# 2. SQLiteStorage 测试
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_sqlite_storage_documents_and_knowledge_store_roundtrip(tmp_path: Path) -> None:
    db = SQLiteStorage(tmp_path / "veriloop.db")
    await db.init_db()

    doc = Document(title="FlashAttention", source_path="/papers/fa.md", metadata={"file_type": "md"})
    c0 = Chunk(
        doc_id=doc.doc_id,
        doc_title=doc.title,
        chunk_index=0,
        section_path="1 Intro",
        content="FlashAttention uses tiling to reduce HBM reads.",
    )
    c1 = Chunk(
        doc_id=doc.doc_id,
        doc_title=doc.title,
        chunk_index=1,
        section_path="2 Method",
        content="Online softmax avoids materializing the N x N attention matrix.",
    )
    embeddings = {c0.chunk_id: [1.0, 0.0], c1.chunk_id: [0.0, 1.0]}

    await db.save_document(doc, [c0, c1], embeddings=embeddings)

    # 重建 KnowledgeStore，验证文档、分块、向量和 BM25 索引全部恢复
    store = await db.load_knowledge_store()
    assert store.get_document(doc.doc_id) is not None
    assert len(store.get_chunks_by_doc(doc.doc_id)) == 2
    assert store.has_vectors() is True
    bm25_hits = store.bm25.search("tiling HBM", top_k=2)
    assert bm25_hits and bm25_hits[0][0] == c0.chunk_id


@pytest.mark.asyncio
async def test_sqlite_storage_turns_checkpoints_token_scale_and_traces(tmp_path: Path) -> None:
    db = SQLiteStorage(tmp_path / "veriloop.db")
    await db.init_db()

    # 保存 3 轮（其中第 2 轮未完成，验证 completed_only 过滤）
    s1 = AgentState(
        session_id="sess-1",
        request_id="req-1",
        query="什么是 RRF？",
        is_complete=True,
        final_answer="倒数排名融合",
        steps=[
            AgentStep(
                round_index=0,
                thought="查文档",
                tool_calls=[ToolCall(id="t1", name="search_knowledge", arguments_raw='{"query":"RRF"}')],
                tool_results=[ToolResult(tool_call_id="t1", tool_name="search_knowledge", success=True, output="hit")],
                usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
            )
        ],
        total_usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
    )
    t1 = await db.save_turn(s1, context_token_scale=0.68)

    s2 = AgentState(session_id="sess-1", request_id="req-2", query="中断轮", is_complete=False)
    await db.save_turn(s2, is_completed=False)

    s3 = AgentState(
        session_id="sess-1",
        request_id="req-3",
        query="MMR 怎么去冗？",
        is_complete=True,
        final_answer="通过 lambda 平衡相关性与多样性",
    )
    t3 = await db.save_turn(s3, context_token_scale=0.72)

    # 1. completed_only 默认只返回已完成轮次，且按时间正序
    turns = await db.get_session_turns("sess-1", completed_only=True)
    assert [t.turn_id for t in turns] == [t1, t3]
    assert turns[0].steps[0].tool_results[0].output == "hit"

    # 2. 最新 token scale 应取最近记录的 0.72
    assert await db.get_latest_token_scale("sess-1") == pytest.approx(0.72)

    # 3. 压缩点写入与最新压缩点查询
    assert await db.get_latest_checkpoint("sess-1") is None
    assert await db.update_turn_checkpoint(t1, "历史摘要 v1", degraded=False) is True
    assert await db.update_turn_checkpoint("non-existent", "x") is False

    cp = await db.get_latest_checkpoint("sess-1")
    assert cp == (t1, "历史摘要 v1", False)

    await db.update_turn_checkpoint(t3, "降级归档 v2", degraded=True)
    cp2 = await db.get_latest_checkpoint("sess-1")
    assert cp2 == (t3, "降级归档 v2", True)

    # 4. Trace 事件持久化与顺序读取
    await db.save_trace_event(
        "sess-1",
        "req-1",
        AgentEvent(type=EventType.TOOL_CALL_START, round_index=0, data={"tool_name": "search_knowledge"}),
    )
    await db.save_trace_event(
        "sess-1",
        "req-1",
        AgentEvent(type=EventType.COMPLETE, round_index=1, data={"rounds": 1}),
    )
    traces = await db.get_trace_events("req-1")
    assert len(traces) == 2
    assert traces[0]["event_type"] == EventType.TOOL_CALL_START.value
    assert traces[1]["event_type"] == EventType.COMPLETE.value
