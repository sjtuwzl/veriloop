"""Agentic RAG 黄金三工具：search_knowledge / read_document / list_documents。

设计直接对齐 WeKnora v0.8.2 收敛后的检索工作流：
  list_documents（摸清知识库有哪些论文/文档）
  → search_knowledge（按需选 hybrid / semantic / keyword，带 RRF + Rerank + MMR，不附带冗余邻块）
  → read_document（按 chunk_id 扩展上下文 context=k，或按 doc_id 分页/文档内精准搜索）

所有三个工具均为纯只读（can_run_concurrently=True, risk=ToolRisk.READ），
因此当模型一轮同时检索多个子问题或对比多篇论文时，ToolRegistry 会自动并发执行！
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from veriloop.governance.guardrail import sanitize_retrieved_text
from veriloop.rag.ingestion import Chunk
from veriloop.rag.retriever import HybridRetriever, KnowledgeStore
from veriloop.tools.base import BaseTool, ToolExecutionContext, ToolRisk


# ---------------------------------------------------------------------------
# 1. search_knowledge
# ---------------------------------------------------------------------------


class SearchKnowledgeArgs(BaseModel):
    query: str = Field(
        ...,
        description="检索查询：hybrid/semantic 用自然语言问题或概念短语，keyword 用精确术语/公式/报错标识。",
    )
    mode: Literal["hybrid", "semantic", "keyword"] = Field(
        default="hybrid",
        description="检索模式：默认 hybrid（向量+BM25 RRF融合）；查精确标识符用 keyword；概念改写用 semantic。",
    )
    doc_ids: list[str] | None = Field(
        default=None,
        description="可选：限定只在指定文档 ID 列表内检索。",
    )
    limit: int = Field(
        default=6,
        ge=1,
        le=20,
        description="返回的最大分块条数（默认 6，上限 20）。",
    )


class SearchKnowledgeTool(BaseTool):
    name = "search_knowledge"
    description = (
        "在技术文档与论文知识库中执行混合检索（向量 + BM25 + RRF + Rerank + MMR 去冗）。"
        "返回命中的分块 ID、文档 ID、章节路径和正文；若需查看某分块前后文，请接着调用 read_document。"
    )
    args_schema = SearchKnowledgeArgs
    can_run_concurrently = True
    risk = ToolRisk.READ

    def __init__(
        self,
        retriever: HybridRetriever,
        enable_guardrail: bool = True,
    ) -> None:
        self._retriever = retriever
        self._enable_guardrail = enable_guardrail

    async def execute(
        self,
        args: BaseModel,
        ctx: ToolExecutionContext,
    ) -> tuple[str, dict[str, Any]]:
        assert isinstance(args, SearchKnowledgeArgs)
        resp = await self._retriever.search(
            args.query,
            mode=args.mode,
            doc_ids=args.doc_ids,
            top_k=args.limit,
        )

        lines: list[str] = [
            f"Search summary: requested_mode={resp.requested_mode}, "
            f"effective_mode={resp.effective_mode}, hits={len(resp.hits)}"
        ]
        if resp.mode_fallback:
            lines.append(f"Notice: {resp.mode_fallback}")

        if resp.rerank_rejected:
            lines.append(
                "All candidates were rejected by the reranker as low relevance. "
                "Try reformulating the query or switching to mode='keyword' for exact technical identifiers."
            )
            return "\n".join(lines), {
                "rerank_rejected": True,
                "hit_chunk_ids": [],
                "effective_mode": resp.effective_mode,
                "injection_sanitized": False,
            }

        if not resp.hits:
            lines.append("No matching chunks found. Try broader terms or list_documents to inspect available docs.")
            return "\n".join(lines), {
                "hit_chunk_ids": [],
                "effective_mode": resp.effective_mode,
                "injection_sanitized": False,
            }

        # 同一文档的标题头尽量清晰标注，每条命中携带可精确回溯的 chunk_id / doc_id
        any_sanitized = False
        for rank, hit in enumerate(resp.hits, start=1):
            c = hit.chunk
            content, sanitized = sanitize_retrieved_text(
                c.content,
                enabled=self._enable_guardrail,
            )
            any_sanitized = any_sanitized or sanitized
            sec = f" | section={c.section_path}" if c.section_path else ""
            lines.append(
                f"\n[{rank}] chunk_id={c.chunk_id} | doc_id={c.doc_id} | "
                f"doc=\"{c.doc_title}\" (chunk #{c.chunk_index}){sec} | score={hit.score:.4f}\n"
                f"{content}"
            )

        metadata = {
            "hit_chunk_ids": [h.chunk.chunk_id for h in resp.hits],
            "hit_doc_ids": list(dict.fromkeys(h.chunk.doc_id for h in resp.hits)),
            "effective_mode": resp.effective_mode,
            "rerank_applied": resp.rerank_applied,
            "injection_sanitized": any_sanitized,
        }
        return "\n".join(lines), metadata


# ---------------------------------------------------------------------------
# 2. read_document
# ---------------------------------------------------------------------------


class ReadDocumentArgs(BaseModel):
    target_id: str = Field(
        ...,
        description="要读取的 doc_id（按页读/文档内搜）或 chunk_id（读取该分块及前后邻块）。",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="当 target_id 为 doc_id 时的起始阅读偏移量（从 0 开始）。",
    )
    limit: int = Field(
        default=8,
        ge=1,
        le=30,
        description="单次最多返回的分块数（默认 8，上限 30）。",
    )
    context: int = Field(
        default=1,
        ge=0,
        le=5,
        description="当 target_id 为 chunk_id 时，前后各扩展多少个相邻分块（默认 1，上限 5）。",
    )
    query: str | None = Field(
        default=None,
        description="可选：在目标文档内按空格分词精确查找（忽略大小写，需同时包含全部词）。",
    )


class ReadDocumentTool(BaseTool):
    name = "read_document"
    description = (
        "读取指定文档或分块的原文内容。传入 chunk_id 可展开其前后 context 个相邻分块；"
        "传入 doc_id 可按 offset/limit 分页阅读；附加 query 可在单篇文档内精准定位关键词。"
    )
    args_schema = ReadDocumentArgs
    can_run_concurrently = True
    risk = ToolRisk.READ

    def __init__(
        self,
        store: KnowledgeStore,
        enable_guardrail: bool = True,
    ) -> None:
        self._store = store
        self._enable_guardrail = enable_guardrail

    async def execute(
        self,
        args: BaseModel,
        ctx: ToolExecutionContext,
    ) -> tuple[str, dict[str, Any]]:
        assert isinstance(args, ReadDocumentArgs)

        # 自动判断 target_id 是 chunk_id 还是 doc_id
        anchor_chunk = self._store.get_chunk(args.target_id)
        if anchor_chunk is not None:
            doc = self._store.get_document(anchor_chunk.doc_id)
            doc_chunks = self._store.get_chunks_by_doc(anchor_chunk.doc_id)
        else:
            doc = self._store.get_document(args.target_id)
            doc_chunks = self._store.get_chunks_by_doc(args.target_id) if doc else []

        if doc is None:
            return (
                f"Document or chunk '{args.target_id}' not found. "
                "Use list_documents or search_knowledge to obtain valid IDs.",
                {"found": False},
            )

        header = (
            f"Document: \"{doc.title}\" | doc_id={doc.doc_id} | "
            f"total_chunks={doc.total_chunks}"
        )

        # 模式 A：文档内精准关键词查找（即使传的是 chunk_id 也在其所属文档内查找）
        if args.query and args.query.strip():
            return self._search_inside_doc(header, doc_chunks, args.query.strip(), args.limit)

        # 模式 B：围绕单个 chunk_id 扩展前后相邻上下文
        if anchor_chunk is not None:
            pos = anchor_chunk.chunk_index
            start = max(0, pos - args.context)
            end = min(len(doc_chunks), pos + args.context + 1)
            selected = doc_chunks[start:end]
            body = _format_chunk_slice(
                selected,
                highlight_chunk_id=anchor_chunk.chunk_id,
                enable_guardrail=self._enable_guardrail,
            )
            return (
                f"{header}\nShowing chunks [{start}..{end - 1}] around {anchor_chunk.chunk_id}:\n{body}",
                {"doc_id": doc.doc_id, "returned_chunk_ids": [c.chunk_id for c in selected]},
            )

        # 模式 C：按 doc_id 分页顺序阅读
        start = args.offset
        end = min(len(doc_chunks), start + args.limit)
        selected = doc_chunks[start:end]
        if not selected:
            return (
                f"{header}\nOffset {start} is past the end of document (total_chunks={len(doc_chunks)}).",
                {"doc_id": doc.doc_id, "returned_chunk_ids": []},
            )

        body = _format_chunk_slice(
            selected,
            enable_guardrail=self._enable_guardrail,
        )
        next_hint = f"\nnext_offset={end}" if end < len(doc_chunks) else "\n(End of document)"
        return (
            f"{header}\nShowing chunks [{start}..{end - 1}]:\n{body}{next_hint}",
            {
                "doc_id": doc.doc_id,
                "returned_chunk_ids": [c.chunk_id for c in selected],
                "next_offset": end if end < len(doc_chunks) else None,
            },
        )

    def _search_inside_doc(
        self,
        header: str,
        doc_chunks: list[Chunk],
        query: str,
        limit: int,
    ) -> tuple[str, dict[str, Any]]:
        terms = [t.lower() for t in re.split(r"\s+", query) if t]
        matched_indices = [
            idx
            for idx, c in enumerate(doc_chunks)
            if all(t in f"{c.section_path} {c.content}".lower() for t in terms)
        ]
        if not matched_indices:
            return (
                f"{header}\nNo chunks matched in-document query '{query}'.",
                {"matched_count": 0},
            )

        # 返回命中分块及其前后各 1 块上下文（去重保序）
        chosen_set: set[int] = set()
        for idx in matched_indices[:limit]:
            for neighbor in range(max(0, idx - 1), min(len(doc_chunks), idx + 2)):
                chosen_set.add(neighbor)

        selected = [doc_chunks[i] for i in sorted(chosen_set)]
        body = _format_chunk_slice(
            selected,
            enable_guardrail=self._enable_guardrail,
        )
        more_hint = (
            f"\n(Showing first {limit} of {len(matched_indices)} matching chunks)"
            if len(matched_indices) > limit
            else ""
        )
        return (
            f"{header}\nIn-document matches for '{query}': {len(matched_indices)} chunk(s)\n{body}{more_hint}",
            {
                "matched_count": len(matched_indices),
                "returned_chunk_ids": [c.chunk_id for c in selected],
            },
        )


# ---------------------------------------------------------------------------
# 3. list_documents
# ---------------------------------------------------------------------------


class ListDocumentsArgs(BaseModel):
    keyword: str | None = Field(
        default=None,
        description="可选：按文档标题或文件名子串过滤（忽略大小写）。",
    )
    page: int = Field(default=1, ge=1, description="页码（从 1 开始）。")
    page_size: int = Field(default=20, ge=1, le=100, description="每页返回条数。")


class ListDocumentsTool(BaseTool):
    name = "list_documents"
    description = "列出当前知识库中可用的技术文档和论文清单，返回可直接传给 read_document 的 doc_id。"
    args_schema = ListDocumentsArgs
    can_run_concurrently = True
    risk = ToolRisk.READ

    def __init__(self, store: KnowledgeStore) -> None:
        self._store = store

    async def execute(
        self,
        args: BaseModel,
        ctx: ToolExecutionContext,
    ) -> tuple[str, dict[str, Any]]:
        assert isinstance(args, ListDocumentsArgs)
        all_docs = self._store.list_documents(keyword=args.keyword)
        total = len(all_docs)
        start = (args.page - 1) * args.page_size
        page_docs = all_docs[start : start + args.page_size]

        if not page_docs:
            return f"No documents found (total={total}).", {"total_docs": total, "doc_ids": []}

        lines = [f"Documents (page {args.page}, showing {len(page_docs)}/{total}):"]
        for d in page_docs:
            ftype = d.metadata.get("file_type", "txt")
            lines.append(
                f"- doc_id={d.doc_id} | title=\"{d.title}\" | type={ftype} | chunks={d.total_chunks}"
            )
        return "\n".join(lines), {"total_docs": total, "doc_ids": [d.doc_id for d in page_docs]}


def _format_chunk_slice(
    chunks: list[Chunk],
    *,
    highlight_chunk_id: str | None = None,
    enable_guardrail: bool = True,
) -> str:
    parts: list[str] = []
    for c in chunks:
        content, _ = sanitize_retrieved_text(
            c.content,
            enabled=enable_guardrail,
        )
        mark = " [TARGET]" if c.chunk_id == highlight_chunk_id else ""
        sec = f" | section={c.section_path}" if c.section_path else ""
        parts.append(f"\n--- chunk #{c.chunk_index} (chunk_id={c.chunk_id}{sec}){mark} ---\n{content}")
    return "\n".join(parts)
