"""Step 4 离线单元测试：验证结构感知分块、BM25/RRF/Rerank/MMR 混合检索与 RAG 黄金三工具。"""

from __future__ import annotations

import pytest

from veriloop.core.types import ToolCall
from veriloop.rag.ingestion import Document, chunk_markdown
from veriloop.rag.retriever import HybridRetriever, KnowledgeStore, tokenize_for_bm25
from veriloop.tools.base import ToolExecutionContext
from veriloop.tools.rag_tools import ListDocumentsTool, ReadDocumentTool, SearchKnowledgeTool
from veriloop.tools.registry import ToolRegistry


SAMPLE_PAPER = """# Attention Is All You Need

## 1 Introduction
Recurrent models factor computation along symbol positions, limiting parallelization within training examples.

## 2 Architecture
### 2.1 Scaled Dot-Product Attention
We compute the dot products of the query with all keys, divide each by sqrt(d_k), and apply a softmax function.

```python
# 这行 Python 注释绝对不能被误判为 Markdown 一级标题
def scaled_dot_product(q, k, v, d_k):
    return softmax((q @ k.T) / (d_k ** 0.5)) @ v
```

### 2.2 Multi-Head Attention
Multi-head attention allows the model to jointly attend to information from different representation subspaces.
"""


class _FakeRetrievalProvider:
    """确定性假 Embedding + Rerank 提供器，离线验证 RRF、Rerank 阈值与 MMR 逻辑。"""

    def __init__(self, rerank_scores: list[float] | None = None) -> None:
        self._rerank_scores = rerank_scores

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        vecs: list[list[float]] = []
        for t in texts:
            low = t.lower()
            # 3 维语义特征：[attention/softmax, recurrent/parallel, multi-head/subspace]
            vecs.append(
                [
                    1.0 if ("softmax" in low or "sqrt" in low or "dot-product" in low) else 0.05,
                    1.0 if ("recurrent" in low or "parallel" in low) else 0.05,
                    1.0 if ("multi-head" in low or "subspace" in low) else 0.05,
                ]
            )
        return vecs

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        if self._rerank_scores is not None:
            pairs = [(i, self._rerank_scores[i]) for i in range(min(len(documents), len(self._rerank_scores)))]
            pairs.sort(key=lambda x: x[1], reverse=True)
            return pairs[:top_n]
        # 默认按 query 词重合率打分
        q_set = set(tokenize_for_bm25(query))
        scored = []
        for i, d in enumerate(documents):
            d_set = set(tokenize_for_bm25(d))
            overlap = len(q_set & d_set) / max(1, len(q_set))
            scored.append((i, overlap))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_n]


def test_chunk_markdown_preserves_section_path_and_code_fences() -> None:
    doc = Document(title="Transformer")
    chunks = chunk_markdown(SAMPLE_PAPER, doc_id=doc.doc_id, doc_title=doc.title, chunk_size=600)

    # 代码块内的 `# 这行 Python 注释` 不能生成假标题章节
    paths = [c.section_path for c in chunks]
    assert not any("Python 注释" in p for p in paths)
    assert any("2 Architecture > 2.1 Scaled Dot-Product Attention" in p for p in paths)
    assert any("2 Architecture > 2.2 Multi-Head Attention" in p for p in paths)
    # chunk_index 严格从 0 连续递增
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_bilingual_tokenizer_handles_code_identifiers_and_cjk() -> None:
    toks = tokenize_for_bm25("FlashAttention-2 显存优化与 search_knowledge 检索")
    assert "flashattention-2" in toks
    assert "search_knowledge" in toks
    assert "search" in toks and "knowledge" in toks
    assert "显存" in toks and "优化" in toks


@pytest.mark.asyncio
async def test_hybrid_retrieval_rerank_and_mode_fallback() -> None:
    # 1. 无向量 provider 时，hybrid 自动降级为 BM25 keyword 并显式报告 fallback
    store_kw = KnowledgeStore()
    doc = Document(title="Transformer")
    chunks = chunk_markdown(SAMPLE_PAPER, doc_id=doc.doc_id, doc_title=doc.title, chunk_size=600)
    retriever_kw = HybridRetriever(store_kw, provider=None)
    await retriever_kw.index_document(doc, chunks)

    resp_kw = await retriever_kw.search("sqrt(d_k) softmax", mode="hybrid", top_k=3)
    assert resp_kw.effective_mode == "keyword"
    assert resp_kw.mode_fallback is not None
    assert len(resp_kw.hits) >= 1
    assert "Scaled Dot-Product Attention" in resp_kw.hits[0].chunk.section_path

    # 2. 有向量 + Rerank provider 时，完整走 hybrid -> RRF -> Rerank -> MMR
    store_hyb = KnowledgeStore()
    retriever_hyb = HybridRetriever(store_hyb, provider=_FakeRetrievalProvider())
    await retriever_hyb.index_document(doc, chunks)

    resp_hyb = await retriever_hyb.search("multi-head subspace", mode="hybrid", top_k=2)
    assert resp_hyb.effective_mode == "hybrid"
    assert resp_hyb.rerank_applied is True
    assert resp_hyb.rerank_rejected is False
    assert "Multi-Head Attention" in resp_hyb.hits[0].chunk.section_path


@pytest.mark.asyncio
async def test_rerank_rejection_and_mmr_dedup() -> None:
    store = KnowledgeStore()
    doc = Document(title="DupDoc")
    # 两条几乎完全重复的分块 + 一条互补分块
    from veriloop.rag.ingestion import Chunk

    c0 = Chunk(doc_id=doc.doc_id, doc_title="DupDoc", chunk_index=0, content="FlashAttention reduces HBM IO via tiling.")
    c1 = Chunk(doc_id=doc.doc_id, doc_title="DupDoc", chunk_index=1, content="FlashAttention reduces HBM IO via tiling and recomputation.")
    c2 = Chunk(doc_id=doc.doc_id, doc_title="DupDoc", chunk_index=2, content="FlashAttention-2 improves warp partitioning across sequence length.")
    store.add_document(doc, [c0, c1, c2])

    # MMR 应把与 c0 几乎重复的 c1 排到互补的 c2 后面
    retriever = HybridRetriever(store, provider=None, mmr_lambda=0.5)
    resp = await retriever.search("FlashAttention", mode="keyword", top_k=2, use_rerank=False)
    selected_ids = [h.chunk.chunk_id for h in resp.hits]
    assert len(selected_ids) == 2
    assert c2.chunk_id in selected_ids

    # 所有 Rerank 分数均低于 rescue_floor (0.10) 时，标记 rerank_rejected=True
    low_provider = _FakeRetrievalProvider(rerank_scores=[0.02, 0.01, 0.01])
    store2 = KnowledgeStore()
    retriever2 = HybridRetriever(store2, provider=low_provider)
    await retriever2.index_document(doc, [c0, c1, c2])
    resp_rej = await retriever2.search("FlashAttention", mode="hybrid", top_k=2)
    assert resp_rej.rerank_rejected is True
    assert resp_rej.hits == []


@pytest.mark.asyncio
async def test_rag_golden_three_tools_end_to_end() -> None:
    store = KnowledgeStore()
    doc = Document(title="Attention Is All You Need", metadata={"file_type": "md"})
    chunks = chunk_markdown(SAMPLE_PAPER, doc_id=doc.doc_id, doc_title=doc.title, chunk_size=300)
    retriever = HybridRetriever(store, provider=None)
    await retriever.index_document(doc, chunks)

    reg = ToolRegistry()
    reg.register(ListDocumentsTool(store))
    reg.register(SearchKnowledgeTool(retriever))
    reg.register(ReadDocumentTool(store))

    ctx = ToolExecutionContext()

    # 1. list_documents
    res_list = await reg.execute_batch([ToolCall(id="1", name="list_documents", arguments_raw="{}")], ctx)
    assert res_list[0].success and doc.doc_id in res_list[0].output

    # 2. search_knowledge
    res_search = await reg.execute_batch(
        [ToolCall(id="2", name="search_knowledge", arguments_raw='{"query": "scaled_dot_product", "mode": "keyword"}')],
        ctx,
    )
    assert res_search[0].success
    hit_cid = res_search[0].metadata["hit_chunk_ids"][0]

    # 3. read_document（按 chunk_id 扩展前后邻块 + 按 doc_id 文档内搜索）
    res_read_chunk, res_read_query = await reg.execute_batch(
        [
            ToolCall(id="3", name="read_document", arguments_raw=f'{{"target_id": "{hit_cid}", "context": 1}}'),
            ToolCall(id="4", name="read_document", arguments_raw=f'{{"target_id": "{doc.doc_id}", "query": "Multi-Head subspaces"}}'),
        ],
        ctx,
    )
    assert res_read_chunk.success and "[TARGET]" in res_read_chunk.output
    assert res_read_query.success and "In-document matches" in res_read_query.output
