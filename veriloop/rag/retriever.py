"""混合检索引擎（Vector + BM25 + RRF + Cross-Encoder Rerank + MMR 去冗）。

算法与工程亮点（借鉴 WeKnora 检索管线并保持纯 Python 透明实现，便于二次开发与消融分析）：
1. 中英代码混合分词器（tokenize_for_bm25）：保留英文/代码标识符（如 FlashAttention-2、bge-m3），
   中文采用字 unigram + bigram 组合，零外部词典依赖即可稳定命中专业术语。
2. 透明 Okapi BM25 索引（k1=1.5, b=0.75）+ 余弦向量检索 + RRF 倒数排名融合（k=60）。
3. 优雅模式降级：无向量索引时，hybrid/semantic 自动降级为 keyword 并在返回结果显式标注
   `mode_fallback`，绝不静默失效。
4. 硅基流动 Rerank 重排（BAAI/bge-reranker-v2-m3）：送入重排的文本拼接「文档标题 + 章节路径 + 正文」；
   全未达阈值时执行 WeKnora 式保底抢救（保留 >=0.10 的最高分），否则标注 `rerank_rejected`
   提示 Agent 改用 keyword 精确查标识符。
5. MMR（Maximal Marginal Relevance, lambda=0.7）多样性去冗：消除相邻重叠分块扎堆占用上下文。
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any, Literal, Protocol

from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from veriloop.config.settings import Settings
from veriloop.rag.graph import KnowledgeGraphStore
from veriloop.rag.ingestion import Chunk, Document

SearchMode = Literal["hybrid", "semantic", "keyword"]

_ASCII_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9_.\-/+]*", re.IGNORECASE)
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """面向技术文档与论文的中英混合分词器。

    - 英文、数字与代码/公式标识符（如 `Qwen2.5-7B`, `O(n^2)`, `search_knowledge`）整体小写保留；
    - 连续中文片段切分为单字 + 双字 bigram，在无分词词典依赖的前提下兼顾召回与精确短语匹配。
    """
    tokens: list[str] = []
    for m in _ASCII_TOKEN_RE.finditer(text):
        tok = m.group(0).lower().strip("._-/+")
        if tok:
            tokens.append(tok)
            # 同时拆分带下划线/连字符的复合词（如 FlashAttention-2 -> flashattention, search_knowledge -> search, knowledge）
            raw_parts = [p for p in re.split(r"[_.\-/+]+", tok) if p]
            if len(raw_parts) > 1:
                tokens.extend(p for p in raw_parts if len(p) >= 2)

    for m in _CJK_RUN_RE.finditer(text):
        run = m.group(0)
        for ch in run:
            tokens.append(ch)
        for i in range(len(run) - 1):
            tokens.append(run[i : i + 2])

    return tokens


class BM25Index:
    """轻量 Okapi BM25 倒排索引（k1=1.5, b=0.75）。"""

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_ids: list[str] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._tf: list[Counter[str]] = []
        self._df: Counter[str] = Counter()

    def build(self, items: list[tuple[str, str]]) -> None:
        """基于 `(chunk_id, searchable_text)` 列表重建索引。"""
        self._doc_ids = []
        self._doc_lens = []
        self._tf = []
        self._df = Counter()

        for cid, text in items:
            toks = tokenize_for_bm25(text)
            counts = Counter(toks)
            self._doc_ids.append(cid)
            self._doc_lens.append(len(toks))
            self._tf.append(counts)
            for term in counts:
                self._df[term] += 1

        total_len = sum(self._doc_lens)
        self._avgdl = (total_len / len(self._doc_ids)) if self._doc_ids else 0.0

    def search(
        self,
        query: str,
        *,
        top_k: int = 30,
        allowed_chunk_ids: set[str] | None = None,
    ) -> list[tuple[str, float]]:
        if not self._doc_ids or self._avgdl == 0:
            return []

        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []

        n_docs = len(self._doc_ids)
        scored: list[tuple[str, float]] = []

        for idx, cid in enumerate(self._doc_ids):
            if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                continue
            dl = self._doc_lens[idx]
            tf_map = self._tf[idx]
            score = 0.0
            for term in q_tokens:
                tf = tf_map.get(term, 0)
                if tf == 0:
                    continue
                df = self._df.get(term, 0)
                # Robertson-Sparck Jones IDF（平滑保证非负）
                idf = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
                score += idf * (tf * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scored.append((cid, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


class RetrievalModelProvider(Protocol):
    """向量与重排模型协议（方便单测注入确定性 Fake 实现，无需消耗真实额度）。"""

    async def embed_texts(self, texts: list[str]) -> list[list[float]]: ...

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]: ...


class SiliconFlowRetrievalClient:
    """对接硅基流动 `/v1/embeddings` 与 `/v1/rerank` 接口。"""

    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None) -> None:
        self._settings = settings
        self._client = client or AsyncOpenAI(
            api_key=settings.siliconflow_api_key or "missing-api-key",
            base_url=settings.siliconflow_base_url,
            max_retries=1,
        )

    async def embed_texts(self, texts: list[str], *, batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            resp = await self._client.embeddings.create(
                model=self._settings.embed_model,
                input=batch,
            )
            ordered = sorted(resp.data, key=lambda d: d.index)
            vectors.extend([_l2_normalize(list(item.embedding)) for item in ordered])
        return vectors

    async def rerank(
        self,
        query: str,
        documents: list[str],
        *,
        top_n: int,
    ) -> list[tuple[int, float]]:
        if not documents:
            return []
        # 复用 AsyncOpenAI 底层连接池与鉴权头，直接请求硅基流动 `/v1/rerank`
        payload = {
            "model": self._settings.rerank_model,
            "query": query,
            "documents": documents,
            "top_n": min(top_n, len(documents)),
            "return_documents": False,
        }
        raw: Any = await self._client.post("/rerank", body=payload, cast_to=object)
        results = raw.get("results", []) if isinstance(raw, dict) else []
        parsed: list[tuple[int, float]] = []
        for item in results:
            if isinstance(item, dict) and "index" in item:
                score = float(item.get("relevance_score", item.get("score", 0.0)))
                parsed.append((int(item["index"]), score))
        parsed.sort(key=lambda x: x[1], reverse=True)
        return parsed


class SearchHit(BaseModel):
    chunk: Chunk
    score: float
    source: str  # "hybrid" | "semantic" | "keyword" | "reranked"


class SearchResponse(BaseModel):
    hits: list[SearchHit] = Field(default_factory=list)
    requested_mode: SearchMode
    effective_mode: SearchMode
    mode_fallback: str | None = None
    rerank_applied: bool = False
    rerank_rejected: bool = False
    total_candidates: int = 0
    graph_hits: int = 0
    graph_triples: list[dict[str, Any]] = Field(default_factory=list)


class KnowledgeStore:
    """内存知识库存储（Step 5 会无缝衔接 SQLite 持久化）。"""

    def __init__(self) -> None:
        self.documents: dict[str, Document] = {}
        self.chunks: dict[str, Chunk] = {}
        self.doc_chunks: dict[str, list[Chunk]] = {}
        self.embeddings: dict[str, list[float]] = {}
        self.bm25 = BM25Index()
        self.graph = KnowledgeGraphStore()

    def add_document(
        self,
        doc: Document,
        chunks: list[Chunk],
        embeddings: list[list[float]] | None = None,
    ) -> None:
        sorted_chunks = sorted(chunks, key=lambda c: c.chunk_index)
        doc.total_chunks = len(sorted_chunks)
        self.documents[doc.doc_id] = doc
        self.doc_chunks[doc.doc_id] = sorted_chunks

        for idx, chunk in enumerate(sorted_chunks):
            self.chunks[chunk.chunk_id] = chunk
            if embeddings is not None and idx < len(embeddings):
                self.embeddings[chunk.chunk_id] = _l2_normalize(embeddings[idx])
            self.graph.add_chunk(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                content=chunk.content,
                section_path=chunk.section_path,
            )

        self._rebuild_bm25()

    def get_document(self, doc_id: str) -> Document | None:
        return self.documents.get(doc_id)

    def get_chunk(self, chunk_id: str) -> Chunk | None:
        return self.chunks.get(chunk_id)

    def get_chunks_by_doc(self, doc_id: str) -> list[Chunk]:
        return self.doc_chunks.get(doc_id, [])

    def list_documents(self, *, keyword: str | None = None) -> list[Document]:
        docs = list(self.documents.values())
        if keyword:
            kw = keyword.lower().strip()
            docs = [
                d
                for d in docs
                if kw in d.title.lower() or kw in str(d.metadata.get("file_name", "")).lower()
            ]
        return sorted(docs, key=lambda d: d.title.lower())

    def has_vectors(self) -> bool:
        return len(self.embeddings) > 0

    def _rebuild_bm25(self) -> None:
        items = [
            (c.chunk_id, f"{c.doc_title} {c.section_path} {c.content}")
            for c in self.chunks.values()
        ]
        self.bm25.build(items)


class HybridRetriever:
    """四阶段混合检索引擎：双路召回 → RRF 融合 → Rerank 重排 → MMR 去冗。"""

    def __init__(
        self,
        store: KnowledgeStore,
        provider: RetrievalModelProvider | None = None,
        *,
        rrf_k: int = 60,
        rerank_threshold: float = 0.25,
        rerank_rescue_floor: float = 0.10,
        mmr_lambda: float = 0.7,
        enable_graph_rag: bool = True,
        cache: Any | None = None,
        circuit_breaker: Any | None = None,
    ) -> None:
        self._store = store
        self._provider = provider
        self._rrf_k = rrf_k
        self._rerank_threshold = rerank_threshold
        self._rerank_rescue_floor = rerank_rescue_floor
        self._mmr_lambda = mmr_lambda
        self._enable_graph_rag = enable_graph_rag
        self._cache = cache
        self._circuit_breaker = circuit_breaker

    async def index_document(self, doc: Document, chunks: list[Chunk]) -> None:
        """入库并自动计算分块向量（若配置了 provider）；无 provider 时仅建 BM25 索引。"""
        vectors: list[list[float]] | None = None
        if self._provider is not None and chunks:
            texts = [_format_chunk_for_model(c) for c in chunks]
            vectors = await self._provider.embed_texts(texts)
        self._store.add_document(doc, chunks, embeddings=vectors)

    async def _embed_query_cached(self, query: str) -> list[float] | None:
        """查询向量化（带缓存与熔断保护）；任何异常返回 None 以安全降级到 BM25。"""
        cache_key = f"emb:{hashlib.sha256(query.encode('utf-8')).hexdigest()[:24]}"
        if self._cache is not None:
            try:
                cached = await self._cache.get(cache_key)
            except Exception:
                cached = None
            if cached is not None:
                return [float(x) for x in cached]

        provider = self._provider
        if provider is None:
            return None

        async def _call_provider() -> list[list[float]]:
            return await provider.embed_texts([query])

        try:
            if self._circuit_breaker is not None:
                vectors = await self._circuit_breaker.call(_call_provider)
            else:
                vectors = await _call_provider()
        except Exception:
            return None

        if not vectors:
            return None
        vector = list(vectors[0])
        if self._cache is not None:
            try:
                await self._cache.set(cache_key, vector, ttl_sec=600.0)
            except Exception:
                pass
        return vector

    async def search(
        self,
        query: str,
        *,
        mode: SearchMode = "hybrid",
        doc_ids: list[str] | None = None,
        top_k: int = 6,
        candidate_pool: int = 30,
        use_rerank: bool = True,
    ) -> SearchResponse:
        graph_ranked: list[tuple[str, float]] = []
        graph_triples_dicts: list[dict[str, Any]] = []
        allowed_chunk_ids = self._resolve_allowed_chunk_ids(doc_ids)
        if allowed_chunk_ids is not None and not allowed_chunk_ids:
            return SearchResponse(
                requested_mode=mode,
                effective_mode=mode,
                graph_hits=len(graph_ranked),
                graph_triples=graph_triples_dicts,
            )

        effective_mode: SearchMode = mode
        mode_fallback: str | None = None

        # 能力降级：缺少向量索引或未配置 Embedding 客户端时，自动回退 keyword
        can_semantic = self._provider is not None and self._store.has_vectors()
        if mode in ("hybrid", "semantic") and not can_semantic:
            effective_mode = "keyword"
            mode_fallback = "vector index unavailable; fell back to BM25 keyword search"

        # ---------- Stage 1: 多路召回（BM25 + Vector + GraphRAG）& RRF 融合 ----------
        bm25_ranked: list[tuple[str, float]] = []
        vec_ranked: list[tuple[str, float]] = []

        if effective_mode in ("hybrid", "keyword"):
            bm25_ranked = self._store.bm25.search(
                query,
                top_k=candidate_pool,
                allowed_chunk_ids=allowed_chunk_ids,
            )

        if effective_mode in ("hybrid", "semantic"):
            assert self._provider is not None
            q_vec = await self._embed_query_cached(query)
            if q_vec is not None:
                vec_ranked = self._vector_search(
                    q_vec,
                    top_k=candidate_pool,
                    allowed_chunk_ids=allowed_chunk_ids,
                )
            elif effective_mode == "semantic":
                effective_mode = "keyword"
                mode_fallback = "embedding circuit open/failed; fell back to BM25"
                bm25_ranked = self._store.bm25.search(
                    query,
                    top_k=candidate_pool,
                    allowed_chunk_ids=allowed_chunk_ids,
                )

        if self._enable_graph_rag and self._store.graph.triples:
            traversed, raw_graph_chunks = self._store.graph.expand_query(
                query,
                max_hops=3,
                max_chunks=candidate_pool,
            )
            if allowed_chunk_ids is not None:
                raw_graph_chunks = [
                    (cid, sc) for cid, sc in raw_graph_chunks if cid in allowed_chunk_ids
                ]
            graph_ranked = raw_graph_chunks
            graph_triples_dicts = [t.model_dump() for t in traversed[:12]]

        channels: list[list[tuple[str, float]]] = []
        if effective_mode == "hybrid":
            if vec_ranked:
                channels.append(vec_ranked)
            if bm25_ranked:
                channels.append(bm25_ranked)
        elif effective_mode == "semantic":
            if vec_ranked:
                channels.append(vec_ranked)
        else:
            if bm25_ranked:
                channels.append(bm25_ranked)

        if graph_ranked:
            channels.append(graph_ranked)

        if len(channels) > 1:
            fused = _rrf_fuse(channels, k=self._rrf_k)
        elif len(channels) == 1:
            fused = channels[0]
        else:
            fused = []

        if not fused:
            return SearchResponse(
                requested_mode=mode,
                effective_mode=effective_mode,
                mode_fallback=mode_fallback,
                graph_hits=len(graph_ranked),
                graph_triples=graph_triples_dicts,
            )

        candidates = [
            (self._store.chunks[cid], score)
            for cid, score in fused[:candidate_pool]
            if cid in self._store.chunks
        ]

        # ---------- Stage 2: Cross-Encoder Rerank ----------
        rerank_applied = False
        rerank_rejected = False
        ranked_chunks: list[tuple[Chunk, float, str]]

        if use_rerank and self._provider is not None and len(candidates) > 0:
            doc_texts = [_format_chunk_for_model(c) for c, _ in candidates]
            reranked = await self._provider.rerank(query, doc_texts, top_n=len(candidates))
            if reranked:
                rerank_applied = True
                above = [
                    (candidates[idx][0], score, "reranked")
                    for idx, score in reranked
                    if score >= self._rerank_threshold
                ]
                if above:
                    ranked_chunks = above
                else:
                    # WeKnora 保底抢救：全部低于阈值时，保留得分 >= rescue_floor 的最佳候选
                    best_idx, best_score = reranked[0]
                    if best_score >= self._rerank_rescue_floor:
                        ranked_chunks = [(candidates[best_idx][0], best_score, "reranked")]
                    else:
                        rerank_rejected = True
                        ranked_chunks = []
            else:
                ranked_chunks = [(c, s, effective_mode) for c, s in candidates]
        else:
            ranked_chunks = [(c, s, effective_mode) for c, s in candidates]

        if not ranked_chunks:
            return SearchResponse(
                requested_mode=mode,
                effective_mode=effective_mode,
                mode_fallback=mode_fallback,
                rerank_applied=rerank_applied,
                rerank_rejected=rerank_rejected,
                total_candidates=len(candidates),
                graph_hits=len(graph_ranked),
                graph_triples=graph_triples_dicts,
            )

        # ---------- Stage 3: MMR 多样性去冗 ----------
        selected = self._mmr_select(ranked_chunks, top_k=top_k)

        return SearchResponse(
            hits=[SearchHit(chunk=c, score=round(s, 4), source=src) for c, s, src in selected],
            requested_mode=mode,
            effective_mode=effective_mode,
            mode_fallback=mode_fallback,
            rerank_applied=rerank_applied,
            rerank_rejected=rerank_rejected,
            total_candidates=len(candidates),
            graph_hits=len(graph_ranked),
            graph_triples=graph_triples_dicts,
        )

    def _resolve_allowed_chunk_ids(self, doc_ids: list[str] | None) -> set[str] | None:
        if not doc_ids:
            return None
        allowed: set[str] = set()
        for did in doc_ids:
            for c in self._store.get_chunks_by_doc(did):
                allowed.add(c.chunk_id)
        return allowed

    def _vector_search(
        self,
        query_vec: list[float],
        *,
        top_k: int,
        allowed_chunk_ids: set[str] | None,
    ) -> list[tuple[str, float]]:
        q_norm = _l2_normalize(query_vec)
        scored: list[tuple[str, float]] = []
        for cid, vec in self._store.embeddings.items():
            if allowed_chunk_ids is not None and cid not in allowed_chunk_ids:
                continue
            sim = _dot(q_norm, vec)
            if sim > 0.0:
                scored.append((cid, sim))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def _mmr_select(
        self,
        ranked: list[tuple[Chunk, float, str]],
        *,
        top_k: int,
    ) -> list[tuple[Chunk, float, str]]:
        """Maximal Marginal Relevance：在相关性与多样性之间取平衡（lambda=0.7）。"""
        if len(ranked) <= 1 or top_k <= 1:
            return ranked[:top_k]

        # 采用相对最高分比值归一化（score / max_rel），避免 min-max 拉伸把高分候选人为压成 0
        max_rel = max(r[1] for r in ranked)
        min_rel = min(r[1] for r in ranked)

        def _norm_rel(score: float) -> float:
            if min_rel >= 0.0 and max_rel > 1e-9:
                return score / max_rel
            span = max_rel - min_rel
            if span <= 1e-9:
                return 1.0
            return (score - min_rel) / span

        selected: list[tuple[Chunk, float, str]] = [ranked[0]]
        remaining = list(ranked[1:])

        # 缓存词集合，无向量时退化为 Jaccard 相似度
        token_cache: dict[str, set[str]] = {}

        def _pair_sim(a: Chunk, b: Chunk) -> float:
            va = self._store.embeddings.get(a.chunk_id)
            vb = self._store.embeddings.get(b.chunk_id)
            if va is not None and vb is not None and len(va) == len(vb):
                return max(0.0, _dot(va, vb))
            ta = token_cache.setdefault(a.chunk_id, set(tokenize_for_bm25(a.content)))
            tb = token_cache.setdefault(b.chunk_id, set(tokenize_for_bm25(b.content)))
            if not ta or not tb:
                return 0.0
            return len(ta & tb) / len(ta | tb)

        while remaining and len(selected) < top_k:
            best_idx = 0
            best_mmr = -1e9
            for idx, (cand_chunk, cand_score, _) in enumerate(remaining):
                rel = _norm_rel(cand_score)
                max_sim = max(_pair_sim(cand_chunk, sel_chunk) for sel_chunk, _, _ in selected)
                mmr_val = self._mmr_lambda * rel - (1.0 - self._mmr_lambda) * max_sim
                if mmr_val > best_mmr:
                    best_mmr = mmr_val
                    best_idx = idx
            selected.append(remaining.pop(best_idx))

        return selected


def _format_chunk_for_model(chunk: Chunk) -> str:
    header = f"[{chunk.doc_title}]"
    if chunk.section_path:
        header = f"[{chunk.doc_title} | {chunk.section_path}]"
    return f"{header}\n{chunk.content}"


def _rrf_fuse(
    ranked_lists: list[list[tuple[str, float]]],
    *,
    k: int = 60,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion：不依赖各路打分量纲，直接基于排名倒数融合。"""
    scores: dict[str, float] = {}
    for rlist in ranked_lists:
        for rank, (cid, _) in enumerate(rlist, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(x * x for x in vec))
    if norm <= 1e-12:
        return vec
    return [x / norm for x in vec]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b, strict=False))
