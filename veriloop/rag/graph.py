"""轻量级知识图谱与 GraphRAG 多跳召回引擎（veriloop/rag/graph.py）。

设计要点：
1. 零重型图数据库运维成本：基于内存邻接索引（随 KnowledgeStore 从 SQLite 自动重建），
   在文档入库分块时自动抽取 `(head, relation, tail, chunk_id)` 实体关系三元组。
2. 双语 0-Token 规则抽取器：
   - 链式箭头依赖（`A -> B -> C` / `A → B → C`，天然覆盖供应链 BOM 与架构链路）
   - 中文关系谓词（`依赖 / 供应 / 影响 / 属于 / 基于 / 集成 / 装配于 / 导致 / 优于 / 替代`）
   - 英文关系谓词（`depends on / supplies / affects / uses / improves / replaces / powers`）
   - Markdown 结构化属性（章节标题作为主体 + `- 供应商: XXX` / `- 下游影响: YYY`）
3. 1–2 跳 BFS 子图扩展（GraphRAG）：从查询中定位种子实体，沿正反向边扩展 1–2 跳，
   将关联路径上的证据分块以衰减权重送入 `HybridRetriever` 的 RRF 融合通道。
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
from typing import Any

from pydantic import BaseModel

_ARROW_SPLIT_RE = re.compile(r"\s*(?:->|→|⇒|-->)\s*")
_ZH_REL_RE = re.compile(
    r"([A-Za-z0-9\u4e00-\u9fff][\w\u4e00-\u9fff\-/.]{1,28}?)\s*"
    r"(依赖|供应|影响|属于|基于|集成|装配于|用于|导致|优于|替代|负责)\s*"
    r"([A-Za-z0-9\u4e00-\u9fff][\w\u4e00-\u9fff\-/.]{1,28})"
)
_EN_REL_RE = re.compile(
    r"\b([A-Za-z0-9][A-Za-z0-9_\-./ ]{1,30}?)\s+"
    r"(depends on|supplies|affects|impacts|uses|improves|replaces|powers|belongs to)\s+"
    r"([A-Za-z0-9][A-Za-z0-9_\-./ ]{1,30}?)(?=[.,;\n]|$)",
    re.IGNORECASE,
)
_KV_BULLET_RE = re.compile(
    r"^\s*[-*]\s*(供应商|上游|下游|依赖部件|依赖|影响部件|影响车型|影响产线|装配工位|关联系统|核心技术|改进点|Supplier|Depends On|Affects|Component)\s*[:：]\s*(.+)$",
    re.IGNORECASE,
)
_SEP_LIST_RE = re.compile(r"[、,，;/]+")


def _clean_entity(raw: str) -> str:
    text = raw.strip().strip("`\"'“”‘’()（）[]【】")
    text = re.sub(r"^(?:the|a|an|该|此|本)\s+", "", text, flags=re.IGNORECASE)
    return text.strip()


def _norm(entity: str) -> str:
    return re.sub(r"\s+", " ", entity.strip()).lower()


class RelationTriple(BaseModel):
    """知识图谱有向边（携带来源 chunk_id/doc_id 保证 100% 可溯源）。"""

    head: str
    relation: str
    tail: str
    chunk_id: str
    doc_id: str
    confidence: float = 1.0


def extract_triples_from_text(
    text: str,
    *,
    chunk_id: str,
    doc_id: str,
    section_path: str = "",
) -> list[RelationTriple]:
    """从分块正文中提取实体关系三元组（去重保序）。"""
    if not text:
        return []

    triples: list[RelationTriple] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(head: str, rel: str, tail: str, conf: float = 1.0) -> None:
        h = _clean_entity(head)
        r = rel.strip()
        t = _clean_entity(tail)
        if len(h) < 2 or len(t) < 2 or _norm(h) == _norm(t):
            return
        if len(h) > 40 or len(t) > 40:
            return
        key = (_norm(h), r.lower(), _norm(t))
        if key in seen:
            return
        seen.add(key)
        triples.append(
            RelationTriple(
                head=h,
                relation=r,
                tail=t,
                chunk_id=chunk_id,
                doc_id=doc_id,
                confidence=conf,
            )
        )

    # 章节末级标题作为结构化列表的默认主体
    subject = ""
    if section_path:
        parts = [p.strip() for p in section_path.split(">") if p.strip()]
        if parts:
            subject = re.sub(r"^[\d.]+\s*", "", parts[-1]).strip()

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("```"):
            continue

        # 1) 链式箭头依赖：A -> B -> C
        if any(sep in line for sep in ("->", "→", "⇒")):
            clean_line = re.sub(r"^[-*•\d.]+\s*", "", line)
            # 去掉冒号前缀（如 "链路: A -> B -> C"）
            if ":" in clean_line or "：" in clean_line:
                prefix, rest = re.split(r"[:：]", clean_line, maxsplit=1)
                if len(prefix) <= 18 and any(s in rest for s in ("->", "→", "⇒")):
                    clean_line = rest.strip()
            nodes = [_clean_entity(n) for n in _ARROW_SPLIT_RE.split(clean_line)]
            nodes = [n for n in nodes if 2 <= len(n) <= 40]
            if len(nodes) >= 2:
                for i in range(len(nodes) - 1):
                    _add(nodes[i], "flows_to", nodes[i + 1], conf=0.95)
                continue

        # 2) Markdown 结构化属性行（依托章节主体）
        kv_m = _KV_BULLET_RE.match(line)
        if kv_m and subject:
            rel_name = kv_m.group(1).strip()
            raw_vals = kv_m.group(2).strip()
            for val in _SEP_LIST_RE.split(raw_vals):
                _add(subject, rel_name, val, conf=0.95)
            continue

        # 3) 中文关系句式
        for m in _ZH_REL_RE.finditer(line):
            _add(m.group(1), m.group(2), m.group(3), conf=0.85)

        # 4) 英文关系句式
        for m in _EN_REL_RE.finditer(line):
            _add(m.group(1), m.group(2).lower(), m.group(3), conf=0.85)

    return triples


class KnowledgeGraphStore:
    """内存知识图谱索引，支持 1–2 跳 BFS 实体扩展与分块召回打分。"""

    def __init__(self) -> None:
        self.triples: list[RelationTriple] = []
        self._entity_names: dict[str, str] = {}  # norm -> display
        self._adj: dict[str, list[tuple[str, RelationTriple]]] = defaultdict(list)

    def add_chunk(
        self,
        *,
        chunk_id: str,
        doc_id: str,
        content: str,
        section_path: str = "",
    ) -> list[RelationTriple]:
        extracted = extract_triples_from_text(
            content,
            chunk_id=chunk_id,
            doc_id=doc_id,
            section_path=section_path,
        )
        for tr in extracted:
            self.triples.append(tr)
            nh = _norm(tr.head)
            nt = _norm(tr.tail)
            self._entity_names.setdefault(nh, tr.head)
            self._entity_names.setdefault(nt, tr.tail)
            self._adj[nh].append((nt, tr))
            self._adj[nt].append((nh, tr))
        return extracted

    def expand_query(
        self,
        query: str,
        *,
        max_hops: int = 3,
        max_chunks: int = 8,
    ) -> tuple[list[RelationTriple], list[tuple[str, float]]]:
        """从查询定位种子实体，执行 1–2 跳 BFS 扩展，返回 `(相关三元组, [(chunk_id, score)])`。"""
        if not query or not self._entity_names:
            return [], []

        q_norm = _norm(query)
        seeds: list[str] = []
        for ent_norm in self._entity_names:
            if len(ent_norm) >= 2 and ent_norm in q_norm:
                seeds.append(ent_norm)

        # 模糊回退：按英文/数字技术标识（如 SiC-M1200、ET7、FlashAttention-2）匹配实体子串
        if not seeds:
            q_tokens = [
                t.lower()
                for t in re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-]{2,}|[\u4e00-\u9fff]{2,6}", query)
            ]
            for ent_norm in self._entity_names:
                if any(tok in ent_norm for tok in q_tokens):
                    seeds.append(ent_norm)
                    if len(seeds) >= 6:
                        break

        if not seeds:
            return [], []

        visited_nodes: dict[str, int] = {s: 0 for s in seeds}
        queue: deque[tuple[str, int]] = deque((s, 0) for s in seeds)
        traversed: list[RelationTriple] = []
        seen_triples: set[tuple[str, str, str, str]] = set()
        chunk_scores: dict[str, float] = defaultdict(float)

        while queue:
            node, depth = queue.popleft()
            if depth >= max_hops:
                continue
            hop_weight = 1.0 if depth == 0 else (0.7 if depth == 1 else 0.45)
            for neighbor, tr in self._adj.get(node, ()):
                tkey = (_norm(tr.head), tr.relation, _norm(tr.tail), tr.chunk_id)
                if tkey not in seen_triples:
                    seen_triples.add(tkey)
                    traversed.append(tr)
                chunk_scores[tr.chunk_id] += hop_weight * tr.confidence
                if neighbor not in visited_nodes:
                    visited_nodes[neighbor] = depth + 1
                    queue.append((neighbor, depth + 1))

        ranked_chunks = sorted(chunk_scores.items(), key=lambda x: x[1], reverse=True)[:max_chunks]
        return traversed[:24], ranked_chunks

    def summary(self, *, sample_limit: int = 40) -> dict[str, Any]:
        return {
            "entity_count": len(self._entity_names),
            "triple_count": len(self.triples),
            "sample_triples": [t.model_dump() for t in self.triples[:sample_limit]],
        }
