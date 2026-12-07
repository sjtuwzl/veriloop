"""文档解析与结构感知分块（Heading & Code-Block Aware Ingestion）。

针对场景 B（技术文档 / 论文研读）的专门设计：
1. 章节面包屑（section_path）：维护 Markdown 标题栈（如 `2 Architecture > 2.1 Attention`），
   每个 Chunk 自动携带所属章节路径，检索与重排时拼入上下文，显著提升技术文档召回精度。
2. 代码围栏保护：识别 ``` 代码块，绝不把 Python 里的 `# 注释` 误判为 Markdown 一级标题，
   并尽量按段落边界切分而非硬截断。
3. 严格阅读序编号（chunk_index = 0, 1, 2...）：保证 `read_document(chunk_id, context=k)`
   能精准拉取前后相邻上下文。
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE_RE = re.compile(r"^\s*(```|~~~)")


class Document(BaseModel):
    """入库文档元信息（内部持真实 UUID，Step 5 会在模型边界隔离为短句柄 dN）。"""

    doc_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    title: str
    source_path: str = ""
    total_chunks: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """文档分块实体（内部持真实 UUID，Step 5 会在模型边界隔离为短句柄 cN）。"""

    chunk_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    doc_id: str
    doc_title: str
    chunk_index: int
    section_path: str = ""
    content: str
    char_start: int = 0
    char_end: int = 0


def chunk_markdown(
    text: str,
    *,
    doc_id: str,
    doc_title: str,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[Chunk]:
    """按章节结构与段落边界切分 Markdown / 技术文档。

    切分流程：
    1. 按行扫描，维护代码围栏状态与标题层级栈，切出逻辑 Section（每个 Section 带完整 section_path）。
    2. 对超过 chunk_size 的 Section，按空行段落（不破坏围栏代码块）贪心拼接，并在相邻分块间保留 chunk_overlap。
    3. 为所有分块赋予连续递增的 chunk_index。
    """
    sections = _split_into_sections(text)
    chunks: list[Chunk] = []
    chunk_index = 0

    for section_path, body, sec_start in sections:
        cleaned = body.strip()
        if not cleaned:
            continue

        pieces = _split_section_body(cleaned, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        cursor = 0
        for piece in pieces:
            rel_pos = body.find(piece[:40], cursor)
            abs_start = sec_start + (rel_pos if rel_pos != -1 else cursor)
            abs_end = abs_start + len(piece)
            if rel_pos != -1:
                cursor = rel_pos + max(1, len(piece) - chunk_overlap)

            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    doc_title=doc_title,
                    chunk_index=chunk_index,
                    section_path=section_path,
                    content=piece,
                    char_start=abs_start,
                    char_end=abs_end,
                )
            )
            chunk_index += 1

    return chunks


def load_document_from_file(
    file_path: str | Path,
    *,
    title: str | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> tuple[Document, list[Chunk]]:
    """从本地文件加载文档并切分为 Chunk 列表（原生支持 .md/.txt/.py，安装 pypdf 后支持 .pdf）。"""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Document file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".pdf":
        text = _read_pdf_text(path)
    else:
        text = path.read_text(encoding="utf-8", errors="replace")

    doc_title = title or path.stem
    doc = Document(
        title=doc_title,
        source_path=str(path.resolve()),
        metadata={"file_type": suffix.lstrip(".") or "txt", "file_name": path.name},
    )
    chunks = chunk_markdown(
        text,
        doc_id=doc.doc_id,
        doc_title=doc.title,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    doc.total_chunks = len(chunks)
    return doc, chunks


def _read_pdf_text(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ImportError(
            "PDF parsing requires `pypdf`. Install it with: pip install pypdf"
        ) from exc

    reader = PdfReader(str(path))
    pages: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            pages.append(f"## Page {idx}\n\n{extracted}")
    return "\n\n".join(pages)


def _split_into_sections(text: str) -> list[tuple[str, str, int]]:
    """按 Markdown 标题切分章节，返回 `(section_path, body, char_offset)` 列表。"""
    lines = text.splitlines(keepends=True)
    heading_stack: list[tuple[int, str]] = []  # [(level, title)]
    sections: list[tuple[str, str, int]] = []

    buf: list[str] = []
    sec_start = 0
    offset = 0
    in_fence = False
    fence_marker = ""

    def _current_path() -> str:
        return " > ".join(h_title for _, h_title in heading_stack)

    def _flush() -> None:
        if buf:
            sections.append((_current_path(), "".join(buf), sec_start))
            buf.clear()

    for line in lines:
        fence_m = _FENCE_RE.match(line)
        if fence_m:
            marker = fence_m.group(1)
            if not in_fence:
                in_fence = True
                fence_marker = marker
            elif marker == fence_marker:
                in_fence = False
                fence_marker = ""
            buf.append(line)
            offset += len(line)
            continue

        if not in_fence:
            heading_m = _HEADING_RE.match(line.strip())
            if heading_m:
                _flush()
                level = len(heading_m.group(1))
                h_title = heading_m.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, h_title))
                sec_start = offset
                buf.append(line)
                offset += len(line)
                continue

        buf.append(line)
        offset += len(line)

    _flush()
    return sections


def _split_section_body(
    body: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """在单章节内按段落/代码块原子单元拼装分块，超长单段再按字符滑窗切分。"""
    if len(body) <= chunk_size:
        return [body]

    blocks = _split_paragraphs_preserving_fences(body)
    chunks: list[str] = []
    current = ""

    for block in blocks:
        if not block:
            continue

        candidate = f"{current}\n\n{block}" if current else block
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            # 从上一块末尾提取 overlap 引导下一块，避免跨块丢上下文
            overlap_prefix = current[-chunk_overlap:].lstrip() if chunk_overlap > 0 else ""
            current = f"{overlap_prefix}\n\n{block}" if overlap_prefix else block
        else:
            current = block

        # 若单个 block 本身超过 chunk_size，按滑窗硬切
        while len(current) > chunk_size:
            chunks.append(current[:chunk_size].rstrip())
            step = max(1, chunk_size - chunk_overlap)
            current = current[step:].lstrip()

    if current.strip():
        chunks.append(current.strip())
    return chunks


def _split_paragraphs_preserving_fences(text: str) -> list[str]:
    """按空行切分段落，但保持 ``` 代码块内部完整不被拆散。"""
    blocks: list[str] = []
    buf: list[str] = []
    in_fence = False

    for line in text.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
            buf.append(line)
            continue

        if not in_fence and not line.strip():
            if buf:
                blocks.append("\n".join(buf).strip())
                buf.clear()
        else:
            buf.append(line)

    if buf:
        blocks.append("\n".join(buf).strip())
    return blocks
