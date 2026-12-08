"""下载 arXiv 论文 HTML 并清洗为结构清晰的 Markdown（保留章节标题层级），供 VeriLoop 评测语料使用。"""

from __future__ import annotations

import html
import re
import shutil
import urllib.error
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = PROJECT_ROOT / "veriloop" / "eval" / "dataset" / "corpus"

ARXIV_PAPERS: list[tuple[str, str, str]] = [
    ("1706.03762", "arxiv_attention_is_all_you_need.md", "Attention Is All You Need (arXiv:1706.03762)"),
    ("2205.14135", "arxiv_flashattention.md", "FlashAttention (arXiv:2205.14135)"),
    ("2307.08691", "arxiv_flashattention2.md", "FlashAttention-2 (arXiv:2307.08691)"),
    ("2309.06180", "arxiv_vllm_pagedattention.md", "vLLM PagedAttention (arXiv:2309.06180)"),
    ("2210.03629", "arxiv_react.md", "ReAct: Synergizing Reasoning and Acting (arXiv:2210.03629)"),
    ("2412.19437", "arxiv_deepseek_v3.md", "DeepSeek-V3 Technical Report (arXiv:2412.19437)"),
]

LOCAL_DOCS: list[tuple[Path, str]] = [
    (
        Path(r"D:\project_try\WeKnora-main\WeKnora-main\website-docs\03-features\07-agent.md"),
        "weknora_agent_engine.md",
    ),
    (
        Path(r"D:\project_try\WeKnora-main\WeKnora-main\website-docs\02-architecture\04-rag-pipeline.md"),
        "weknora_rag_pipeline.md",
    ),
]


class _ArxivHTMLToMarkdown(HTMLParser):
    """纯标准库 HTML -> Markdown 轻量清洗器，保留标题、段落、列表并剔除脚本/样式/导航。"""

    SKIP_TAGS = frozenset({"script", "style", "nav", "header", "footer", "svg", "noscript"})
    HEADING_TAGS = {"h1": "#", "h2": "##", "h3": "###", "h4": "####"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_article = False
        self._has_article = False
        self._buf: list[str] = []
        self._cur_heading: str | None = None
        self._heading_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if tag == "article":
            self._in_article = True
            self._has_article = True
            return
        if tag in self.HEADING_TAGS:
            self._cur_heading = self.HEADING_TAGS[tag]
            self._heading_buf = []
        elif tag in ("p", "div", "section", "br"):
            self._buf.append("\n\n")
        elif tag == "li":
            self._buf.append("\n- ")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in self.SKIP_TAGS:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if self._skip_depth > 0:
            return
        if tag == "article":
            self._in_article = False
            return
        if tag in self.HEADING_TAGS and self._cur_heading is not None:
            title = re.sub(r"\s+", " ", "".join(self._heading_buf)).strip()
            if title:
                self._buf.append(f"\n\n{self._cur_heading} {title}\n\n")
            self._cur_heading = None
            self._heading_buf = []
        elif tag in ("p", "section"):
            self._buf.append("\n\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._has_article and not self._in_article:
            return
        if self._cur_heading is not None:
            self._heading_buf.append(data)
        else:
            self._buf.append(data)

    def get_markdown(self, title: str, max_chars: int = 35_000) -> str:
        raw = html.unescape("".join(self._buf))
        # 剔除 References 之后的纯参考文献列表，提高检索信噪比
        ref_match = re.search(r"\n#{1,3}\s+References\b", raw, re.IGNORECASE)
        if ref_match:
            raw = raw[: ref_match.start()]
        lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in raw.splitlines()]
        text = "\n".join(lines)
        text = re.sub(r"\n{3,}", "\n\n", text).strip()
        if len(text) > max_chars:
            text = text[:max_chars].rsplit("\n", 1)[0] + "\n\n[Truncated for concise benchmark corpus]\n"
        return f"# {title}\n\n{text}\n"


def _fetch_url(url: str, timeout: float = 25.0) -> str | None:
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "VeriLoop-CorpusFetcher/0.1 (research benchmark)"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"  [warn] failed {url}: {exc}")
        return None


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. 复制本地真实工程 Markdown 文档
    for src, dst_name in LOCAL_DOCS:
        if src.exists():
            dst = CORPUS_DIR / dst_name
            shutil.copyfile(src, dst)
            print(f"[OK] copied local doc -> {dst.name} ({dst.stat().st_size} bytes)")
        else:
            print(f"[SKIP] local doc missing: {src}")

    # 2. 下载并清洗 arXiv 论文 HTML -> Markdown
    for arxiv_id, out_name, title in ARXIV_PAPERS:
        raw_html = _fetch_url(f"https://arxiv.org/html/{arxiv_id}")
        if raw_html is None:
            raw_html = _fetch_url(f"https://ar5iv.labs.arxiv.org/html/{arxiv_id}")
        if raw_html is None:
            print(f"[FAIL] could not download arXiv:{arxiv_id}")
            continue
        parser = _ArxivHTMLToMarkdown()
        parser.feed(raw_html)
        md = parser.get_markdown(title)
        out_path = CORPUS_DIR / out_name
        out_path.write_text(md, encoding="utf-8")
        print(f"[OK] fetched arXiv:{arxiv_id} -> {out_name} ({len(md)} chars)")


if __name__ == "__main__":
    main()
