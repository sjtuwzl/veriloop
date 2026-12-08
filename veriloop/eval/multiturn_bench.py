"""多轮连续研究会话上下文工程消融基准（Context Engineering Multi-Turn Benchmark）。

设计动机：
  在单轮独立评测中，每个问题使用全新 session_id，历史为空且单轮上下文很少触达压缩阈值，
  因此很难体现三层上下文工程（句柄隔离 + 历史检索载荷脱敏 + 滑动窗口压缩）的累计收益。
  本脚本在同一个 `session_id` 上连续执行 8 轮研究追问（跨论文检索、原文精读、DuckDB 数据分析、
  多轮综合对比），直接对比 `context_opt_on` 与 `context_opt_off` 的累计 Token 消耗、
  逐轮 Prompt Token 增长曲线与 Prefix Cache 命中率。

运行方式：
  python -m veriloop.eval.multiturn_bench
  python -m veriloop.eval.multiturn_bench --turns 6 --max-context-tokens 10000
  python -m veriloop.eval.multiturn_bench --offline-bm25
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from veriloop.app import VeriLoopApp
from veriloop.config.settings import Settings, get_settings
from veriloop.main import (
    _PROJECT_ROOT,
    _SAMPLE_SKILLS_DIR,
    _EvalAutoApproveBroker,
    _discover_sample_corpus,
    _prepare_shared_eval_store,
)
from veriloop.rag.retriever import HybridRetriever

# 8 轮递进式研究对话：覆盖混合检索、跨论文对比、原文细节追问、DuckDB 表格统计与最终综合总结
DEFAULT_MULTITURN_SCRIPT: list[str] = [
    "先检索一下 FlashAttention-1 是如何通过 tiling 和重计算减少 HBM 访问的？请带引用给出核心机制。",
    "接着上面的机制，FlashAttention-2 在非矩阵乘法 FLOPs、并行维度以及 warp 划分上做了哪些具体改进？",
    "再帮我查一下 vLLM 的 PagedAttention 是怎么解决 KV Cache 显存碎片的，它和传统连续分配相比有什么优势？",
    "把刚才聊到的 FlashAttention-2 和 vLLM PagedAttention 放到一起对比：它们各自优化的是推理/训练链路中的哪一段瓶颈？",
    "现在切到实验数据表 `llm_leaderboard`，先查看 schema，再用 SQL 统计不同架构或推理引擎下的平均吞吐与显存占用。",
    "结合 `ablation_metrics` 数据表，查询各消融配置在准确率、延迟和 Token 消耗上的表现差异。",
    "再检索一下 DeepSeek-V3 中的 MLA（Multi-head Latent Attention）和负载均衡策略，说明它如何降低推理时的 KV 缓存开销。",
    "综合我们前面 7 轮讨论的全部论文机制与表格数据，给我一份 5 条以内的工程优化建议清单，每条注明对应来源。",
]


@dataclass(slots=True)
class TurnMetric:
    turn: int
    query: str
    route: str
    rounds: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cached_tokens: int
    latency_ms: float
    answer_chars: int


@dataclass(slots=True)
class MultiTurnVariantResult:
    variant: str
    turns: list[TurnMetric]

    @property
    def total_prompt_tokens(self) -> int:
        return sum(t.prompt_tokens for t in self.turns)

    @property
    def total_completion_tokens(self) -> int:
        return sum(t.completion_tokens for t in self.turns)

    @property
    def total_tokens(self) -> int:
        return sum(t.total_tokens for t in self.turns)

    @property
    def total_cached_tokens(self) -> int:
        return sum(t.cached_tokens for t in self.turns)

    @property
    def cache_hit_rate(self) -> float:
        return (
            self.total_cached_tokens / self.total_prompt_tokens
            if self.total_prompt_tokens > 0
            else 0.0
        )

    @property
    def total_latency_ms(self) -> float:
        return sum(t.latency_ms for t in self.turns)


async def _run_session(
    variant_name: str,
    cfg: Settings,
    queries: list[str],
    *,
    shared_store: Any,
    shared_provider: Any,
    csvs: list[Path],
) -> MultiTurnVariantResult:
    """在同一个 session_id 上依次跑完全部对话轮次，记录每轮真实 Token 与延迟。"""
    app = VeriLoopApp(
        settings=cfg,
        db_path=Path(":memory:"),
        skill_dirs=[_SAMPLE_SKILLS_DIR],
        retrieval_provider=shared_provider,
    )
    await app.initialize()
    app.knowledge_store = shared_store
    app.retriever = HybridRetriever(shared_store, provider=shared_provider)
    app.hitl_broker = _EvalAutoApproveBroker()  # type: ignore[assignment]
    for csv_path in csvs:
        app.register_dataset(csv_path, dataset_id=csv_path.stem, title=csv_path.name)

    session_id = f"mt-{variant_name}"
    metrics: list[TurnMetric] = []
    print(f"\n[MultiTurn] === Variant: {variant_name} ({len(queries)} turns) ===", flush=True)

    for idx, query in enumerate(queries, start=1):
        t0 = time.perf_counter()
        state, decision = await app.ask(query, session_id=session_id)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        m = TurnMetric(
            turn=idx,
            query=query,
            route=decision.mode.value,
            rounds=len(state.steps),
            prompt_tokens=state.total_usage.prompt_tokens,
            completion_tokens=state.total_usage.completion_tokens,
            total_tokens=state.total_usage.total_tokens,
            cached_tokens=state.total_usage.cached_tokens,
            latency_ms=round(elapsed_ms, 1),
            answer_chars=len(state.final_answer),
        )
        metrics.append(m)
        print(
            f"  [Turn {idx:2d}/{len(queries)}] route={m.route} | rounds={m.rounds} | "
            f"prompt={m.prompt_tokens} (cached={m.cached_tokens}) | "
            f"total={m.total_tokens} | {m.latency_ms:.0f}ms",
            flush=True,
        )

    return MultiTurnVariantResult(variant=variant_name, turns=metrics)


def render_multiturn_markdown(
    on_res: MultiTurnVariantResult,
    off_res: MultiTurnVariantResult,
    *,
    max_context_tokens: int,
) -> str:
    """生成可直接贴入 README / 实验报告的多轮上下文工程消融对比表。"""
    prompt_saved = off_res.total_prompt_tokens - on_res.total_prompt_tokens
    prompt_saved_pct = (
        (prompt_saved / off_res.total_prompt_tokens * 100.0)
        if off_res.total_prompt_tokens > 0
        else 0.0
    )
    total_saved = off_res.total_tokens - on_res.total_tokens
    total_saved_pct = (
        (total_saved / off_res.total_tokens * 100.0)
        if off_res.total_tokens > 0
        else 0.0
    )

    lines = [
        f"# VeriLoop Multi-Turn Context Engineering Benchmark ({len(on_res.turns)} Turns)",
        "",
        f"- `max_context_tokens`: `{max_context_tokens}`",
        "- Enabled in `context_opt_on`: `enable_handle_isolation`, `enable_compaction`, `enable_history_redaction`",
        "",
        "## Cumulative Summary",
        "",
        "| Variant | Prompt Tokens | Completion Tokens | Total Tokens | Cache Hit | Total Latency (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        (
            f"| `context_opt_on` | {on_res.total_prompt_tokens:,} | {on_res.total_completion_tokens:,} | "
            f"{on_res.total_tokens:,} | {on_res.cache_hit_rate * 100:.1f}% | {on_res.total_latency_ms / 1000:.1f}s |"
        ),
        (
            f"| `context_opt_off` | {off_res.total_prompt_tokens:,} | {off_res.total_completion_tokens:,} | "
            f"{off_res.total_tokens:,} | {off_res.cache_hit_rate * 100:.1f}% | {off_res.total_latency_ms / 1000:.1f}s |"
        ),
        (
            f"| **Delta (ON vs OFF)** | **{prompt_saved:+,} ({prompt_saved_pct:+.1f}%)** | — | "
            f"**{total_saved:+,} ({total_saved_pct:+.1f}%)** | — | — |"
        ),
        "",
        "## Turn-by-Turn Prompt Token Growth",
        "",
        "| Turn | ON Prompt Tokens | OFF Prompt Tokens | Delta | ON Rounds | OFF Rounds |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for t_on, t_off in zip(on_res.turns, off_res.turns, strict=False):
        delta = t_off.prompt_tokens - t_on.prompt_tokens
        lines.append(
            f"| T{t_on.turn} | {t_on.prompt_tokens:,} | {t_off.prompt_tokens:,} | "
            f"{delta:+,} | {t_on.rounds} | {t_off.rounds} |"
        )
    return "\n".join(lines) + "\n"


async def _run_benchmark(args: argparse.Namespace) -> None:
    base = get_settings()
    docs, csvs = _discover_sample_corpus()
    shared_store, shared_provider = await _prepare_shared_eval_store(
        base,
        docs=docs,
        use_remote_retrieval=not args.offline_bm25,
    )

    queries = DEFAULT_MULTITURN_SCRIPT[: max(1, min(args.turns, len(DEFAULT_MULTITURN_SCRIPT)))]
    common_updates: dict[str, Any] = {
        "max_context_tokens": args.max_context_tokens,
        # 默认固定走 ReAct 路径，确保每轮都产生真实的检索与工具历史载荷
        "enable_adaptive_router": args.use_router,
    }
    cfg_on = base.model_copy(
        update={
            **common_updates,
            "enable_handle_isolation": True,
            "enable_compaction": True,
            "enable_history_redaction": True,
        }
    )
    cfg_off = base.model_copy(
        update={
            **common_updates,
            "enable_handle_isolation": False,
            "enable_compaction": False,
            "enable_history_redaction": False,
        }
    )

    on_res = await _run_session(
        "context_opt_on",
        cfg_on,
        queries,
        shared_store=shared_store,
        shared_provider=shared_provider,
        csvs=csvs,
    )
    off_res = await _run_session(
        "context_opt_off",
        cfg_off,
        queries,
        shared_store=shared_store,
        shared_provider=shared_provider,
        csvs=csvs,
    )

    md = render_multiturn_markdown(
        on_res,
        off_res,
        max_context_tokens=args.max_context_tokens,
    )
    print("\n" + md)

    out_dir = _PROJECT_ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "multiturn_report.md").write_text(md, encoding="utf-8")
    (out_dir / "multiturn_report.json").write_text(
        json.dumps(
            {
                "max_context_tokens": args.max_context_tokens,
                "context_opt_on": [asdict(t) for t in on_res.turns],
                "context_opt_off": [asdict(t) for t in off_res.turns],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[MultiTurn] Saved report to {out_dir / 'multiturn_report.md'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="VeriLoop Multi-Turn Context Engineering Benchmark"
    )
    parser.add_argument(
        "--turns",
        type=int,
        default=len(DEFAULT_MULTITURN_SCRIPT),
        help="连续对话轮数（1-8，默认 8）",
    )
    parser.add_argument(
        "--max-context-tokens",
        type=int,
        default=12000,
        help="上下文窗口 Token 预算（默认 12000，便于在 8 轮内触发滑动压缩）",
    )
    parser.add_argument(
        "--use-router",
        action="store_true",
        help="开启自适应路由（默认关闭以保证每轮产生完整工具轨迹）",
    )
    parser.add_argument(
        "--offline-bm25",
        action="store_true",
        help="仅使用本地 BM25 检索，不请求远程 Embedding/Rerank",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    asyncio.run(_run_benchmark(args))


if __name__ == "__main__":
    main()
