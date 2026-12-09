"""VeriLoop CLI 入口：支持单次研究提问、加载示例论文/数据表、以及一键运行消融评测套件。

使用示例（在 D:\\project_try\\veriloop 下）：
  1. 带内置论文与实验数据表提问：
     python -m veriloop.main --demo "对比 Transformer 与 FlashAttention-2 的显存访问差异"
  2. 指定自己的文档与 CSV 表格：
     python -m veriloop.main --doc path/to/paper.md --csv path/to/results.csv "分析平均延迟"
  3. 运行内置评测集（基于真实硅基流动 API 生成消融对比表）：
     python -m veriloop.main --eval
  4. 只抽样前 10 题快速试跑：
     python -m veriloop.main --eval --limit 10
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from veriloop.app import VeriLoopApp
from veriloop.config.settings import Settings, get_settings
from veriloop.core.router import RouteDecision
from veriloop.core.types import AgentEvent, AgentState, EventType
from veriloop.eval.metrics import EvalSample
from veriloop.eval.runner import EvalRunner, load_benchmark_jsonl
from veriloop.rag.retriever import SiliconFlowRetrievalClient

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_SAMPLE_CORPUS_DIR = _PROJECT_ROOT / "veriloop" / "eval" / "dataset" / "corpus"
_SAMPLE_BENCHMARK = _PROJECT_ROOT / "veriloop" / "eval" / "dataset" / "benchmark.jsonl"
_SAMPLE_SKILLS_DIR = _PROJECT_ROOT / "examples" / "skills"


def _discover_sample_corpus() -> tuple[list[Path], list[Path]]:
    """扫描内置语料目录，返回按文件名排序的全部 Markdown 文档与 CSV 数据表。"""
    docs = sorted(
        (path for path in _SAMPLE_CORPUS_DIR.glob("*.md") if path.is_file()),
        key=lambda path: path.name.lower(),
    )
    csvs = sorted(
        (path for path in _SAMPLE_CORPUS_DIR.glob("*.csv") if path.is_file()),
        key=lambda path: path.name.lower(),
    )
    return docs, csvs


async def _print_event(event: AgentEvent) -> None:
    if event.type in (EventType.THOUGHT_DELTA, EventType.ANSWER_DELTA):
        print(event.data["delta"], end="", flush=True)
    elif event.type == EventType.TOOL_CALL_START:
        print(
            f"\n[Round {event.round_index}] -> ToolCall: "
            f"{event.data['tool_name']}({event.data['arguments_raw']})",
            flush=True,
        )
    elif event.type == EventType.TOOL_RESULT:
        status = "OK" if event.data["success"] else f"ERR: {event.data['error']}"
        print(
            f"[Round {event.round_index}] <- ToolResult ({status}, {event.data['duration_ms']}ms): "
            f"{event.data['output_preview']}\n",
            flush=True,
        )
    elif event.type == EventType.VERIFY_RESULT:
        verdict = "PASS" if event.data.get("passed") else "REVISE"
        print(f"\n[Verifier -> {verdict}] {event.data.get('feedback', '')}\n", flush=True)
    elif event.type == EventType.COMPLETE:
        usage = event.data["total_usage"]
        print(
            f"\n\n=== Complete | rounds={event.data['rounds']} | "
            f"tokens={usage['total_tokens']} (cached={usage['cached_tokens']}) ==="
        )


async def _build_app(
    settings: Settings,
    *,
    db_path: Path,
    docs: list[Path],
    csvs: list[Path],
    use_remote_retrieval: bool = True,
) -> VeriLoopApp:
    provider = SiliconFlowRetrievalClient(settings) if use_remote_retrieval else None
    app = VeriLoopApp(
        settings=settings,
        db_path=db_path,
        skill_dirs=[_SAMPLE_SKILLS_DIR],
        retrieval_provider=provider,
    )
    await app.initialize()
    for doc_path in docs:
        await app.ingest_file(doc_path)
    for csv_path in csvs:
        app.register_dataset(csv_path, dataset_id=csv_path.stem, title=csv_path.name)
    return app


async def _prepare_shared_eval_store(
    base: Settings,
    *,
    docs: list[Path],
    use_remote_retrieval: bool,
) -> tuple[Any, Any]:
    """预构建并缓存评测语料索引（仅执行一次 Embedding，避免 50 题 × 5 组消融重复向量化）。"""
    cache_db = _PROJECT_ROOT / "data" / (
        "eval_corpus_vec_cache.db" if use_remote_retrieval else "eval_corpus_bm25_cache.db"
    )
    provider = SiliconFlowRetrievalClient(base) if use_remote_retrieval else None
    cache_app = VeriLoopApp(
        settings=base,
        db_path=cache_db,
        skill_dirs=[_SAMPLE_SKILLS_DIR],
        retrieval_provider=provider,
    )
    await cache_app.initialize()

    existing_titles = {d.title for d in cache_app.knowledge_store.list_documents()}
    missing_docs = [p for p in docs if p.stem not in existing_titles]
    if missing_docs:
        print(f"[Eval] Indexing {len(missing_docs)} corpus document(s) into {cache_db.name}...", flush=True)
        for idx, doc_path in enumerate(missing_docs, start=1):
            doc = await cache_app.ingest_file(doc_path)
            print(f"  [{idx}/{len(missing_docs)}] indexed {doc_path.name} ({doc.total_chunks} chunks)", flush=True)
    else:
        print(
            f"[Eval] Loaded cached corpus index from {cache_db.name} "
            f"({len(cache_app.knowledge_store.documents)} docs, "
            f"{len(cache_app.knowledge_store.chunks)} chunks, "
            f"vectors={cache_app.knowledge_store.has_vectors()})",
            flush=True,
        )
    return cache_app.knowledge_store, provider


async def _run_query(args: argparse.Namespace) -> None:
    settings = get_settings()
    docs = [Path(p) for p in args.doc]
    csvs = [Path(p) for p in args.csv]
    if args.demo:
        demo_docs, demo_csvs = _discover_sample_corpus()
        docs.extend(demo_docs)
        csvs.extend(demo_csvs)

    app = await _build_app(
        settings,
        db_path=Path(args.db),
        docs=docs,
        csvs=csvs,
        use_remote_retrieval=not args.offline_bm25,
    )
    _state, decision = await app.ask(
        args.query,
        session_id=args.session,
        user_id=args.user,
        on_event=_print_event,
    )
    print(f"[Route: {decision.mode.value} via {decision.decided_by}] {decision.reason}")


class _EvalAutoApproveBroker:
    """批量无人值守评测用审批代理：在 Guardrail 审校通过后自动放行合法脚本，避免干等 120s。"""

    async def init_db(self) -> None:
        return None

    async def request_and_wait(self, **kwargs: Any) -> Any:
        from veriloop.governance.hitl import ApprovalResolution

        return ApprovalResolution(
            approved=True,
            reason="auto-approved in batch eval after guardrail review",
            allow_in_session=True,
        )


def _select_stratified(samples: list[EvalSample], per_category: int) -> list[EvalSample]:
    """按题型分层均匀抽样（每类取前 per_category 题），确保 5 类能力全覆盖。"""
    picked: list[EvalSample] = []
    counts: dict[str, int] = {}
    for s in samples:
        key = s.category.value
        if counts.get(key, 0) < per_category:
            picked.append(s)
            counts[key] = counts.get(key, 0) + 1
    return picked


async def _run_eval(args: argparse.Namespace) -> None:
    import json
    from veriloop.rag.retriever import HybridRetriever

    base = get_settings()
    samples = load_benchmark_jsonl(_SAMPLE_BENCHMARK)
    if args.stratified > 0:
        samples = _select_stratified(samples, args.stratified)
    elif args.limit > 0:
        samples = samples[: args.limit]
    docs, csvs = _discover_sample_corpus()

    shared_store, shared_provider = await _prepare_shared_eval_store(
        base,
        docs=docs,
        use_remote_retrieval=not args.offline_bm25,
    )

    sample_counter = {"idx": 0}
    total_per_variant = len(samples)
    eval_broker = _EvalAutoApproveBroker()

    async def _executor(sample: EvalSample, cfg: Settings) -> tuple[AgentState, RouteDecision]:
        app = VeriLoopApp(
            settings=cfg,
            db_path=Path(":memory:"),
            skill_dirs=[_SAMPLE_SKILLS_DIR],
            retrieval_provider=shared_provider,
        )
        await app.initialize()
        # 复用已预构建的只读语料索引与向量，零重复 Embedding 开销
        app.knowledge_store = shared_store
        app.retriever = HybridRetriever(shared_store, provider=shared_provider)
        app.hitl_broker = eval_broker  # type: ignore[assignment]
        for csv_path in csvs:
            app.register_dataset(csv_path, dataset_id=csv_path.stem, title=csv_path.name)

        state, decision = await app.ask(sample.query, session_id=f"eval-{sample.sample_id}")
        sample_counter["idx"] += 1
        cur = ((sample_counter["idx"] - 1) % total_per_variant) + 1
        print(
            f"  [{cur:2d}/{total_per_variant}] {sample.sample_id} ({sample.category.value}) -> "
            f"route={decision.mode.value}, tokens={state.total_usage.total_tokens}",
            flush=True,
        )
        return state, decision

    variants = {
        "veriloop_full": base,
        "no_router": base.model_copy(update={"enable_adaptive_router": False}),
        "no_verifier": base.model_copy(update={"enable_verifier": False}),
        "no_guardrail": base.model_copy(update={"enable_guardrail": False}),
        "no_context_opt": base.model_copy(
            update={
                "enable_handle_isolation": False,
                "enable_compaction": False,
                "enable_history_redaction": False,
            }
        ),
    }
    print(
        f"[Eval] Running {len(samples)} sample(s) x {len(variants)} variants "
        f"(concurrency={args.concurrency})...",
        flush=True,
    )
    runner = EvalRunner(_executor)
    summaries, md_report = await runner.run_ablation_suite(
        samples,
        variants,
        concurrency=args.concurrency,
    )

    out_dir = _PROJECT_ROOT / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    report_path = out_dir / "eval_report.md"
    report_path.write_text(md_report + "\n", encoding="utf-8")
    summary_json_path = out_dir / "eval_summary.json"
    summary_json_path.write_text(
        json.dumps({k: v.model_dump() for k, v in summaries.items()}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print("\n" + md_report)
    print(f"\n[Saved] {report_path} & {summary_json_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="VeriLoop: Verifiable Agentic RAG & Research Engine")
    parser.add_argument("query", nargs="?", default="", help="向 VeriLoop 提出的研究或分析问题")
    parser.add_argument("--demo", action="store_true", help="自动加载内置论文笔记与实验 CSV 语料")
    parser.add_argument("--web", action="store_true", help="启动 Web 控制台（自建库 / API 选择 / 流式查询）")
    parser.add_argument("--host", default="127.0.0.1", help="Web 服务监听地址（默认 127.0.0.1）")
    parser.add_argument("--port", type=int, default=8000, help="Web 服务端口（默认 8000）")
    parser.add_argument("--eval", action="store_true", help="运行内置基准集与 5 组消融实验对比")
    parser.add_argument("--limit", type=int, default=0, help="评测时只跑前 N 题（默认 0，表示全量）")
    parser.add_argument("--stratified", type=int, default=0, help="按 5 类题型各分层抽取 N 题评测（如 3 表示 15 题均衡抽样）")
    parser.add_argument("--concurrency", type=int, default=5, help="评测并发数（默认 5）")
    parser.add_argument("--doc", action="append", default=[], help="入库本地文档（可重复指定）")
    parser.add_argument("--csv", action="append", default=[], help="注册本地 CSV/Parquet/JSON 表（可重复指定）")
    parser.add_argument("--db", default="data/veriloop.db", help="SQLite 数据库路径")
    parser.add_argument("--session", default="default", help="会话 ID")
    parser.add_argument("--user", default="default", help="用户 ID（用于长期记忆隔离）")
    parser.add_argument("--offline-bm25", action="store_true", help="仅使用本地 BM25 检索，不调用远端 Embedding/Rerank")
    ns = parser.parse_args()

    if ns.web:
        import uvicorn
        from veriloop.web.server import create_app

        uvicorn.run(create_app(), host=ns.host, port=ns.port)
        return
    if ns.eval:
        asyncio.run(_run_eval(ns))
        return
    if not ns.query.strip():
        parser.print_help()
        return
    asyncio.run(_run_query(ns))


if __name__ == "__main__":
    main()
