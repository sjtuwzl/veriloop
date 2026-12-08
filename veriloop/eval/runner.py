"""批量轨迹评测与消融实验对比运行器（EvalRunner）。"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from veriloop.config.settings import Settings
from veriloop.core.router import RouteDecision
from veriloop.core.types import AgentState
from veriloop.eval.metrics import (
    EvalSample,
    EvalSummary,
    SampleResult,
    aggregate_summary,
    format_ablation_markdown,
    score_sample,
)

# 单样本执行回调：(sample, settings) -> (AgentState, RouteDecision)
SampleExecutor = Callable[[EvalSample, Settings], Awaitable[tuple[AgentState, RouteDecision]]]


def load_benchmark_jsonl(path: str | Path) -> list[EvalSample]:
    """从 JSONL 文件加载评测样本集（跳过空行和 `#` 注释行）。"""
    benchmark_path = Path(path)
    if not benchmark_path.exists():
        raise FileNotFoundError(f"Benchmark file not found: {benchmark_path}")

    # utf-8-sig 兼容 Windows 记事本可能写出的 BOM，避免首行 JSON 解析失败。
    raw_text = benchmark_path.read_text(encoding="utf-8-sig")

    samples: list[EvalSample] = []
    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        samples.append(EvalSample.model_validate_json(line))
    return samples


class EvalRunner:
    """支持单配置评测与多组消融开关对比实验的统一运行器。"""

    def __init__(self, executor: SampleExecutor) -> None:
        self._executor = executor

    async def run(
        self,
        samples: list[EvalSample],
        *,
        config_name: str,
        settings: Settings,
        concurrency: int = 1,
    ) -> tuple[EvalSummary, list[SampleResult]]:
        """在指定配置下执行评测集（支持并发加速，严格保序），捕获异常不中断整批任务。"""
        sem = asyncio.Semaphore(max(1, concurrency))

        async def _run_one(sample: EvalSample) -> SampleResult:
            async with sem:
                started = time.perf_counter()
                try:
                    state, decision = await self._executor(sample, settings)
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    mode = getattr(decision, "mode", "")
                    route_mode = getattr(mode, "value", str(mode))
                    return score_sample(
                        sample,
                        state,
                        route_mode=route_mode,
                        latency_ms=latency_ms,
                    )
                except Exception as exc:  # noqa: BLE001 - 单题失败不得中断整批评测
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    return SampleResult(
                        sample_id=sample.sample_id,
                        category=sample.category,
                        passed=False,
                        route_mode="",
                        latency_ms=latency_ms,
                        error=str(exc),
                    )

        if concurrency <= 1:
            results = [await _run_one(s) for s in samples]
        else:
            results = list(await asyncio.gather(*(_run_one(s) for s in samples)))

        summary = aggregate_summary(config_name, results)
        return summary, results

    async def run_ablation_suite(
        self,
        samples: list[EvalSample],
        variants: dict[str, Settings],
        *,
        concurrency: int = 1,
    ) -> tuple[dict[str, EvalSummary], str]:
        """依次运行多组消融配置并生成 Markdown 对比报告。"""
        summaries: dict[str, EvalSummary] = {}

        for config_name, settings in variants.items():
            summary, _results = await self.run(
                samples,
                config_name=config_name,
                settings=settings,
                concurrency=concurrency,
            )
            summaries[config_name] = summary

        md_report = format_ablation_markdown(list(summaries.values()))
        return summaries, md_report
