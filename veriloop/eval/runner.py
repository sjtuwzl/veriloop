"""批量轨迹评测与消融实验对比运行器（EvalRunner）。"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from pathlib import Path

from veriloop.config.settings import Settings
from veriloop.core.router import RouteDecision
from veriloop.core.types import AgentState
from veriloop.eval.metrics import EvalSample, EvalSummary, SampleResult

# 单样本执行回调：(sample, settings) -> (AgentState, RouteDecision)
SampleExecutor = Callable[[EvalSample, Settings], Awaitable[tuple[AgentState, RouteDecision]]]


def load_benchmark_jsonl(path: str | Path) -> list[EvalSample]:
    """从 JSONL 文件加载评测样本集（跳过空行和 `#` 注释行）。"""
    raise NotImplementedError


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
    ) -> tuple[EvalSummary, list[SampleResult]]:
        """在指定配置下逐条执行评测集，捕获异常不中断整批任务，返回汇总指标与逐题明细。"""
        raise NotImplementedError

    async def run_ablation_suite(
        self,
        samples: list[EvalSample],
        variants: dict[str, Settings],
    ) -> tuple[dict[str, EvalSummary], str]:
        """依次运行多组消融配置并生成 Markdown 对比报告。"""
        raise NotImplementedError
