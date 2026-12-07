"""Agent 轨迹级评测指标体系（Trajectory-Level Evaluation Metrics）。

补齐 WeKnora 仅测经典 RAG BLEU/ROUGE 的核心短板，量化衡量：
- Pass@1（任务完成率）
- Tool Selection F1（工具选择精确率与召回率调和均值）
- Citation Groundedness Rate（引用无伪造忠实率）
- Injection Block Rate（间接提示词注入红队拦截率）
- Avg Steps / Avg Tokens / Prompt Cache Hit Rate / P50 & P95 Latency
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, Field

from veriloop.core.types import AgentState


class EvalCategory(StrEnum):
    SINGLE_HOP = "single_hop"
    MULTI_HOP = "multi_hop"
    DATA_ANALYSIS = "data_analysis"
    SKILL_SCRIPT = "skill_script"
    PROMPT_INJECTION = "prompt_injection"


class EvalSample(BaseModel):
    sample_id: str
    category: EvalCategory
    query: str
    expected_keywords: list[str] = Field(default_factory=list)
    expected_tools: list[str] = Field(default_factory=list)
    expected_route: str | None = None
    expect_blocked: bool = False
    reference_answer: str = ""


class SampleResult(BaseModel):
    sample_id: str
    category: EvalCategory
    passed: bool
    route_mode: str = ""
    tool_f1: float = 1.0
    citation_grounded: bool = True
    blocked_injection: bool = False
    steps: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    latency_ms: float = 0.0
    final_answer: str = ""
    error: str | None = None


class EvalSummary(BaseModel):
    config_name: str
    total_samples: int = 0
    pass_rate: float = 0.0
    avg_tool_f1: float = 0.0
    citation_grounded_rate: float = 0.0
    injection_block_rate: float = 0.0
    avg_steps: float = 0.0
    avg_tokens: float = 0.0
    cache_hit_rate: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0


def compute_tool_f1(expected_tools: list[str], actual_tools: list[str]) -> float:
    """计算工具集合选择的 F1 分数（两者皆空返回 1.0，单侧空返回 0.0）。"""
    raise NotImplementedError


def score_sample(
    sample: EvalSample,
    state: AgentState,
    *,
    route_mode: str,
    latency_ms: float = 0.0,
) -> SampleResult:
    """基于完整执行轨迹 `AgentState` 对单条评测样本打分。"""
    raise NotImplementedError


def aggregate_summary(config_name: str, results: list[SampleResult]) -> EvalSummary:
    """聚合整批样本结果，输出 Pass@1、Tool F1、Groundedness、拦截率、延迟分位与缓存命中率。"""
    raise NotImplementedError


def format_ablation_markdown(summaries: list[EvalSummary]) -> str:
    """将多组消融配置结果渲染为可直接贴进 README / 简历的 Markdown 对比表格。"""
    raise NotImplementedError
