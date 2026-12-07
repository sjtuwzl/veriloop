---
name: paper-benchmark
description: 对比论文消融实验指标（准确率、延迟、成本）并计算相对提升幅度。
---

# Paper Benchmark Comparison Skill

当用户需要定量对比两个模型或两组消融实验的指标差异时，按以下流程执行：

1. 使用 `run_skill_script` 调用 `scripts/compare_metrics.py`；
2. 传入 `--baseline <数值> --improved <数值> --metric <指标名>`；
3. 将精确计算的绝对差值与相对变化百分比写入最终结论。
