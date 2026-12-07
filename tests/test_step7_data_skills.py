"""Step 7 验收测试（由主 Agent 编写）：验证 DuckDB 只读分析工具与 Skills 三级渐进式披露。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from veriloop.core.types import ToolCall
from veriloop.tools.base import ToolExecutionContext
from veriloop.tools.data_tools import (
    DataAnalysisTool,
    DataSchemaTool,
    DatasetCatalog,
    validate_readonly_sql,
)
from veriloop.tools.registry import ToolRegistry
from veriloop.tools.skill_loader import (
    ReadSkillFileTool,
    RunSkillScriptTool,
    SkillManager,
    parse_skill_frontmatter,
)


# ---------------------------------------------------------------------------
# 1. DuckDB 数据分析与只读 SQL 安全防护测试
# ---------------------------------------------------------------------------


def test_validate_readonly_sql_allows_safe_and_blocks_dangerous() -> None:
    # 合法只读查询（含 CTE 与末尾单个分号、注释）
    ok_sql = "-- 计算平均延迟\nWITH t AS (SELECT model, latency_ms FROM dataset) SELECT model, AVG(latency_ms) FROM t GROUP BY model;"
    cleaned = validate_readonly_sql(ok_sql)
    assert cleaned.upper().startswith("WITH")

    # 拦截图谋多语句注入
    with pytest.raises(ValueError):
        validate_readonly_sql("SELECT 1; DROP TABLE dataset;")

    # 拦截写操作
    for bad in [
        "DELETE FROM dataset",
        "UPDATE dataset SET latency_ms = 0",
        "COPY dataset TO '/tmp/leak.csv'",
        "ATTACH '/tmp/other.db' AS x",
        # 拦截 DuckDB 表函数越权读宿主机文件
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM read_parquet('secret.parquet')",
    ]:
        with pytest.raises(ValueError, match="."):
            validate_readonly_sql(bad)


@pytest.mark.asyncio
async def test_duckdb_data_schema_and_analysis_end_to_end(tmp_path: Path) -> None:
    csv_path = tmp_path / "bench.csv"
    csv_path.write_text(
        "model,pass_rate,latency_ms,tokens\n"
        "baseline,0.72,1850,4200\n"
        "veriloop_v1,0.86,1120,2400\n"
        "veriloop_v2,0.91,980,2100\n",
        encoding="utf-8",
    )

    catalog = DatasetCatalog()
    entry = catalog.register_file(csv_path, title="Ablation Bench")

    reg = ToolRegistry()
    reg.register(DataSchemaTool(catalog))
    reg.register(DataAnalysisTool(catalog))
    ctx = ToolExecutionContext()

    # 1. data_schema 查看列信息与总行数
    r_schema = await reg.execute_batch(
        [ToolCall(id="1", name="data_schema", arguments_raw=json.dumps({"dataset_id": entry.dataset_id}))],
        ctx,
    )
    assert r_schema[0].success is True
    assert "dataset" in r_schema[0].output
    assert "pass_rate" in r_schema[0].output
    assert r_schema[0].metadata["row_count"] == 3

    # 2. data_analysis 使用固定表名 dataset 执行聚合分析
    sql = "SELECT model, pass_rate, latency_ms FROM dataset WHERE pass_rate >= 0.85 ORDER BY pass_rate DESC"
    r_query = await reg.execute_batch(
        [
            ToolCall(
                id="2",
                name="data_analysis",
                arguments_raw=json.dumps({"dataset_id": entry.dataset_id, "sql": sql}),
            )
        ],
        ctx,
    )
    assert r_query[0].success is True
    assert "veriloop_v2" in r_query[0].output
    assert "veriloop_v1" in r_query[0].output
    assert "baseline" not in r_query[0].output
    assert r_query[0].metadata["returned_rows"] == 2

    # 3. 尝试危险 SQL 应被安全拦截并返回可自愈失败 ToolResult
    r_bad = await reg.execute_batch(
        [
            ToolCall(
                id="3",
                name="data_analysis",
                arguments_raw=json.dumps(
                    {"dataset_id": entry.dataset_id, "sql": "SELECT * FROM read_csv('bench.csv')"}
                ),
            )
        ],
        ctx,
    )
    assert r_bad[0].success is False


# ---------------------------------------------------------------------------
# 2. Skills 三级渐进式披露与受限脚本执行测试
# ---------------------------------------------------------------------------


def test_parse_skill_frontmatter() -> None:
    meta, body = parse_skill_frontmatter("---\nname: demo\ndescription: \"测试技能\"\n---\n\n# Body\nHello")
    assert meta["name"] == "demo"
    assert meta["description"] == "测试技能"
    assert body.strip().startswith("# Body")


@pytest.mark.asyncio
async def test_skills_progressive_disclosure_and_script_execution() -> None:
    skills_root = Path(__file__).resolve().parents[1] / "examples" / "skills"
    mgr = SkillManager([skills_root])
    discovered = mgr.discover()

    assert any(s.name == "paper-benchmark" for s in discovered)

    # Level 1：仅暴露名称和简介，不泄漏完整说明正文
    l1 = mgr.render_level1_prompt()
    assert "paper-benchmark" in l1
    assert "read_skill_file" in l1
    assert "--baseline" not in l1

    reg = ToolRegistry()
    reg.register(ReadSkillFileTool(mgr))
    reg.register(RunSkillScriptTool(mgr))
    ctx = ToolExecutionContext()

    # Level 2：按需读取 SKILL.md，返回说明并附带可用 Level 3 脚本清单
    r_l2 = await reg.execute_batch(
        [ToolCall(id="s1", name="read_skill_file", arguments_raw='{"uri": "skill://paper-benchmark/SKILL.md"}')],
        ctx,
    )
    assert r_l2[0].success is True
    assert "--baseline" in r_l2[0].output
    assert "scripts/compare_metrics.py" in r_l2[0].output

    # 路径穿越防护：尝试 `..` 越界必须失败
    r_escape = await reg.execute_batch(
        [ToolCall(id="s2", name="read_skill_file", arguments_raw='{"uri": "skill://paper-benchmark/../../pyproject.toml"}')],
        ctx,
    )
    assert r_escape[0].success is False

    # Level 3：受限子进程执行技能脚本
    r_run = await reg.execute_batch(
        [
            ToolCall(
                id="s3",
                name="run_skill_script",
                arguments_raw=json.dumps(
                    {
                        "skill_name": "paper-benchmark",
                        "script_path": "scripts/compare_metrics.py",
                        "args": ["--baseline", "0.72", "--improved", "0.91", "--metric", "pass@1"],
                    }
                ),
            )
        ],
        ctx,
    )
    assert r_run[0].success is True
    assert r_run[0].metadata["exit_code"] == 0
    assert '"rel_change_pct": 26.39' in r_run[0].output

    # 禁止执行 scripts/ 目录外脚本
    r_bad_script = await reg.execute_batch(
        [
            ToolCall(
                id="s4",
                name="run_skill_script",
                arguments_raw=json.dumps(
                    {"skill_name": "paper-benchmark", "script_path": "../SKILL.md"}
                ),
            )
        ],
        ctx,
    )
    assert r_bad_script[0].success is False
