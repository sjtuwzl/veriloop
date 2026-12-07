"""DuckDB 结构化实验数据分析工具（data_schema + data_analysis）。

核心工程设计（借鉴 WeKnora `data_schema` / `data_analysis` 并强化安全边界）：
1. 固定视图名 `dataset`：将指定 CSV / TSV / Parquet / JSON 文件在独立内存 DuckDB 连接中映射为
   固定表名 `dataset`，模型在 SQL 中永远无需拼接真实文件路径或长 UUID。
2. 纵深只读 SQL 防护（validate_readonly_sql）：
   - 拒绝多语句注入（`;`）；
   - 仅放行只读查询（SELECT / WITH / DESCRIBE / EXPLAIN / SUMMARIZE）；
   - 显式拦截写操作与 DuckDB 内置文件/网络表函数（如 `read_csv`/`read_parquet`/`COPY`/`ATTACH`），
     防止模型借 SQL 越权读取宿主机任意文件。
3. 线程隔离与资源清理：DuckDB 同步执行通过 `asyncio.to_thread` 移出事件循环，并在 finally 与
   `cleanup()` 中确保连接彻底释放。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from veriloop.tools.base import BaseTool, ToolExecutionContext, ToolRisk


class DatasetEntry(BaseModel):
    """已注册的可分析表格数据集元信息。"""

    dataset_id: str
    title: str
    file_path: str
    file_type: str = "csv"


class DatasetCatalog:
    """管理当前会话/知识库中允许被 DuckDB 分析的数据集白名单。"""

    def __init__(self) -> None:
        self._entries: dict[str, DatasetEntry] = {}

    def register_file(
        self,
        file_path: str | Path,
        *,
        dataset_id: str | None = None,
        title: str | None = None,
    ) -> DatasetEntry:
        """注册本地表格文件（支持 .csv / .tsv / .parquet / .json），返回 DatasetEntry。"""
        raise NotImplementedError

    def get(self, dataset_id: str) -> DatasetEntry | None:
        return self._entries.get(dataset_id)

    def list_entries(self) -> list[DatasetEntry]:
        return sorted(self._entries.values(), key=lambda e: e.title.lower())


def validate_readonly_sql(sql: str) -> str:
    """校验 SQL 是否为安全的单条只读查询，返回清洗后的 SQL；不合法则抛出 ValueError。

    安全规则：
    1. 剥离单行 `--` 注释与块注释 `/* ... */` 后检查非空；
    2. 去掉末尾单个可选分号后，主体中不得再包含分号 `;`（防多语句注入）；
    3. 首词必须属于 `SELECT` / `WITH` / `DESCRIBE` / `EXPLAIN` / `SUMMARIZE`（忽略大小写）；
    4. 禁止包含危险关键字或外部 IO 表函数（独立词边界匹配，忽略大小写）：
       `INSERT`, `UPDATE`, `DELETE`, `DROP`, `ALTER`, `CREATE`, `REPLACE`, `TRUNCATE`,
       `ATTACH`, `DETACH`, `COPY`, `EXPORT`, `IMPORT`, `PRAGMA`, `CALL`, `LOAD`, `INSTALL`,
       `READ_CSV`, `READ_CSV_AUTO`, `READ_PARQUET`, `READ_JSON`, `READ_JSON_AUTO`, `READ_TEXT`, `GLOB`。
    """
    raise NotImplementedError


class DataSchemaArgs(BaseModel):
    dataset_id: str = Field(..., description="要查看结构的数据集 ID。")
    sample_rows: int = Field(default=3, ge=1, le=10, description="返回的样例行数（默认 3，上限 10）。")


class DataSchemaTool(BaseTool):
    """查看 CSV/Parquet/JSON 表格的列名、数据类型、总行数与样例数据。"""

    name = "data_schema"
    description = (
        "查看指定实验数据表的字段名、数据类型、总行数和前几行样例。"
        "随后可在 data_analysis 中固定使用表名 `dataset` 编写 SQL 查询。"
    )
    args_schema = DataSchemaArgs
    can_run_concurrently = True
    risk = ToolRisk.READ

    def __init__(self, catalog: DatasetCatalog) -> None:
        self._catalog = catalog

    async def execute(
        self,
        args: BaseModel,
        ctx: ToolExecutionContext,
    ) -> tuple[str, dict[str, Any]]:
        """加载数据集到独立内存 DuckDB，返回 Schema 摘要与样例行。"""
        raise NotImplementedError


class DataAnalysisArgs(BaseModel):
    dataset_id: str = Field(..., description="目标数据集 ID。")
    sql: str = Field(..., description="只读 SQL 查询语句，必须固定以表名 `dataset` 引用目标表。")
    max_rows: int = Field(default=50, ge=1, le=200, description="最多返回的结果行数（默认 50，上限 200）。")


class DataAnalysisTool(BaseTool):
    """在独立内存 DuckDB 中对目标数据集执行只读 SQL 分析并输出 Markdown 表格。"""

    name = "data_analysis"
    description = (
        "对指定实验数据表执行只读 DuckDB SQL 分析（聚合、过滤、分组对比等）。"
        "SQL 中固定使用表名 `dataset`；禁止写操作与外部文件读取函数。"
    )
    args_schema = DataAnalysisArgs
    can_run_concurrently = True
    risk = ToolRisk.READ

    def __init__(self, catalog: DatasetCatalog) -> None:
        self._catalog = catalog

    async def execute(
        self,
        args: BaseModel,
        ctx: ToolExecutionContext,
    ) -> tuple[str, dict[str, Any]]:
        """校验只读 SQL、在内存 DuckDB 中建 `dataset` 视图并执行查询，格式化为 Markdown 表格返回。"""
        raise NotImplementedError
