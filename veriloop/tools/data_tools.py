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

import asyncio
import re
import uuid
from pathlib import Path
from typing import Any

import duckdb
from pydantic import BaseModel, Field

from veriloop.tools.base import BaseTool, ToolExecutionContext, ToolRisk

# ---------------------------------------------------------------------------
# SQL 安全防护常量
# ---------------------------------------------------------------------------

_ALLOWED_SQL_PREFIXES = frozenset({"SELECT", "WITH", "DESCRIBE", "EXPLAIN", "SUMMARIZE"})

# 危险写操作 / 外部 IO 表函数：使用独立词边界匹配，避免误伤 created_at 等普通标识符。
_DANGEROUS_SQL_KEYWORDS: tuple[str, ...] = (
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "ALTER",
    "CREATE",
    "REPLACE",
    "TRUNCATE",
    "ATTACH",
    "DETACH",
    "COPY",
    "EXPORT",
    "IMPORT",
    "PRAGMA",
    "CALL",
    "LOAD",
    "INSTALL",
    "READ_CSV",
    "READ_CSV_AUTO",
    "READ_PARQUET",
    "READ_JSON",
    "READ_JSON_AUTO",
    "READ_TEXT",
    "GLOB",
)

_DANGEROUS_SQL_RE = re.compile(
    r"\b(" + "|".join(_DANGEROUS_SQL_KEYWORDS) + r")\b",
    re.IGNORECASE,
)
_FIRST_SQL_TOKEN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)")
_LINE_COMMENT_RE = re.compile(r"--[^\n]*")
_BLOCK_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)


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
        path = Path(file_path)
        if not path.exists():
            raise ValueError(f"Dataset file does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"Dataset path is not a regular file: {path}")

        file_type = path.suffix.lower().lstrip(".")
        if file_type not in {"csv", "tsv", "parquet", "json"}:
            suffix_desc = path.suffix or "(no extension)"
            raise ValueError(
                f"Unsupported dataset file type {suffix_desc!r} for {path}. "
                "Supported types: .csv, .tsv, .parquet, .json."
            )

        resolved_path = str(path.resolve())
        entry = DatasetEntry(
            dataset_id=dataset_id or uuid.uuid4().hex,
            title=title or path.stem,
            file_path=resolved_path,
            file_type=file_type,
        )
        self._entries[entry.dataset_id] = entry
        return entry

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
    if not isinstance(sql, str):
        raise ValueError("SQL must be a string.")

    # 1. 剥离注释（先块注释，再单行注释），避免注释中的关键字/分号干扰判断。
    cleaned = _BLOCK_COMMENT_RE.sub(" ", sql)
    cleaned = _LINE_COMMENT_RE.sub(" ", cleaned).strip()
    if not cleaned:
        raise ValueError("SQL is empty after removing comments.")

    # 2. 仅允许一个可选的末尾分号；去掉后主体中不得再出现分号。
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()
    if ";" in cleaned:
        raise ValueError("Multiple SQL statements are not allowed (found ';').")
    if not cleaned:
        raise ValueError("SQL is empty after removing the trailing semicolon.")

    # 3. 首词必须是只读查询关键字。
    first_match = _FIRST_SQL_TOKEN_RE.match(cleaned)
    first_word = first_match.group(1).upper() if first_match else ""
    if first_word not in _ALLOWED_SQL_PREFIXES:
        raise ValueError(
            "Only read-only SQL is allowed. The statement must start with one of: "
            "SELECT, WITH, DESCRIBE, EXPLAIN, SUMMARIZE."
        )

    # 4. 独立词边界拦截危险写操作与外部 IO 表函数。
    dangerous = _DANGEROUS_SQL_RE.search(cleaned)
    if dangerous is not None:
        raise ValueError(
            f"SQL contains a forbidden keyword or table function: '{dangerous.group(1)}'. "
            "Only read-only queries against the fixed view `dataset` are allowed."
        )

    return cleaned


def _create_dataset_view(conn: duckdb.DuckDBPyConnection, entry: DatasetEntry) -> None:
    """在给定 DuckDB 连接中把白名单文件安全绑定为固定视图 `dataset`。

    说明：DuckDB 的 `CREATE VIEW ... ?` 不支持参数占位符，因此这里把来自受信
    `DatasetCatalog`（而非模型输入）的路径做单引号转义后内联到 SQL。Windows 路径统一
    转换为 POSIX 分隔符，避免反斜杠在 SQL 字符串字面量中被当作转义序列。
    """
    file_type = entry.file_type.lower().lstrip(".")
    path_literal = Path(entry.file_path).as_posix().replace("'", "''")

    if file_type == "csv":
        statement = f"CREATE OR REPLACE VIEW dataset AS SELECT * FROM read_csv_auto('{path_literal}')"
    elif file_type == "tsv":
        statement = (
            "CREATE OR REPLACE VIEW dataset AS "
            f"SELECT * FROM read_csv_auto('{path_literal}', delim='\\t')"
        )
    elif file_type == "parquet":
        statement = f"CREATE OR REPLACE VIEW dataset AS SELECT * FROM read_parquet('{path_literal}')"
    elif file_type == "json":
        statement = f"CREATE OR REPLACE VIEW dataset AS SELECT * FROM read_json_auto('{path_literal}')"
    else:
        raise ValueError(f"Unsupported dataset file type: '{entry.file_type}'")

    conn.execute(statement)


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
        assert isinstance(args, DataSchemaArgs)
        entry = self._catalog.get(args.dataset_id)
        if entry is None:
            raise ValueError(
                f"Dataset '{args.dataset_id}' not found in the catalog. "
                "Register the file or use a valid dataset_id."
            )

        def _worker() -> tuple[list[dict[str, Any]], int, list[str], list[tuple[Any, ...]]]:
            conn = duckdb.connect(":memory:")
            try:
                _create_dataset_view(conn, entry)

                describe_cursor = conn.execute("DESCRIBE dataset")
                describe_columns = [d[0] for d in (describe_cursor.description or [])]
                describe_rows = describe_cursor.fetchall()
                column_details = [
                    dict(zip(describe_columns, row, strict=False)) for row in describe_rows
                ]

                row_count = int(conn.execute("SELECT COUNT(*) FROM dataset").fetchone()[0])

                sample_cursor = conn.execute(f"SELECT * FROM dataset LIMIT {int(args.sample_rows)}")
                sample_columns = [d[0] for d in (sample_cursor.description or [])]
                sample_rows = sample_cursor.fetchall()
                return column_details, row_count, sample_columns, sample_rows
            finally:
                conn.close()

        column_details, row_count, sample_columns, sample_rows = await asyncio.to_thread(_worker)

        columns = [str(col.get("column_name", "")) for col in column_details]
        schema_rows = [
            (
                col.get("column_name", ""),
                col.get("column_type", ""),
                col.get("null", ""),
                col.get("key", ""),
            )
            for col in column_details
        ]

        lines: list[str] = [
            f'Dataset: "{entry.title}" | dataset_id={entry.dataset_id} | '
            f"file_type={entry.file_type}",
            "",
            "Table binding for `data_analysis`:",
            "- Always reference this data as the fixed table name `dataset` "
            "(e.g. `SELECT ... FROM dataset`).",
            "- Never use the file path or dataset_id as a table name.",
            "",
            f"Columns ({len(columns)}):",
            _format_markdown_table(
                ["column_name", "column_type", "nullable", "key"],
                schema_rows,
            ),
            "",
            f"Total rows: {row_count}",
            "",
            f"Sample rows (first {len(sample_rows)}):",
            _format_markdown_table(sample_columns, sample_rows),
        ]

        metadata: dict[str, Any] = {
            "dataset_id": entry.dataset_id,
            "title": entry.title,
            "file_type": entry.file_type,
            "row_count": row_count,
            "columns": columns,
            "column_details": column_details,
            "sample_rows": len(sample_rows),
        }
        return "\n".join(lines), metadata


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
        assert isinstance(args, DataAnalysisArgs)
        entry = self._catalog.get(args.dataset_id)
        if entry is None:
            raise ValueError(
                f"Dataset '{args.dataset_id}' not found in the catalog. "
                "Register the file or use a valid dataset_id."
            )

        # 在创建连接之前完成只读校验，非法 SQL 直接抛 ValueError。
        safe_sql = validate_readonly_sql(args.sql)

        def _worker() -> tuple[list[str], list[tuple[Any, ...]], bool]:
            conn = duckdb.connect(":memory:")
            try:
                _create_dataset_view(conn, entry)
                cursor = conn.execute(safe_sql)
                headers = [d[0] for d in (cursor.description or [])]
                if not headers:
                    return [], [], False

                fetched = cursor.fetchmany(args.max_rows + 1)
                truncated = len(fetched) > args.max_rows
                rows = fetched[: args.max_rows]
                return headers, rows, truncated
            finally:
                conn.close()

        headers, rows, truncated = await asyncio.to_thread(_worker)

        if not headers:
            output = "Query executed successfully but returned no result columns."
        elif not rows:
            output = (
                "Query returned 0 rows.\n"
                f"Columns: {', '.join(str(h) for h in headers)}"
            )
        else:
            output = (
                f"DuckDB query result ({len(rows)} row(s) shown"
                f"{' before truncation' if truncated else ''}):\n"
                f"{_format_markdown_table(headers, rows)}"
            )

        if truncated:
            output += (
                f"\n\n[Truncated] Only the first {args.max_rows} rows are shown. "
                "Add aggregation/LIMIT or increase `max_rows` to inspect more rows."
            )

        metadata: dict[str, Any] = {
            "dataset_id": entry.dataset_id,
            "returned_rows": len(rows),
            "truncated": truncated,
            "columns": headers,
            "sql": safe_sql,
        }
        return output, metadata


# ---------------------------------------------------------------------------
# Markdown 渲染辅助
# ---------------------------------------------------------------------------


def _escape_markdown_cell(value: Any) -> str:
    """把任意 DuckDB 返回值安全渲染为单行 Markdown 表格单元格。"""
    text = "NULL" if value is None else str(value)
    text = text.replace("\\", "\\\\").replace("|", "\\|")
    return text.replace("\r\n", "<br>").replace("\r", "<br>").replace("\n", "<br>")


def _format_markdown_table(headers: list[str], rows: list[tuple[Any, ...]]) -> str:
    """将表头与行数据渲染为 GitHub 风格 Markdown 表格。"""
    if not headers:
        return "(no columns)"

    escaped_headers = [_escape_markdown_cell(header) for header in headers]
    lines = [
        "| " + " | ".join(escaped_headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        cells = [_escape_markdown_cell(value) for value in row]
        if len(cells) < len(headers):
            cells.extend([""] * (len(headers) - len(cells)))
        elif len(cells) > len(headers):
            cells = cells[: len(headers)]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
