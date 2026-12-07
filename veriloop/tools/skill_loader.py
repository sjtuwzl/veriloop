"""Agent Skills 三级渐进式披露（Progressive Disclosure）与受限脚本执行。

核心工程设计（借鉴 WeKnora `internal/agent/skills/`）：
1. Level 1（极简目录注入）：System Prompt 只放入技能名与一句话简介，极大节约基础 Prompt Token；
2. Level 2（按需读取说明）：模型确认某技能相关时，调用 `read_skill_file(uri="skill://<name>/SKILL.md")`
   拉取完整操作手册，并自动附上该技能目录下的可用 Level 3 资源清单；
3. Level 3（按需读/跑脚本）：读取或通过 `run_skill_script` 在子进程中执行 `<skill>/scripts/` 下的
   Python 脚本（严格校验路径防穿越、禁止 shell=True 防命令注入、标记为 DESTRUCTIVE 写屏障）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from veriloop.tools.base import BaseTool, ToolExecutionContext, ToolRisk


class SkillMetadata(BaseModel):
    """从 `SKILL.md` YAML frontmatter 解析出的技能元数据。"""

    name: str
    description: str
    root_dir: str
    skill_md_path: str
    resources: list[str] = Field(default_factory=list)


def parse_skill_frontmatter(markdown_text: str) -> tuple[dict[str, str], str]:
    """轻量纯 Python 解析 `--- ... ---` YAML frontmatter，返回 `(meta_dict, body)`。

    不依赖第三方 PyYAML：支持 `key: value` 与引号包裹值；若无 frontmatter 返回 `({}, markdown_text)`。
    """
    raise NotImplementedError


class SkillManager:
    """技能发现、Level 1 目录生成与安全资源读取管理器。"""

    def __init__(self, skill_dirs: list[str | Path]) -> None:
        self._skill_dirs = [Path(d) for d in skill_dirs]
        self._skills: dict[str, SkillMetadata] = {}

    def discover(self) -> list[SkillMetadata]:
        """扫描配置目录中所有含 `SKILL.md` 的子目录，解析 frontmatter 并缓存技能清单。"""
        raise NotImplementedError

    def get(self, name: str) -> SkillMetadata | None:
        return self._skills.get(name)

    def list_skills(self) -> list[SkillMetadata]:
        return [self._skills[k] for k in sorted(self._skills.keys())]

    def render_level1_prompt(self) -> str:
        """生成 Level 1 紧凑技能目录段落（仅名称 + 简介 + read_skill_file 使用提示）。"""
        raise NotImplementedError

    def resolve_skill_uri(self, uri: str) -> tuple[SkillMetadata, Path, str]:
        """解析 `skill://<name>/<rel_path>` URI 并做严格防路径穿越校验。

        - 若省略 `<rel_path>`（如 `skill://foo` 或 `skill://foo/`），默认指向 `SKILL.md`；
        - 必须校验解析后的真实路径 `resolved.is_relative_to(skill_root)`，拦截 `..` 越界访问；
        - 返回 `(skill_meta, resolved_file_path, normalized_rel_path)`。
        """
        raise NotImplementedError

    def read_resource(
        self,
        uri: str,
        *,
        offset: int = 1,
        limit: int = 200,
    ) -> tuple[str, dict[str, Any]]:
        """按行分页读取技能资源（Level 2 SKILL.md 或 Level 3 脚本/模板）。

        当读取的是 `SKILL.md` 且该技能包含其他资源文件时，自动在尾部附上可用资源列表。
        """
        raise NotImplementedError


class ReadSkillFileArgs(BaseModel):
    uri: str = Field(
        ...,
        description="技能资源 URI，例如 `skill://paper-benchmark/SKILL.md` 或 `skill://paper-benchmark/scripts/compare.py`。",
    )
    offset: int = Field(default=1, ge=1, description="起始行号（从 1 开始）。")
    limit: int = Field(default=200, ge=1, le=500, description="最多读取的行数（默认 200，上限 500）。")


class ReadSkillFileTool(BaseTool):
    """按需读取技能的 SKILL.md（Level 2）或附带脚本/模板（Level 3）。"""

    name = "read_skill_file"
    description = (
        "通过 `skill://<name>/<path>` 读取技能说明文档（SKILL.md）或附带资源文件，"
        "实现按需渐进式加载，避免一次性塞满上下文。"
    )
    args_schema = ReadSkillFileArgs
    can_run_concurrently = True
    risk = ToolRisk.READ

    def __init__(self, manager: SkillManager) -> None:
        self._manager = manager

    async def execute(
        self,
        args: BaseModel,
        ctx: ToolExecutionContext,
    ) -> tuple[str, dict[str, Any]]:
        raise NotImplementedError


class RunSkillScriptArgs(BaseModel):
    skill_name: str = Field(..., description="技能名称。")
    script_path: str = Field(
        ...,
        description="技能目录内 `scripts/` 下的相对 Python 脚本路径，例如 `scripts/compare_metrics.py`。",
    )
    args: list[str] = Field(default_factory=list, description="传给脚本的命令行参数列表。")
    timeout_sec: float = Field(default=30.0, ge=1.0, le=120.0, description="单次脚本执行超时秒数。")


class RunSkillScriptTool(BaseTool):
    """在受限子进程中执行技能自带的 Python 脚本（禁用 shell=True，强制路径隔离）。"""

    name = "run_skill_script"
    description = (
        "执行指定技能 `scripts/` 目录下的 Python 脚本并返回标准输出与退出码。"
        "属于副作用屏障工具，禁止跨目录路径穿越。"
    )
    args_schema = RunSkillScriptArgs
    can_run_concurrently = False
    risk = ToolRisk.DESTRUCTIVE
    timeout_sec = 125.0

    def __init__(self, manager: SkillManager) -> None:
        self._manager = manager

    async def execute(
        self,
        args: BaseModel,
        ctx: ToolExecutionContext,
    ) -> tuple[str, dict[str, Any]]:
        """校验脚本位于 `<skill_root>/scripts/` 且后缀为 `.py`，使用 `asyncio.create_subprocess_exec` 安全执行。"""
        raise NotImplementedError
