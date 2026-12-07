"""Agent Skills 三级渐进式披露（Progressive Disclosure）与受限脚本执行。

核心工程设计（借鉴 WeKnora `internal/agent/skills/`）：
1. Level 1（极简目录注入）：System Prompt 只放入技能名与一句话简介，极大节约基础 Prompt Token；
2. Level 2（按需读取说明）：模型确认某技能相关时，调用 `read_skill_file(uri="skill://<name>/SKILL.md")`
   拉取完整操作手册，并自动附上该技能目录下的可用 Level 3 资源清单；
3. Level 3（按需读/跑脚本）：读取或通过 `run_skill_script` 在子进程中执行 `<skill>/scripts/` 下的
   Python 脚本（严格校验路径防穿越、禁止 shell=True 防命令注入、标记为 DESTRUCTIVE 写屏障）。
"""

from __future__ import annotations

import asyncio
import os
import sys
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
    if not isinstance(markdown_text, str):
        raise ValueError("markdown_text must be a string.")

    # 兼容 Windows 记事本常见的 UTF-8 BOM 与 CRLF 换行。
    text = markdown_text[1:] if markdown_text.startswith("\ufeff") else markdown_text
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.split("\n")

    if not lines or lines[0].strip() != "---":
        return {}, markdown_text

    closing_index: int | None = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            closing_index = idx
            break
    if closing_index is None:
        return {}, markdown_text

    meta: dict[str, str] = {}
    for raw_line in lines[1:closing_index]:
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        meta[key] = value

    body = "\n".join(lines[closing_index + 1 :])
    return meta, body


class SkillManager:
    """技能发现、Level 1 目录生成与安全资源读取管理器。"""

    def __init__(self, skill_dirs: list[str | Path]) -> None:
        self._skill_dirs = [Path(d) for d in skill_dirs]
        self._skills: dict[str, SkillMetadata] = {}

    def discover(self) -> list[SkillMetadata]:
        """扫描配置目录中所有含 `SKILL.md` 的子目录，解析 frontmatter 并缓存技能清单。"""
        self._skills = {}

        for configured_dir in self._skill_dirs:
            base = Path(configured_dir)
            if not base.is_dir():
                continue
            base_resolved = base.resolve()

            # 兼容两种布局：目录本身就是一个技能，或目录的直接子目录是技能。
            if (base_resolved / "SKILL.md").is_file():
                candidates = [(base_resolved, base_resolved / "SKILL.md")]
            else:
                candidates = []
                try:
                    children = sorted(base_resolved.iterdir(), key=lambda p: p.name.lower())
                except OSError:
                    continue
                for child in children:
                    skill_md = child / "SKILL.md"
                    if child.is_dir() and skill_md.is_file():
                        candidates.append((child, skill_md))

            for skill_root, skill_md_path in candidates:
                try:
                    markdown_text = skill_md_path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue

                meta, _body = parse_skill_frontmatter(markdown_text)
                name = str(meta.get("name", "")).strip() or skill_root.name
                description = str(meta.get("description", "")).strip()

                # First-wins：同名技能只保留首个发现的定义，行为稳定可预测。
                if name in self._skills:
                    continue

                self._skills[name] = SkillMetadata(
                    name=name,
                    description=description,
                    root_dir=str(skill_root.resolve()),
                    skill_md_path=str(skill_md_path.resolve()),
                    resources=self._collect_resources(skill_root),
                )

        return self.list_skills()

    @staticmethod
    def _collect_resources(skill_root: Path) -> list[str]:
        """递归收集技能目录下的资源文件（排除 SKILL.md、__pycache__ 与隐藏文件）。"""
        resources: list[str] = []
        try:
            candidates = list(skill_root.rglob("*"))
        except OSError:
            return resources

        for candidate in candidates:
            if not candidate.is_file():
                continue
            try:
                rel = candidate.relative_to(skill_root)
            except ValueError:
                continue
            if any(part == "__pycache__" or part.startswith(".") for part in rel.parts):
                continue
            rel_posix = rel.as_posix()
            if rel_posix == "SKILL.md":
                continue
            resources.append(rel_posix)

        return sorted(resources)

    def get(self, name: str) -> SkillMetadata | None:
        return self._skills.get(name)

    def list_skills(self) -> list[SkillMetadata]:
        return [self._skills[k] for k in sorted(self._skills.keys())]

    def render_level1_prompt(self) -> str:
        """生成 Level 1 紧凑技能目录段落（仅名称 + 简介 + read_skill_file 使用提示）。"""
        if not self._skills:
            return ""

        lines: list[str] = [
            "## Available Skills",
            "",
            "The following skills are available. Their full instructions are NOT loaded yet; "
            "only the name and a one-line summary are shown here to save context.",
        ]
        for skill in self.list_skills():
            description = skill.description or "(no description)"
            lines.append(f"- `{skill.name}`: {description}")

        lines.extend(
            [
                "",
                "When a skill looks relevant, call "
                '`read_skill_file(uri="skill://<name>/SKILL.md")` to load its complete '
                "instructions on demand, then read any listed resources or run scripts with "
                "`run_skill_script` as instructed.",
            ]
        )
        return "\n".join(lines)

    def resolve_skill_uri(self, uri: str) -> tuple[SkillMetadata, Path, str]:
        """解析 `skill://<name>/<rel_path>` URI 并做严格防路径穿越校验。

        - 若省略 `<rel_path>`（如 `skill://foo` 或 `skill://foo/`），默认指向 `SKILL.md`；
        - 必须校验解析后的真实路径 `resolved.is_relative_to(skill_root)`，拦截 `..` 越界访问；
        - 返回 `(skill_meta, resolved_file_path, normalized_rel_path)`。
        """
        if not isinstance(uri, str) or not uri.strip().startswith("skill://"):
            raise ValueError("Skill URI must start with 'skill://'.")

        remainder = uri.strip()[len("skill://") :]
        name, _separator, rel_path = remainder.partition("/")
        name = name.strip()
        if not name:
            raise ValueError("Skill URI must include a skill name, e.g. 'skill://<name>/SKILL.md'.")

        rel_path = rel_path.strip()
        if not rel_path:
            rel_path = "SKILL.md"
        # 统一 Windows 反斜杠，确保 `..\..\x` 在任意平台都被视为路径分隔符并接受越界校验。
        rel_path = rel_path.replace("\\", "/")

        skill = self.get(name)
        if skill is None:
            available = ", ".join(sorted(self._skills.keys())) or "(none)"
            raise ValueError(f"Skill '{name}' not found. Available skills: {available}.")

        root_resolved = Path(skill.root_dir).resolve()
        resolved = (root_resolved / rel_path).resolve()
        if not resolved.is_relative_to(root_resolved):
            raise ValueError("path traversal denied")

        if not resolved.is_file():
            raise FileNotFoundError(f"Skill resource not found: skill://{name}/{rel_path}")

        rel_posix = resolved.relative_to(root_resolved).as_posix()
        return skill, resolved, rel_posix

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
        skill, resolved, rel_posix = self.resolve_skill_uri(uri)

        safe_offset = max(1, int(offset))
        safe_limit = max(1, int(limit))

        text = resolved.read_text(encoding="utf-8")
        all_lines = text.splitlines()
        total_lines = len(all_lines)
        start_index = safe_offset - 1
        selected = all_lines[start_index : start_index + safe_limit]

        end_line = safe_offset + len(selected) - 1 if selected else safe_offset - 1
        lines: list[str] = [
            f"skill://{skill.name}/{rel_posix} "
            f"(lines {safe_offset}-{end_line} of {total_lines})",
            "",
        ]
        if selected:
            for line_number, line in enumerate(selected, start=safe_offset):
                lines.append(f"{line_number}: {line}")
        else:
            lines.append(
                f"(no lines in the requested range; total_lines={total_lines})"
            )

        if rel_posix == "SKILL.md" and skill.resources:
            lines.extend(["", "[Available Resources]"])
            for resource in skill.resources:
                lines.append(f"- skill://{skill.name}/{resource} ({resource})")

        metadata: dict[str, Any] = {
            "skill_name": skill.name,
            "rel_path": rel_posix,
            "offset": safe_offset,
            "limit": safe_limit,
            "returned_lines": len(selected),
            "total_lines": total_lines,
            "resources": list(skill.resources),
        }
        return "\n".join(lines), metadata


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
        assert isinstance(args, ReadSkillFileArgs)
        return self._manager.read_resource(args.uri, offset=args.offset, limit=args.limit)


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
        assert isinstance(args, RunSkillScriptArgs)

        skill = self._manager.get(args.skill_name)
        if skill is None:
            available = ", ".join(s.name for s in self._manager.list_skills()) or "(none)"
            raise ValueError(
                f"Skill '{args.skill_name}' not found. Available skills: {available}."
            )

        skill_root = Path(skill.root_dir).resolve()
        scripts_dir = (skill_root / "scripts").resolve()
        script_resolved = (skill_root / args.script_path).resolve()

        # 1. 强制脚本必须位于本技能的 scripts/ 目录内部（拦截 ../SKILL.md 等任何越界）。
        if not script_resolved.is_relative_to(scripts_dir):
            raise ValueError(
                "path traversal denied: script must be inside the skill's 'scripts/' directory."
            )
        # 2. 仅允许 Python 脚本且必须真实存在。
        if script_resolved.suffix.lower() != ".py":
            raise ValueError(f"Only .py scripts can be executed, got: '{args.script_path}'.")
        if not script_resolved.is_file():
            raise FileNotFoundError(f"Skill script not found: {args.script_path}")

        env = os.environ.copy()
        env["VERILOOP_SKILL_DIR"] = str(skill_root)
        if ctx.workspace_dir and ctx.workspace_dir.strip():
            env["VERILOOP_WORKSPACE_DIR"] = str(Path(ctx.workspace_dir).resolve())
        # 保证子进程以 UTF-8 输出，父进程可稳定解码（Windows 默认可能是 cp936）。
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONUTF8", "1")

        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            str(script_resolved),
            *args.args,
            cwd=str(skill_root),
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                proc.communicate(),
                timeout=args.timeout_sec,
            )
        except TimeoutError:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
            raise TimeoutError(
                f"Skill script '{args.script_path}' timed out after {args.timeout_sec}s."
            ) from None

        stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
        stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
        exit_code = proc.returncode if proc.returncode is not None else -1

        sections: list[str] = []
        if stdout_text:
            sections.append(stdout_text)
        if stderr_text:
            sections.append(f"[stderr]\n{stderr_text}")
        output_text = "\n\n".join(sections) if sections else "(script produced no output)"

        if exit_code != 0:
            raise RuntimeError(
                f"Skill script '{args.script_path}' exited with code {exit_code}.\n"
                f"{output_text}"
            )

        metadata: dict[str, Any] = {
            "skill_name": skill.name,
            "script_path": str(script_resolved),
            "exit_code": exit_code,
        }
        return output_text, metadata
