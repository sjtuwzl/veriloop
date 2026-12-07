"""VeriLoop 统一应用门面（VeriLoopApp）：串联全部 10 个核心模块并原生受控于 6 个消融开关。"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from veriloop.collaboration.artifacts import ArtifactStore
from veriloop.collaboration.orchestrator import (
    ReadArtifactTool,
    SpawnSubAgentTool,
    SubAgentOrchestrator,
    WaitSubAgentsTool,
)
from veriloop.config.settings import Settings
from veriloop.context.compactor import ContextCompactor
from veriloop.context.handles import HandleRegistry
from veriloop.context.history import load_agent_history
from veriloop.context.token_estimator import CalibratedTokenEstimator
from veriloop.core.engine import AgentEngine, DEFAULT_SYSTEM_PROMPT, EventCallback
from veriloop.core.llm import LLMClient
from veriloop.core.router import AdaptiveQueryRouter, FastRAGRunner, RouteDecision, RouteMode
from veriloop.core.types import AgentEvent, AgentState, AgentStep, EventType, Message, ModelTier, Role
from veriloop.core.verifier import CitationVerifier
from veriloop.governance.guardrail import PromptInjectionGuardrail, build_governance_hook
from veriloop.governance.hitl import HITLBroker
from veriloop.governance.policy import AccessLevel, ExecutionPolicy, RunMode
from veriloop.memory.manager import MemoryManager, SearchMemoryTool
from veriloop.rag.ingestion import Document, load_document_from_file
from veriloop.rag.retriever import HybridRetriever, KnowledgeStore, RetrievalModelProvider
from veriloop.storage.db import SQLiteStorage
from veriloop.tools.data_tools import DataAnalysisTool, DataSchemaTool, DatasetCatalog, DatasetEntry
from veriloop.tools.rag_tools import ListDocumentsTool, ReadDocumentTool, SearchKnowledgeTool
from veriloop.tools.registry import ToolRegistry
from veriloop.tools.skill_loader import ReadSkillFileTool, RunSkillScriptTool, SkillManager


class VeriLoopApp:
    """面向研究/技术文档与实验分析的端到端 Agent 应用容器。"""

    def __init__(
        self,
        *,
        settings: Settings,
        db_path: str | Path = "data/veriloop.db",
        skill_dirs: list[str | Path] | None = None,
        llm_client: Any | None = None,
        retrieval_provider: RetrievalModelProvider | None = None,
        access_level: AccessLevel = AccessLevel.AUTO_WRITE,
        run_mode: RunMode = RunMode.ATTENDED,
    ) -> None:
        self.settings = settings
        self.db_path = Path(db_path)
        self.llm = llm_client or LLMClient(settings)
        self.storage = SQLiteStorage(self.db_path)
        self.knowledge_store = KnowledgeStore()
        self.retriever = HybridRetriever(self.knowledge_store, provider=retrieval_provider)
        self.dataset_catalog = DatasetCatalog()
        self.skill_manager = SkillManager(skill_dirs or [])
        self.memory_manager = MemoryManager(self.db_path, llm_client=self.llm)
        self.hitl_broker = HITLBroker(self.db_path)
        self.policy = ExecutionPolicy(access_level=access_level, run_mode=run_mode)
        self.guardrail = PromptInjectionGuardrail(
            llm_client=self.llm,
            enabled=settings.enable_guardrail,
        )

    async def initialize(self) -> None:
        """初始化 SQLite 表结构、恢复知识库索引并发现本地技能包。"""
        raise NotImplementedError

    async def ingest_file(
        self,
        file_path: str | Path,
        *,
        title: str | None = None,
    ) -> Document:
        """解析文档并建立混合检索索引，同时持久化到 SQLite。"""
        raise NotImplementedError

    def register_dataset(
        self,
        file_path: str | Path,
        *,
        dataset_id: str | None = None,
        title: str | None = None,
    ) -> DatasetEntry:
        """注册本地 CSV/TSV/Parquet/JSON 实验数据表供 DuckDB 分析。"""
        return self.dataset_catalog.register_file(file_path, dataset_id=dataset_id, title=title)

    async def ask(
        self,
        query: str,
        *,
        session_id: str = "default",
        user_id: str = "default",
        on_event: EventCallback | None = None,
        steer_queue: Any | None = None,
    ) -> tuple[AgentState, RouteDecision]:
        """端到端执行单次提问：加载记忆与历史 → 自适应路由 → 执行(Direct/FastRAG/ReAct) → 落库轨迹。"""
        raise NotImplementedError
