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


_SUBAGENT_SYSTEM_PROMPT = (
    DEFAULT_SYSTEM_PROMPT
    + "\n\n你现在作为独立的子 Agent 执行父 Agent 分配的单一子任务。"
    "只输出该子任务的结论摘要，不要寒暄，也不要复述任务本身。"
)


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
        # 1) 三套持久化表结构（文档/轮次/Trace、长期记忆、HITL 审批）均为幂等建表。
        await self.storage.init_db()
        await self.memory_manager.init_db()
        await self.hitl_broker.init_db()

        # 2) 从 SQLite 恢复文档、分块与向量，重建 BM25 索引后重新绑定检索器，
        #    并沿用构造时注入的向量/Rerank Provider（不丢失真实模型能力）。
        self.knowledge_store = await self.storage.load_knowledge_store()
        self.retriever = HybridRetriever(
            self.knowledge_store,
            provider=self.retriever._provider,
        )

        # 3) 发现本地 Agent Skills（Level 1 目录随后注入 System Prompt）。
        self.skill_manager.discover()

    async def ingest_file(
        self,
        file_path: str | Path,
        *,
        title: str | None = None,
    ) -> Document:
        """解析文档并建立混合检索索引，同时持久化到 SQLite。"""
        doc, chunks = load_document_from_file(file_path, title=title)

        # 先建索引（向量检索依赖 provider；无 provider 时退化为纯 BM25）。
        await self.retriever.index_document(doc, chunks)

        # 索引后向量已按 chunk_id 归一化写入 KnowledgeStore，直接取出同一份向量落库，
        # 保证内存索引与 SQLite 中的向量完全一致。
        embeddings = {
            chunk.chunk_id: self.knowledge_store.embeddings[chunk.chunk_id]
            for chunk in chunks
            if chunk.chunk_id in self.knowledge_store.embeddings
        }
        await self.storage.save_document(doc, chunks, embeddings=embeddings or None)
        return doc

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
        request_id = uuid.uuid4().hex[:12]
        # 请求级标尺与句柄注册表：句柄映射绝不跨请求泄漏，避免别名指向其他请求的真实 ID。
        estimator = CalibratedTokenEstimator()
        handles = HandleRegistry(enabled=self.settings.enable_handle_isolation)

        # 1) 从 SQLite 重建多轮历史（预算裁剪 + 检索载荷脱敏），并复用会话已校准的 Token 标尺。
        history, _loaded_scale = await load_agent_history(
            self.storage,
            session_id,
            estimator=estimator,
            token_budget=self.settings.max_context_tokens,
            redact_retrieval=self.settings.enable_history_redaction,
        )

        # 2) 召回当前用户已确认的长期记忆（profile/preference/interest 常驻 + 与 query 相关的 fact/task）。
        memory_block = await self.memory_manager.format_memory_prompt(user_id, query)

        # 3) 固定基座 System Prompt + 可选 Level 1 技能目录 + 可选长期记忆，
        #    基座永远位于首位，保证 Prompt Cache 前缀稳定。
        system_parts: list[str] = [DEFAULT_SYSTEM_PROMPT]
        datasets = self.dataset_catalog.list_entries()
        if datasets:
            ds_lines = [
                "## Available Datasets (DuckDB)",
                "以下表格数据集已注册，可通过 `data_schema(dataset_id=...)` 与 `data_analysis(dataset_id=..., sql=...)`（表名固定为 `dataset`）分析：",
            ]
            for ds in datasets:
                ds_lines.append(f"- dataset_id=`{ds.dataset_id}` | title=\"{ds.title}\" | type={ds.file_type}")
            system_parts.append("\n".join(ds_lines))
        skill_catalog = self.skill_manager.render_level1_prompt()
        if skill_catalog:
            system_parts.append(skill_catalog)
        if memory_block:
            system_parts.append(memory_block)
        system_prompt = "\n\n".join(system_parts)

        # 4) 统一事件出口：先落盘 Trace（为 Step 11 轨迹评测提供事实来源），再转发给外部订阅者。
        async def _wrapped_on_event(event: AgentEvent) -> None:
            await self.storage.save_trace_event(session_id, request_id, event)
            if on_event is not None:
                await on_event(event)

        # 5) 自适应复杂度路由（消融关闭时全部强制进 ReAct Agent）。
        router = AdaptiveQueryRouter(
            llm_client=self.llm,
            enabled=self.settings.enable_adaptive_router,
            has_knowledge_base=bool(self.knowledge_store.documents),
        )
        decision = await router.route(query, history=history)

        # 6) 按路由结果执行三种差异化路径。
        if decision.mode == RouteMode.DIRECT_CHAT:
            state = await self._run_direct_chat(
                query=query,
                history=history,
                system_prompt=system_prompt,
                session_id=session_id,
                request_id=request_id,
                on_event=_wrapped_on_event,
            )
        elif decision.mode == RouteMode.FAST_RAG:
            fast_rag = FastRAGRunner(
                llm_client=self.llm,
                retriever=self.retriever,
                handle_registry=handles,
            )
            state = await fast_rag.execute(
                query,
                rewritten_query=decision.rewritten_query,
                history=history,
                session_id=session_id,
                request_id=request_id,
                on_event=_wrapped_on_event,
            )
        else:
            state = await self._run_react_agent(
                query=query,
                history=history,
                system_prompt=system_prompt,
                session_id=session_id,
                request_id=request_id,
                user_id=user_id,
                estimator=estimator,
                handles=handles,
                on_event=_wrapped_on_event,
                steer_queue=steer_queue,
            )

        # 7) 保存本轮完整轨迹与自动校准系数，供后续历史恢复与压缩标尺复用。
        await self.storage.save_turn(state, context_token_scale=estimator.scale)
        return state, decision

    # ------------------------------------------------------------------
    # 执行路径实现
    # ------------------------------------------------------------------

    async def _run_direct_chat(
        self,
        *,
        query: str,
        history: list[Message],
        system_prompt: str,
        session_id: str,
        request_id: str,
        on_event: EventCallback,
    ) -> AgentState:
        """低延迟直出路径：不检索、不调工具，单次 STRONG 模型生成并补齐标准 Complete 事件。"""

        async def _on_answer(delta: str) -> None:
            await on_event(
                AgentEvent(
                    type=EventType.ANSWER_DELTA,
                    round_index=0,
                    data={"delta": delta},
                )
            )

        response = await self.llm.stream_chat(
            [
                Message(role=Role.SYSTEM, content=system_prompt),
                *history,
                Message(role=Role.USER, content=query),
            ],
            tier=ModelTier.STRONG,
            tools=None,
            on_answer=_on_answer,
        )

        state = AgentState(
            session_id=session_id,
            request_id=request_id,
            query=query,
        )
        state.final_answer = (response.content or "").strip()
        state.is_complete = True
        state.total_usage = response.usage
        state.steps.append(
            AgentStep(
                round_index=0,
                thought=response.reasoning_content,
                usage=response.usage,
                ttft_ms=response.ttft_ms,
                latency_ms=response.latency_ms,
                finish_reason=response.finish_reason,
            )
        )

        await on_event(
            AgentEvent(
                type=EventType.COMPLETE,
                round_index=0,
                data={
                    "is_complete": state.is_complete,
                    "truncated": state.truncated,
                    "rounds": len(state.steps),
                    "total_usage": state.total_usage.model_dump(),
                },
            )
        )
        return state

    async def _run_react_agent(
        self,
        *,
        query: str,
        history: list[Message],
        system_prompt: str,
        session_id: str,
        request_id: str,
        user_id: str,
        estimator: CalibratedTokenEstimator,
        handles: HandleRegistry,
        on_event: EventCallback,
        steer_queue: Any | None,
    ) -> AgentState:
        """完整 ReAct 路径：挂载全部工具、统一安全治理、上下文工程与引用忠实度校验。"""
        tool_registry = ToolRegistry()

        # RAG 黄金三工具（全部只读，可并发）
        tool_registry.register(SearchKnowledgeTool(self.retriever))
        tool_registry.register(ReadDocumentTool(self.knowledge_store))
        tool_registry.register(ListDocumentsTool(self.knowledge_store))

        # DuckDB 结构化数据分析两工具
        tool_registry.register(DataSchemaTool(self.dataset_catalog))
        tool_registry.register(DataAnalysisTool(self.dataset_catalog))

        # Agent Skills 渐进式披露两工具（读说明 / 跑到期脚本）
        tool_registry.register(ReadSkillFileTool(self.skill_manager))
        tool_registry.register(RunSkillScriptTool(self.skill_manager))

        # 多 Agent 协作三工具（共享产物使用请求级短句柄注册表，保持 art://N 一致）
        artifact_store = ArtifactStore(handles)
        orchestrator = SubAgentOrchestrator(
            runner=self._build_subagent_runner(),
            artifact_store=artifact_store,
        )
        tool_registry.register(SpawnSubAgentTool(orchestrator))
        tool_registry.register(WaitSubAgentsTool(orchestrator))
        tool_registry.register(ReadArtifactTool(artifact_store))

        # 用户长期记忆主动检索
        tool_registry.register(
            SearchMemoryTool(self.memory_manager, default_user_id=user_id)
        )

        # 统一安全治理：Guardrail 防注入 → Policy 权限裁决 → HITL 审批/挂起。
        tool_registry.set_pre_execute_hook(
            build_governance_hook(
                self.policy,
                guardrail=self.guardrail,
                hitl_broker=self.hitl_broker,
                user_query_provider=lambda: query,
            )
        )

        # 上下文工程：渐进式压缩 + 压缩点持久化（与本请求共享同一把 Token 标尺）。
        compactor = ContextCompactor(
            llm_client=self.llm,
            estimator=estimator,
            max_context_tokens=self.settings.max_context_tokens,
            enabled=self.settings.enable_compaction,
        )

        async def _prepare_context(
            messages: list[Message],
            state: AgentState,
        ) -> list[Message]:
            # 先做模型边界的短句柄编码，再基于编码后的消息估算/压缩 Token。
            encoded = handles.encode_messages(messages)
            try:
                result = await compactor.compact(encoded, storage=self.storage)
            except Exception:  # noqa: BLE001 - 压缩失败不能阻断主对话
                return encoded

            if result.compacted:
                await on_event(
                    AgentEvent(
                        type=EventType.CONTEXT_COMPACTED,
                        round_index=state.current_round,
                        data={
                            "before_tokens": result.before_tokens,
                            "after_tokens": result.after_tokens,
                            "checkpoint_turn_id": result.checkpoint_turn_id,
                            "degraded": result.degraded,
                        },
                    )
                )
            return result.messages

        # Step 8 反思校验钩子：交付前拦截伪造引用与无据编造，最多触发一次定向返工。
        verifier = CitationVerifier(
            llm_client=self.llm,
            enabled=self.settings.enable_verifier,
        ).as_engine_hook()

        engine = AgentEngine(
            settings=self.settings,
            llm_client=self.llm,
            tool_registry=tool_registry,
            system_prompt=system_prompt,
            context_preparer=_prepare_context,
            verifier=verifier,
        )

        try:
            return await engine.execute(
                query,
                history=history,
                session_id=session_id,
                request_id=request_id,
                on_event=on_event,
                steer_queue=steer_queue,
                tier=ModelTier.STRONG,
            )
        finally:
            # 防御：模型派发了子任务却未等待时，主动取消仍存活的子 Agent，避免悬挂任务。
            await self._cancel_pending_subagents(orchestrator)

    # ------------------------------------------------------------------
    # 内部辅助
    # ------------------------------------------------------------------

    def _build_subagent_runner(self) -> Any:
        """构造子 Agent 执行器：以 FAST/STRONG 模型完成父 Agent 分配的独立子任务。"""

        async def _runner(
            task_name: str,
            instruction: str,
            tier: ModelTier,
        ) -> str:
            response = await self.llm.stream_chat(
                [
                    Message(role=Role.SYSTEM, content=_SUBAGENT_SYSTEM_PROMPT),
                    Message(
                        role=Role.USER,
                        content=f"子任务名称：{task_name}\n\n{instruction}",
                    ),
                ],
                tier=tier,
                tools=None,
            )
            return (response.content or "").strip() or "子任务未产生有效输出。"

        return _runner

    @staticmethod
    async def _cancel_pending_subagents(orchestrator: SubAgentOrchestrator) -> None:
        """best-effort 取消所有未进入终态的子 Agent 任务。"""
        for task in orchestrator.list_tasks():
            try:
                await orchestrator.cancel(task.task_id)
            except Exception:  # noqa: BLE001 - 清理阶段绝不能覆盖主流程结果
                continue
