"""VeriLoop Web 控制台后端（FastAPI + SSE 流式输出 + 多知识库管理 + 动态 API 配置）。

启动方式：
  python -m veriloop.web.server
  python -m veriloop.web.server --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from veriloop.app import VeriLoopApp
from veriloop.config.settings import Settings, get_settings
from veriloop.core.types import AgentEvent, EventType, Message, ModelTier, Role
from veriloop.governance.hitl import ApprovalResolution
from veriloop.infra.cache import (
    CircuitBreaker,
    MetricsCollector,
    RateLimiter,
    build_cache_backend,
)
from veriloop.infra.jobs import AsyncJobQueue
from veriloop.main import _EvalAutoApproveBroker, _SAMPLE_SKILLS_DIR, _discover_sample_corpus
from veriloop.memory.manager import MemoryCategory, MemoryStatus
from veriloop.rag.retriever import SiliconFlowRetrievalClient
from veriloop.storage.db import SQLiteStorage

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_TABULAR_EXTS = {".csv", ".tsv", ".parquet"}
_DOC_EXTS = {".md", ".markdown", ".txt", ".rst", ".log", ".pdf"}

PROVIDER_PRESETS: list[dict[str, Any]] = [
    {
        "id": "siliconflow",
        "name": "SiliconFlow（硅基流动）",
        "base_url": "https://api.siliconflow.cn/v1",
        "strong_model": "deepseek-ai/DeepSeek-V3",
        "fast_model": "Qwen/Qwen2.5-7B-Instruct",
        "embed_model": "BAAI/bge-m3",
        "rerank_model": "BAAI/bge-reranker-v2-m3",
        "offline_bm25": False,
        "note": "默认推荐：单 Key 同时驱动强/弱对话模型、bge-m3 向量与 Rerank 重排",
    },
    {
        "id": "deepseek",
        "name": "DeepSeek 官方 API",
        "base_url": "https://api.deepseek.com/v1",
        "strong_model": "deepseek-chat",
        "fast_model": "deepseek-chat",
        "embed_model": "",
        "rerank_model": "",
        "offline_bm25": True,
        "note": "官方无 Embedding/Rerank 接口，自动开启本地 BM25 离线检索",
    },
    {
        "id": "openai",
        "name": "OpenAI / 兼容中转",
        "base_url": "https://api.openai.com/v1",
        "strong_model": "gpt-4o",
        "fast_model": "gpt-4o-mini",
        "embed_model": "text-embedding-3-small",
        "rerank_model": "",
        "offline_bm25": False,
        "note": "支持 OpenAI 官方或任意兼容 /v1/chat/completions 的中转站",
    },
    {
        "id": "ollama",
        "name": "Ollama 本地模型",
        "base_url": "http://localhost:11434/v1",
        "strong_model": "qwen2.5:14b",
        "fast_model": "qwen2.5:7b",
        "embed_model": "bge-m3",
        "rerank_model": "",
        "offline_bm25": True,
        "note": "纯本地部署，无需外网 API Key（Key 可填 ollama）",
    },
    {
        "id": "custom",
        "name": "自定义 OpenAI 兼容端点",
        "base_url": "",
        "strong_model": "",
        "fast_model": "",
        "embed_model": "",
        "rerank_model": "",
        "offline_bm25": True,
        "note": "自由填写任意兼容 OpenAI Chat Completions 协议的服务地址",
    },
]


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _slugify_kb_id(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name.strip().lower()).strip("-_")
    if not slug:
        slug = f"kb-{uuid.uuid4().hex[:6]}"
    return slug[:40]


def _mask_secret(secret: str) -> str:
    s = (secret or "").strip()
    if not s:
        return ""
    if len(s) <= 8:
        return "*" * len(s)
    return f"{s[:4]}••••{s[-4:]}"


def _safe_filename(filename: str) -> str:
    base = Path(filename or "upload.txt").name
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", base).strip()
    return cleaned or f"file_{uuid.uuid4().hex[:6]}.txt"


def _real_hitl_broker(app: VeriLoopApp) -> Any:
    """返回应用的真实 HITLBroker。

    自动放行模式会在流式请求期间把 `app.hitl_broker` 临时替换为
    `_EvalAutoApproveBroker`；治理 API 的 list_pending / resolve 必须绕过它，
    始终访问真正落库的 HITLBroker。
    """
    broker = getattr(app, "_real_hitl_broker", None)
    if broker is None:
        broker = app.hitl_broker
        app._real_hitl_broker = broker
    return broker


# ---------------------------------------------------------------------------
# Pydantic Request / Response Models
# ---------------------------------------------------------------------------


class CreateKBRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=80)
    description: str = Field(default="", max_length=300)


class CreateNoteRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=120)
    content: str = Field(..., min_length=1)


class AddMemoryRequest(BaseModel):
    user_id: str = "default"
    category: str = "fact"
    content: str = Field(..., min_length=1)
    status: str = "pending"


class ApprovalResolveRequest(BaseModel):
    approved: bool
    reason: str = ""
    allow_in_session: bool = False


class ConfigUpdateRequest(BaseModel):
    provider: str | None = None
    base_url: str | None = None
    api_key: str | None = None
    strong_model: str | None = None
    fast_model: str | None = None
    embed_model: str | None = None
    rerank_model: str | None = None
    offline_bm25: bool | None = None
    max_iterations: int | None = Field(default=None, ge=1, le=30)
    max_context_tokens: int | None = Field(default=None, ge=4000, le=256000)
    enable_adaptive_router: bool | None = None
    enable_verifier: bool | None = None
    enable_guardrail: bool | None = None
    enable_handle_isolation: bool | None = None
    enable_compaction: bool | None = None
    enable_history_redaction: bool | None = None
    enable_graph_rag: bool | None = None


class ChatStreamRequest(BaseModel):
    kb_id: str = "default"
    session_id: str = "web-default"
    query: str = Field(..., min_length=1)
    auto_approve: bool = True


class SteerRequest(BaseModel):
    request_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class JobSubmitRequest(BaseModel):
    job_type: str = Field(..., min_length=1)
    kb_id: str = "default"
    idempotency_key: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Runtime Configuration & Multi-KB Manager
# ---------------------------------------------------------------------------


class WebRuntimeManager:
    """管理运行时 API 配置、多知识库隔离实例与活跃流式会话。"""

    def __init__(
        self,
        *,
        data_dir: Path,
        base_settings: Settings | None = None,
        llm_client_factory: Callable[[Settings], Any] | None = None,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.kbs_dir = self.data_dir / "kbs"
        self.config_path = self.data_dir / "web_config.json"
        self.kbs_dir.mkdir(parents=True, exist_ok=True)
        self._llm_client_factory = llm_client_factory

        base = base_settings or get_settings()
        self._env_api_key = base.siliconflow_api_key
        self._runtime_api_key = base.siliconflow_api_key
        self._provider = "siliconflow"
        self._offline_bm25 = not bool(base.siliconflow_api_key)
        self._settings = base.model_copy()

        self._load_persisted_config()
        self._ensure_default_kb()

        self.cache = build_cache_backend(self._settings.redis_url)
        self.rate_limiter = RateLimiter(max_requests=120, window_sec=60.0)
        self.embed_breaker = CircuitBreaker(
            "embedding",
            failure_threshold=3,
            recovery_timeout_sec=30.0,
        )
        self.metrics = MetricsCollector()
        self.job_queue = AsyncJobQueue(self.data_dir / "jobs.db", concurrency=4)
        self.job_queue.register_handler("ingest_note", self._job_ingest_note)
        self.job_queue.register_handler("import_demo", self._job_import_demo)
        self.job_queue.register_handler(
            "import_supply_chain",
            self._job_import_supply_chain,
        )

        self._app_cache: dict[str, VeriLoopApp] = {}
        self._app_lock = asyncio.Lock()
        self._active_steers: dict[str, asyncio.Queue[str]] = {}

    # --- Config ---

    def _load_persisted_config(self) -> None:
        if not self.config_path.exists():
            return
        try:
            raw = json.loads(self.config_path.read_text(encoding="utf-8"))
        except Exception:
            return
        if not isinstance(raw, dict):
            return

        self._provider = str(raw.get("provider") or self._provider)
        if "offline_bm25" in raw:
            self._offline_bm25 = bool(raw["offline_bm25"])

        updates: dict[str, Any] = {}
        mapping = {
            "base_url": "siliconflow_base_url",
            "strong_model": "strong_model",
            "fast_model": "fast_model",
            "embed_model": "embed_model",
            "rerank_model": "rerank_model",
            "max_iterations": "max_iterations",
            "max_context_tokens": "max_context_tokens",
            "enable_adaptive_router": "enable_adaptive_router",
            "enable_verifier": "enable_verifier",
            "enable_guardrail": "enable_guardrail",
            "enable_handle_isolation": "enable_handle_isolation",
            "enable_compaction": "enable_compaction",
            "enable_history_redaction": "enable_history_redaction",
            "enable_graph_rag": "enable_graph_rag",
        }
        for ui_key, setting_key in mapping.items():
            if ui_key in raw and raw[ui_key] is not None:
                updates[setting_key] = raw[ui_key]
        if updates:
            self._settings = self._settings.model_copy(update=updates)

    def _save_persisted_config(self) -> None:
        # 绝不将明文 API Key 落盘到 web_config.json，避免意外泄露
        payload = {
            "provider": self._provider,
            "base_url": self._settings.siliconflow_base_url,
            "strong_model": self._settings.strong_model,
            "fast_model": self._settings.fast_model,
            "embed_model": self._settings.embed_model,
            "rerank_model": self._settings.rerank_model,
            "offline_bm25": self._offline_bm25,
            "max_iterations": self._settings.max_iterations,
            "max_context_tokens": self._settings.max_context_tokens,
            "enable_adaptive_router": self._settings.enable_adaptive_router,
            "enable_verifier": self._settings.enable_verifier,
            "enable_guardrail": self._settings.enable_guardrail,
            "enable_handle_isolation": self._settings.enable_handle_isolation,
            "enable_compaction": self._settings.enable_compaction,
            "enable_history_redaction": self._settings.enable_history_redaction,
            "enable_graph_rag": self._settings.enable_graph_rag,
        }
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def get_public_config(self) -> dict[str, Any]:
        s = self._settings
        return {
            "provider": self._provider,
            "base_url": s.siliconflow_base_url,
            "api_key_configured": bool(self._runtime_api_key),
            "api_key_masked": _mask_secret(self._runtime_api_key),
            "api_key_from_env": bool(self._env_api_key) and self._runtime_api_key == self._env_api_key,
            "strong_model": s.strong_model,
            "fast_model": s.fast_model,
            "embed_model": s.embed_model,
            "rerank_model": s.rerank_model,
            "offline_bm25": self._offline_bm25,
            "max_iterations": s.max_iterations,
            "max_context_tokens": s.max_context_tokens,
            "enable_adaptive_router": s.enable_adaptive_router,
            "enable_verifier": s.enable_verifier,
            "enable_guardrail": s.enable_guardrail,
            "enable_handle_isolation": s.enable_handle_isolation,
            "enable_compaction": s.enable_compaction,
            "enable_history_redaction": s.enable_history_redaction,
            "enable_graph_rag": s.enable_graph_rag,
            "presets": PROVIDER_PRESETS,
        }

    async def update_config(self, req: ConfigUpdateRequest) -> dict[str, Any]:
        updates: dict[str, Any] = {}
        if req.provider is not None:
            self._provider = req.provider
        if req.base_url is not None:
            updates["siliconflow_base_url"] = req.base_url.strip()
        if req.api_key is not None and req.api_key.strip() != "":
            self._runtime_api_key = req.api_key.strip()
            updates["siliconflow_api_key"] = self._runtime_api_key
        if req.strong_model is not None:
            updates["strong_model"] = req.strong_model.strip()
        if req.fast_model is not None:
            updates["fast_model"] = req.fast_model.strip()
        if req.embed_model is not None:
            updates["embed_model"] = req.embed_model.strip()
        if req.rerank_model is not None:
            updates["rerank_model"] = req.rerank_model.strip()
        if req.offline_bm25 is not None:
            self._offline_bm25 = req.offline_bm25
        for flag in (
            "max_iterations",
            "max_context_tokens",
            "enable_adaptive_router",
            "enable_verifier",
            "enable_guardrail",
            "enable_handle_isolation",
            "enable_compaction",
            "enable_history_redaction",
            "enable_graph_rag",
        ):
            val = getattr(req, flag)
            if val is not None:
                updates[flag] = val

        if updates:
            self._settings = self._settings.model_copy(update=updates)
        self._save_persisted_config()
        await self._invalidate_all_apps()
        return self.get_public_config()

    async def _invalidate_all_apps(self) -> None:
        async with self._app_lock:
            for app in self._app_cache.values():
                await app.storage.close()
            self._app_cache.clear()

    # --- Knowledge Base Management ---

    def _kb_dir(self, kb_id: str) -> Path:
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", kb_id):
            raise HTTPException(status_code=400, detail="Invalid kb_id format")
        return self.kbs_dir / kb_id

    def _meta_path(self, kb_id: str) -> Path:
        return self._kb_dir(kb_id) / "meta.json"

    def _ensure_default_kb(self) -> None:
        default_dir = self.kbs_dir / "default"
        default_dir.mkdir(parents=True, exist_ok=True)
        meta_path = default_dir / "meta.json"
        if not meta_path.exists():
            meta = {
                "kb_id": "default",
                "name": "默认研究库",
                "description": "默认工作区，可上传自定义文档/CSV 或一键导入内置论文与实验数据表。",
                "created_at": _utc_now(),
                "datasets": [],
            }
            meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    def _read_meta(self, kb_id: str) -> dict[str, Any]:
        meta_path = self._meta_path(kb_id)
        if not meta_path.exists():
            raise HTTPException(status_code=404, detail=f"Knowledge base '{kb_id}' not found")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    def _write_meta(self, kb_id: str, meta: dict[str, Any]) -> None:
        meta_path = self._meta_path(kb_id)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    async def get_app(self, kb_id: str) -> VeriLoopApp:
        meta = self._read_meta(kb_id)
        async with self._app_lock:
            cached = self._app_cache.get(kb_id)
            if cached is not None:
                return cached

            kb_dir = self._kb_dir(kb_id)
            db_path = kb_dir / "kb.db"
            cfg = self._settings.model_copy(
                update={"siliconflow_api_key": self._runtime_api_key}
            )
            use_remote = (
                not self._offline_bm25
                and bool(cfg.siliconflow_api_key)
                and bool(cfg.embed_model)
            )
            provider = SiliconFlowRetrievalClient(cfg) if use_remote else None
            llm_client = (
                self._llm_client_factory(cfg)
                if self._llm_client_factory is not None
                else None
            )

            app = VeriLoopApp(
                settings=cfg,
                db_path=db_path,
                skill_dirs=[_SAMPLE_SKILLS_DIR],
                llm_client=llm_client,
                retrieval_provider=provider,
                retrieval_cache=self.cache,
                retrieval_circuit_breaker=self.embed_breaker,
            )
            await app.initialize()
            for ds in meta.get("datasets", []):
                ds_path = Path(ds["path"])
                if ds_path.exists():
                    app.register_dataset(
                        ds_path,
                        dataset_id=ds["dataset_id"],
                        title=ds.get("title") or ds_path.name,
                    )
            self._app_cache[kb_id] = app
            return app

    async def list_kbs(self) -> list[dict[str, Any]]:
        results: list[dict[str, Any]] = []
        for entry in sorted(self.kbs_dir.iterdir(), key=lambda p: p.name):
            meta_file = entry / "meta.json"
            if not entry.is_dir() or not meta_file.exists():
                continue
            try:
                meta = json.loads(meta_file.read_text(encoding="utf-8"))
                kb_id = meta["kb_id"]
                app = await self.get_app(kb_id)
                results.append(
                    {
                        "kb_id": kb_id,
                        "name": meta.get("name", kb_id),
                        "description": meta.get("description", ""),
                        "created_at": meta.get("created_at", ""),
                        "doc_count": len(app.knowledge_store.documents),
                        "chunk_count": len(app.knowledge_store.chunks),
                        "dataset_count": len(app.dataset_catalog.list_entries()),
                        "has_vectors": app.knowledge_store.has_vectors(),
                    }
                )
            except Exception:
                continue
        results.sort(key=lambda item: (item["kb_id"] != "default", item["created_at"]))
        return results

    async def create_kb(self, req: CreateKBRequest) -> dict[str, Any]:
        base_id = _slugify_kb_id(req.name)
        kb_id = base_id
        suffix = 1
        while (self.kbs_dir / kb_id).exists():
            kb_id = f"{base_id}-{suffix}"
            suffix += 1

        kb_dir = self._kb_dir(kb_id)
        (kb_dir / "uploads").mkdir(parents=True, exist_ok=True)
        meta = {
            "kb_id": kb_id,
            "name": req.name.strip(),
            "description": req.description.strip(),
            "created_at": _utc_now(),
            "datasets": [],
        }
        self._write_meta(kb_id, meta)
        await self.get_app(kb_id)
        return {
            **meta,
            "doc_count": 0,
            "chunk_count": 0,
            "dataset_count": 0,
            "has_vectors": False,
        }

    async def delete_kb(self, kb_id: str) -> None:
        if kb_id == "default":
            raise HTTPException(status_code=400, detail="Cannot delete default knowledge base")
        kb_dir = self._kb_dir(kb_id)
        if not kb_dir.exists():
            raise HTTPException(status_code=404, detail=f"Knowledge base '{kb_id}' not found")
        async with self._app_lock:
            app = self._app_cache.pop(kb_id, None)
            if app is not None:
                await app.storage.close()
        shutil.rmtree(kb_dir, ignore_errors=True)

    async def get_kb_items(self, kb_id: str) -> dict[str, Any]:
        meta = self._read_meta(kb_id)
        app = await self.get_app(kb_id)
        docs = []
        for doc in app.knowledge_store.list_documents():
            chunks = app.knowledge_store.get_chunks_by_doc(doc.doc_id)
            vec_count = sum(1 for c in chunks if c.chunk_id in app.knowledge_store.embeddings)
            docs.append(
                {
                    "doc_id": doc.doc_id,
                    "title": doc.title,
                    "source_path": doc.source_path,
                    "total_chunks": len(chunks),
                    "vector_chunks": vec_count,
                }
            )
        datasets = [
            {
                "dataset_id": ds.dataset_id,
                "title": ds.title,
                "file_type": ds.file_type,
                "path": ds.file_path,
            }
            for ds in app.dataset_catalog.list_entries()
        ]
        return {
            "kb": {
                "kb_id": meta["kb_id"],
                "name": meta.get("name", kb_id),
                "description": meta.get("description", ""),
            },
            "documents": docs,
            "datasets": datasets,
            "has_vectors": app.knowledge_store.has_vectors(),
        }

    async def upload_file(self, kb_id: str, upload: UploadFile) -> dict[str, Any]:
        meta = self._read_meta(kb_id)
        app = await self.get_app(kb_id)
        filename = _safe_filename(upload.filename or "document.md")
        ext = Path(filename).suffix.lower()

        uploads_dir = self._kb_dir(kb_id) / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        dest = uploads_dir / filename
        raw_bytes = await upload.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        dest.write_bytes(raw_bytes)

        if ext in _TABULAR_EXTS:
            dataset_id = _slugify_kb_id(dest.stem).replace("-", "_")
            entry = app.register_dataset(dest, dataset_id=dataset_id, title=filename)
            datasets = [d for d in meta.get("datasets", []) if d["dataset_id"] != entry.dataset_id]
            datasets.append(
                {
                    "dataset_id": entry.dataset_id,
                    "title": entry.title,
                    "path": str(dest),
                    "file_type": entry.file_type,
                }
            )
            meta["datasets"] = datasets
            self._write_meta(kb_id, meta)
            return {
                "kind": "dataset",
                "dataset_id": entry.dataset_id,
                "title": entry.title,
                "file_type": entry.file_type,
            }

        if ext in _DOC_EXTS or ext == "":
            doc = await app.ingest_file(dest, title=dest.stem)
            return {
                "kind": "document",
                "doc_id": doc.doc_id,
                "title": doc.title,
                "total_chunks": doc.total_chunks,
            }

        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: .md, .txt, .pdf, .csv, .tsv, .parquet",
        )

    async def add_note(self, kb_id: str, req: CreateNoteRequest) -> dict[str, Any]:
        self._read_meta(kb_id)
        app = await self.get_app(kb_id)
        uploads_dir = self._kb_dir(kb_id) / "uploads"
        uploads_dir.mkdir(parents=True, exist_ok=True)
        safe_stem = _safe_filename(req.title)
        if not safe_stem.lower().endswith(".md"):
            safe_stem += ".md"
        dest = uploads_dir / safe_stem
        dest.write_text(req.content, encoding="utf-8")
        doc = await app.ingest_file(dest, title=req.title.strip())
        return {
            "kind": "document",
            "doc_id": doc.doc_id,
            "title": doc.title,
            "total_chunks": doc.total_chunks,
        }

    async def delete_document(self, kb_id: str, doc_id: str) -> None:
        app = await self.get_app(kb_id)
        deleted = await app.storage.delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        app.knowledge_store = await app.storage.load_knowledge_store()
        app.retriever._store = app.knowledge_store  # noqa: SLF001

    async def delete_dataset(self, kb_id: str, dataset_id: str) -> None:
        meta = self._read_meta(kb_id)
        before = len(meta.get("datasets", []))
        meta["datasets"] = [
            d for d in meta.get("datasets", []) if d.get("dataset_id") != dataset_id
        ]
        if len(meta["datasets"]) == before:
            raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")
        self._write_meta(kb_id, meta)
        async with self._app_lock:
            app = self._app_cache.pop(kb_id, None)
            if app is not None:
                await app.storage.close()

    async def import_demo_corpus(self, kb_id: str) -> dict[str, Any]:
        """一键导入内置论文文档与 CSV 实验表（优先复用 eval_corpus_vec_cache.db 向量，免重复 Embedding）。"""
        meta = self._read_meta(kb_id)
        app = await self.get_app(kb_id)
        docs, csvs = _discover_sample_corpus()

        existing_titles = {d.title for d in app.knowledge_store.list_documents()}
        imported_docs = 0

        cache_db = _PROJECT_ROOT / "data" / "eval_corpus_vec_cache.db"
        if cache_db.exists() and not self._offline_bm25:
            cache_storage = SQLiteStorage(cache_db)
            await cache_storage.init_db()
            try:
                cached_store = await cache_storage.load_knowledge_store()
                for doc in cached_store.list_documents():
                    if doc.title in existing_titles:
                        continue
                    chunks = cached_store.get_chunks_by_doc(doc.doc_id)
                    embeddings = {
                        c.chunk_id: cached_store.embeddings[c.chunk_id]
                        for c in chunks
                        if c.chunk_id in cached_store.embeddings
                    }
                    await app.storage.save_document(doc, chunks, embeddings=embeddings or None)
                    imported_docs += 1
            finally:
                await cache_storage.close()
            app.knowledge_store = await app.storage.load_knowledge_store()
            app.retriever._store = app.knowledge_store  # noqa: SLF001
        else:
            for doc_path in docs:
                if doc_path.stem in existing_titles:
                    continue
                await app.ingest_file(doc_path, title=doc_path.stem)
                imported_docs += 1

        imported_datasets = 0
        ds_list = list(meta.get("datasets", []))
        existing_ds_ids = {d["dataset_id"] for d in ds_list}
        for csv_path in csvs:
            ds_id = csv_path.stem
            if ds_id not in existing_ds_ids:
                entry = app.register_dataset(csv_path, dataset_id=ds_id, title=csv_path.name)
                ds_list.append(
                    {
                        "dataset_id": entry.dataset_id,
                        "title": entry.title,
                        "path": str(csv_path),
                        "file_type": entry.file_type,
                    }
                )
                imported_datasets += 1
        meta["datasets"] = ds_list
        self._write_meta(kb_id, meta)

        return {
            "imported_docs": imported_docs,
            "imported_datasets": imported_datasets,
            "total_docs": len(app.knowledge_store.documents),
            "total_chunks": len(app.knowledge_store.chunks),
            "has_vectors": app.knowledge_store.has_vectors(),
        }

    async def import_supply_chain(self, kb_id: str) -> dict[str, Any]:
        """导入工业供应链 BOM 指南与供应商质量指标 CSV，返回导入计数与图谱三元组数。"""
        meta = self._read_meta(kb_id)
        app = await self.get_app(kb_id)
        source_dir = _PROJECT_ROOT / "examples" / "supply_chain"
        guide_path = source_dir / "bom_and_process_guide.md"
        metrics_path = source_dir / "supplier_quality_metrics.csv"
        if not guide_path.exists() or not metrics_path.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Supply chain demo files not found under '{source_dir}'",
            )

        existing_titles = {d.title for d in app.knowledge_store.list_documents()}
        imported_docs = 0
        if guide_path.stem not in existing_titles:
            await app.ingest_file(guide_path, title=guide_path.stem)
            imported_docs += 1

        ds_list = list(meta.get("datasets", []))
        existing_ds_ids = {d["dataset_id"] for d in ds_list}
        imported_datasets = 0
        ds_id = metrics_path.stem
        if ds_id not in existing_ds_ids:
            entry = app.register_dataset(metrics_path, dataset_id=ds_id, title=metrics_path.name)
            ds_list.append(
                {
                    "dataset_id": entry.dataset_id,
                    "title": entry.title,
                    "path": str(metrics_path),
                    "file_type": entry.file_type,
                }
            )
            imported_datasets += 1
        meta["datasets"] = ds_list
        self._write_meta(kb_id, meta)

        return {
            "imported_docs": imported_docs,
            "imported_datasets": imported_datasets,
            "triple_count": len(app.knowledge_store.graph.triples),
        }

    async def _job_ingest_note(self, payload: dict[str, Any]) -> dict[str, Any]:
        kb_id = str(payload.get("kb_id") or "default")
        title = str(payload.get("title") or "").strip()
        content = str(payload.get("content") or "")
        if not title or not content:
            raise ValueError("ingest_note requires non-empty 'title' and 'content'")
        return await self.add_note(kb_id, CreateNoteRequest(title=title, content=content))

    async def _job_import_demo(self, payload: dict[str, Any]) -> dict[str, Any]:
        kb_id = str(payload.get("kb_id") or "default")
        return await self.import_demo_corpus(kb_id)

    async def _job_import_supply_chain(self, payload: dict[str, Any]) -> dict[str, Any]:
        kb_id = str(payload.get("kb_id") or "default")
        return await self.import_supply_chain(kb_id)


# ---------------------------------------------------------------------------
# FastAPI App Factory
# ---------------------------------------------------------------------------


def create_app(
    *,
    data_dir: Path | None = None,
    base_settings: Settings | None = None,
    llm_client_factory: Callable[[Settings], Any] | None = None,
) -> FastAPI:
    runtime = WebRuntimeManager(
        data_dir=data_dir or (_PROJECT_ROOT / "data"),
        base_settings=base_settings,
        llm_client_factory=llm_client_factory,
    )

    @asynccontextmanager
    async def lifespan(_api: FastAPI):
        await runtime.job_queue.start_workers()
        try:
            yield
        finally:
            await runtime.job_queue.stop_workers()

    api = FastAPI(title="VeriLoop Web Console", version="0.1.0", lifespan=lifespan)
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.middleware("http")
    async def observability_middleware(request: Request, call_next: Callable[[Request], Any]) -> Any:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex
        runtime.metrics.inc("http_requests")
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        finally:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            runtime.metrics.observe_latency("http_latency", elapsed_ms)
        response.headers["X-Request-ID"] = request_id
        return response

    api.state.runtime = runtime

    @api.get("/api/health")
    async def health() -> dict[str, Any]:
        return {"status": "ok", "service": "veriloop-web"}

    # --- Observability & Async Jobs ---

    @api.get("/api/metrics")
    async def get_metrics() -> dict[str, Any]:
        return {
            **runtime.metrics.snapshot(),
            "cache": runtime.cache.stats(),
            "rate_limiter": runtime.rate_limiter.stats(),
            "circuit_breaker": runtime.embed_breaker.stats(),
            "jobs": await runtime.job_queue.stats(),
        }

    @api.get("/metrics")
    async def prometheus_metrics() -> PlainTextResponse:
        return PlainTextResponse(
            runtime.metrics.render_prometheus(),
            media_type="text/plain; version=0.0.4",
        )

    @api.post("/api/jobs")
    async def submit_job(req: JobSubmitRequest) -> dict[str, Any]:
        job_payload = dict(req.payload)
        if req.kb_id != "default" and "kb_id" not in job_payload:
            job_payload["kb_id"] = req.kb_id
        rec, dedup = await runtime.job_queue.submit(
            req.job_type,
            job_payload,
            kb_id=req.kb_id,
            idempotency_key=req.idempotency_key,
        )
        return {"job": rec.model_dump(), "deduplicated": dedup}

    @api.get("/api/jobs")
    async def list_jobs() -> dict[str, Any]:
        return {"jobs": [j.model_dump() for j in await runtime.job_queue.list_jobs(limit=50)]}

    @api.get("/api/jobs/{job_id}")
    async def get_job(job_id: str) -> dict[str, Any]:
        job = await runtime.job_queue.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found")
        return job.model_dump()

    # --- Config & API Selection ---

    @api.get("/api/config")
    async def get_config() -> dict[str, Any]:
        return runtime.get_public_config()

    @api.post("/api/config")
    async def update_config(req: ConfigUpdateRequest) -> dict[str, Any]:
        return await runtime.update_config(req)

    @api.post("/api/config/test")
    async def test_config() -> dict[str, Any]:
        t0 = time.perf_counter()
        app = await runtime.get_app("default")
        try:
            resp = await app.llm.chat(
                [Message(role=Role.USER, content="Reply with OK only.")],
                tier=ModelTier.FAST,
                max_tokens=16,
            )
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "ok": True,
                "model": runtime._settings.fast_model,  # noqa: SLF001
                "reply": (resp.content or "").strip()[:120],
                "latency_ms": elapsed_ms,
            }
        except Exception as exc:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "latency_ms": elapsed_ms,
            }

    # --- Knowledge Base CRUD ---

    @api.get("/api/kbs")
    async def list_kbs() -> dict[str, Any]:
        return {"kbs": await runtime.list_kbs()}

    @api.post("/api/kbs")
    async def create_kb(req: CreateKBRequest) -> dict[str, Any]:
        return await runtime.create_kb(req)

    @api.delete("/api/kbs/{kb_id}")
    async def delete_kb(kb_id: str) -> dict[str, Any]:
        await runtime.delete_kb(kb_id)
        return {"deleted": kb_id}

    @api.get("/api/kbs/{kb_id}/items")
    async def get_kb_items(kb_id: str) -> dict[str, Any]:
        return await runtime.get_kb_items(kb_id)

    @api.get("/api/kbs/{kb_id}/documents/{doc_id}")
    async def get_document_chunks(kb_id: str, doc_id: str) -> dict[str, Any]:
        app = await runtime.get_app(kb_id)
        doc = app.knowledge_store.documents.get(doc_id)
        if doc is None:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found")
        chunks = app.knowledge_store.get_chunks_by_doc(doc_id)
        return {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "source_path": doc.source_path,
            "chunks": [
                {
                    "chunk_id": c.chunk_id,
                    "chunk_index": c.chunk_index,
                    "section_path": c.section_path,
                    "content": c.content,
                    "has_vector": c.chunk_id in app.knowledge_store.embeddings,
                }
                for c in chunks
            ],
        }

    @api.post("/api/kbs/{kb_id}/upload")
    async def upload_files(kb_id: str, files: list[UploadFile] = File(...)) -> dict[str, Any]:
        results = []
        for f in files:
            results.append(await runtime.upload_file(kb_id, f))
        return {"uploaded": results}

    @api.post("/api/kbs/{kb_id}/notes")
    async def add_note(kb_id: str, req: CreateNoteRequest) -> dict[str, Any]:
        return await runtime.add_note(kb_id, req)

    @api.delete("/api/kbs/{kb_id}/documents/{doc_id}")
    async def delete_document(kb_id: str, doc_id: str) -> dict[str, Any]:
        await runtime.delete_document(kb_id, doc_id)
        return {"deleted": doc_id}

    @api.delete("/api/kbs/{kb_id}/datasets/{dataset_id}")
    async def delete_dataset(kb_id: str, dataset_id: str) -> dict[str, Any]:
        await runtime.delete_dataset(kb_id, dataset_id)
        return {"deleted": dataset_id}

    @api.post("/api/kbs/{kb_id}/import-demo")
    async def import_demo(kb_id: str) -> dict[str, Any]:
        return await runtime.import_demo_corpus(kb_id)

    @api.get("/api/kbs/{kb_id}/graph")
    async def get_kb_graph(kb_id: str) -> dict[str, Any]:
        app = await runtime.get_app(kb_id)
        return app.knowledge_store.graph.summary()

    @api.post("/api/kbs/{kb_id}/import-supply-chain")
    async def import_supply_chain(kb_id: str) -> dict[str, Any]:
        return await runtime.import_supply_chain(kb_id)

    # --- Long-Term Memory Management ---

    @api.get("/api/kbs/{kb_id}/memories")
    async def list_memories(
        kb_id: str,
        user_id: str = "default",
        status: str | None = None,
    ) -> dict[str, Any]:
        app = await runtime.get_app(kb_id)
        status_filter: MemoryStatus | None = None
        if status:
            try:
                status_filter = MemoryStatus(status.strip().lower())
            except ValueError:
                raise HTTPException(
                    status_code=400,
                    detail=f"Invalid memory status '{status}'. Allowed: pending, active, rejected",
                )
        items = await app.memory_manager.list_memories(user_id, status=status_filter)
        return {"memories": [m.model_dump() for m in items]}

    @api.post("/api/kbs/{kb_id}/memories")
    async def add_memory(kb_id: str, req: AddMemoryRequest) -> dict[str, Any]:
        app = await runtime.get_app(kb_id)
        try:
            category = MemoryCategory(req.category.strip().lower())
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Invalid memory category '{req.category}'. "
                    "Allowed: profile, preference, fact, task, interest"
                ),
            )
        try:
            status = MemoryStatus(req.status.strip().lower())
        except ValueError:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid memory status '{req.status}'. Allowed: pending, active, rejected",
            )
        item = await app.memory_manager.add_memory(
            user_id=req.user_id,
            category=category,
            content=req.content,
            status=status,
        )
        if item is None:
            raise HTTPException(
                status_code=400,
                detail="Memory was rejected/suppressed or duplicates an existing memory",
            )
        return item.model_dump()

    @api.post("/api/kbs/{kb_id}/memories/{memory_id}/confirm")
    async def confirm_memory(kb_id: str, memory_id: str) -> dict[str, Any]:
        app = await runtime.get_app(kb_id)
        try:
            item = await app.memory_manager.confirm(memory_id)
        except ValueError:
            raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found")
        return item.model_dump()

    @api.post("/api/kbs/{kb_id}/memories/{memory_id}/reject")
    async def reject_memory(kb_id: str, memory_id: str) -> dict[str, Any]:
        app = await runtime.get_app(kb_id)
        try:
            item = await app.memory_manager.reject(memory_id)
        except ValueError:
            raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found")
        return item.model_dump()

    # --- HITL Approval Management ---

    @api.get("/api/kbs/{kb_id}/approvals")
    async def list_approvals(
        kb_id: str,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        app = await runtime.get_app(kb_id)
        broker = _real_hitl_broker(app)
        items = await broker.list_pending(session_id=session_id)
        return {"approvals": [r.model_dump() for r in items]}

    @api.post("/api/kbs/{kb_id}/approvals/{prompt_id}/resolve")
    async def resolve_approval(
        kb_id: str,
        prompt_id: str,
        req: ApprovalResolveRequest,
    ) -> dict[str, Any]:
        app = await runtime.get_app(kb_id)
        broker = _real_hitl_broker(app)
        try:
            resolved = await broker.resolve(
                prompt_id,
                ApprovalResolution(
                    approved=req.approved,
                    reason=req.reason,
                    allow_in_session=req.allow_in_session,
                ),
            )
        except ValueError:
            raise HTTPException(
                status_code=404,
                detail=f"Approval '{prompt_id}' not found or already resolved",
            )
        return resolved.model_dump()

    # --- Sessions ---

    @api.get("/api/kbs/{kb_id}/sessions")
    async def list_sessions(kb_id: str) -> dict[str, Any]:
        app = await runtime.get_app(kb_id)
        return {"sessions": await app.storage.list_sessions()}

    @api.get("/api/kbs/{kb_id}/sessions/{session_id}")
    async def get_session_turns(kb_id: str, session_id: str) -> dict[str, Any]:
        app = await runtime.get_app(kb_id)
        turns = await app.storage.get_session_turns(session_id, limit=50)
        return {
            "session_id": session_id,
            "turns": [
                {
                    "turn_id": t.turn_id,
                    "query": t.query,
                    "final_answer": t.final_answer,
                    "rounds": len(t.steps),
                    "total_usage": t.total_usage.model_dump(),
                    "created_at": t.created_at,
                }
                for t in turns
            ],
        }

    @api.delete("/api/kbs/{kb_id}/sessions/{session_id}")
    async def clear_session(kb_id: str, session_id: str) -> dict[str, Any]:
        app = await runtime.get_app(kb_id)
        deleted = await app.storage.clear_session(session_id)
        return {"session_id": session_id, "deleted_turns": deleted}

    # --- Streaming Query (SSE) + Mid-run Steer ---

    @api.post("/api/chat/steer")
    async def steer_chat(req: SteerRequest) -> dict[str, Any]:
        q = runtime._active_steers.get(req.request_id)  # noqa: SLF001
        if q is None:
            raise HTTPException(status_code=404, detail="No active request with this request_id")
        await q.put(req.message.strip())
        return {"ok": True}

    @api.post("/api/chat/stream")
    async def chat_stream(req: ChatStreamRequest) -> StreamingResponse:
        app = await runtime.get_app(req.kb_id)
        real_broker = _real_hitl_broker(app)
        # 自动放行只在本次流式请求期间临时生效；结束后立即还原真实 HITLBroker，
        # 避免治理 API（list_pending / resolve）访问到假的自动放行代理。
        app.hitl_broker = _EvalAutoApproveBroker() if req.auto_approve else real_broker  # type: ignore[assignment]

        stream_request_id = uuid.uuid4().hex[:12]
        event_queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        steer_queue: asyncio.Queue[str] = asyncio.Queue()
        runtime._active_steers[stream_request_id] = steer_queue  # noqa: SLF001

        async def _on_event(event: AgentEvent) -> None:
            await event_queue.put(
                {
                    "type": event.type.value,
                    "round_index": event.round_index,
                    "data": event.data,
                }
            )

        async def _runner() -> None:
            t0 = time.perf_counter()
            try:
                await event_queue.put(
                    {
                        "type": "meta",
                        "data": {
                            "request_id": stream_request_id,
                            "kb_id": req.kb_id,
                            "session_id": req.session_id,
                        },
                    }
                )
                state, decision = await app.ask(
                    req.query,
                    session_id=req.session_id,
                    on_event=_on_event,
                    steer_queue=steer_queue,
                )
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                await event_queue.put(
                    {
                        "type": "summary",
                        "data": {
                            "route_mode": decision.mode.value,
                            "route_decided_by": decision.decided_by,
                            "route_reason": decision.reason,
                            "rounds": len(state.steps),
                            "final_answer": state.final_answer,
                            "total_usage": state.total_usage.model_dump(),
                            "latency_ms": elapsed_ms,
                            "citations": state.citation_map,
                        },
                    }
                )
            except Exception as exc:
                await event_queue.put(
                    {
                        "type": EventType.ERROR.value,
                        "data": {"error": f"{type(exc).__name__}: {exc}"},
                    }
                )
            finally:
                app.hitl_broker = real_broker  # type: ignore[assignment]
                runtime._active_steers.pop(stream_request_id, None)  # noqa: SLF001
                await event_queue.put(None)

        async def _sse_generator():
            task = asyncio.create_task(_runner())
            try:
                while True:
                    item = await event_queue.get()
                    if item is None:
                        break
                    yield f"data: {json.dumps(item, ensure_ascii=False, default=str)}\n\n"
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(
            _sse_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    # --- Static Frontend ---

    if _STATIC_DIR.exists():
        api.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @api.get("/")
    async def serve_index() -> FileResponse:
        index_file = _STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found")
        return FileResponse(index_file)

    return api


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="VeriLoop Web Console Server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default 8000)")
    args = parser.parse_args()

    app = create_app()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
