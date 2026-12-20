"""全局配置与消融实验开关。

设计要点：
1. 统一对接硅基流动（SiliconFlow）OpenAI 兼容接口，单 Key 同时驱动强/弱对话模型、Embedding 与 Rerank。
2. 所有核心工程特性均抽象为布尔开关，便于后期跑消融实验（Ablation Study）产出可量化的对比数据。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(_PROJECT_ROOT / ".env", ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- SiliconFlow API 基础配置 ---
    siliconflow_api_key: str = Field(
        default="",
        alias="SILICONFLOW_API_KEY",
        description="硅基流动 API Key",
    )
    siliconflow_base_url: str = Field(
        default="https://api.siliconflow.cn/v1",
        alias="SILICONFLOW_BASE_URL",
        description="硅基流动 OpenAI 兼容端点",
    )

    # --- 异构模型路由表（解决 WeKnora 多任务同模型的成本/延迟痛点）---
    strong_model: str = Field(
        default="deepseek-ai/DeepSeek-V3",
        alias="VERILOOP_STRONG_MODEL",
        description="强推理模型：用于主规划、复杂多跳推理与最终综合回答",
    )
    fast_model: str = Field(
        default="Qwen/Qwen2.5-7B-Instruct",
        alias="VERILOOP_FAST_MODEL",
        description="轻量快模型：用于复杂度路由、上下文压缩、记忆蒸馏与子任务摘要",
    )
    embed_model: str = Field(
        default="BAAI/bge-m3",
        alias="VERILOOP_EMBED_MODEL",
        description="向量检索模型",
    )
    rerank_model: str = Field(
        default="BAAI/bge-reranker-v2-m3",
        alias="VERILOOP_RERANK_MODEL",
        description="交叉编码器重排模型",
    )

    # --- ReAct 与 LLM 运行时韧性参数（借鉴 WeKnora）---
    llm_stall_timeout_sec: float = Field(
        default=120.0,
        alias="VERILOOP_LLM_STALL_TIMEOUT_SEC",
        description="流式停顿超时（连续无新 token 才中断，避免误杀长思考过程）",
    )
    llm_max_retries: int = Field(
        default=2,
        alias="VERILOOP_LLM_MAX_RETRIES",
        description="瞬时网络/429/5xx 错误最大重试次数",
    )
    max_iterations: int = Field(
        default=15,
        alias="VERILOOP_MAX_ITERATIONS",
        description="ReAct 单轮问答最大迭代步数",
    )
    max_context_tokens: int = Field(
        default=64_000,
        alias="VERILOOP_MAX_CONTEXT_TOKENS",
        description="上下文窗口总预算",
    )

    # --- 消融实验开关（Ablation Flags）---
    enable_handle_isolation: bool = Field(
        default=True,
        alias="VERILOOP_ENABLE_HANDLE_ISOLATION",
        description="是否启用短句柄隔离 (UUID <-> cN/dN)",
    )
    enable_compaction: bool = Field(
        default=True,
        alias="VERILOOP_ENABLE_COMPACTION",
        description="是否启用上下文断点压缩",
    )
    enable_history_redaction: bool = Field(
        default=True,
        alias="VERILOOP_ENABLE_HISTORY_REDACTION",
        description="是否将历史轮次的检索大载荷脱敏为一行占位",
    )
    enable_adaptive_router: bool = Field(
        default=True,
        alias="VERILOOP_ENABLE_ADAPTIVE_ROUTER",
        description="是否启用复杂度路由 (Fast RAG vs ReAct)",
    )
    enable_verifier: bool = Field(
        default=True,
        alias="VERILOOP_ENABLE_VERIFIER",
        description="是否启用引用忠实度反思校验器 (Reflection Verifier)",
    )
    enable_guardrail: bool = Field(
        default=True,
        alias="VERILOOP_ENABLE_GUARDRAIL",
        description="是否启用 Fail-Closed 安全审校器",
    )
    enable_graph_rag: bool = Field(
        default=True,
        alias="VERILOOP_ENABLE_GRAPH_RAG",
        description="是否启用知识图谱 1-2 跳子图扩展召回（GraphRAG）",
    )

    # --- 可选生产基础设施配置（未配置时自动降级本地实现） ---
    redis_url: str = Field(
        default="",
        alias="VERILOOP_REDIS_URL",
        description="可选 Redis 连接串（如 redis://localhost:6379/0），用于缓存与限流",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取进程级缓存配置实例。测试时可调用 get_settings.cache_clear() 重置。"""
    return Settings()
