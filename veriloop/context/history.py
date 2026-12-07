"""会话历史按预算重建与检索大载荷脱敏（Agent History Loader）。

核心工程设计（借鉴 WeKnora `internal/application/service/agent_history.go` 与 `persist.go`）：
1. DB 是唯一事实来源：每轮从 SQLite 重建消息列表，引擎自身保持跨轮无状态。
2. Checkpoint 优先截断：若会话存在已持久化的最新压缩点 `(turn_id, summary)`，
   直接以该摘要作为历史起点，仅重放该轮之后的新轮次，避免重复加载和重复摘要。
3. 历史检索结果一行脱敏（`VERILOOP_ENABLE_HISTORY_REDACTION`）：
   将历史轮次中 `search_knowledge` / `read_document` / `list_documents` 的大块文本载荷
   压缩为一行占位提示，显著降低多轮对话 Prompt Token 消耗，同时促使模型对新问题做新鲜检索。
4. 按 Token 预算倒序装填：从最新一轮往前放入预算，遇到第一个放不下的轮即停（保证连续性）；
   最新一轮即便单独超出预算也强制保留，交由 ContextCompactor 做轮内切分。
"""

from __future__ import annotations

from veriloop.context.token_estimator import CalibratedTokenEstimator
from veriloop.core.types import Message
from veriloop.storage.db import SQLiteStorage, StoredTurn

RETRIEVAL_TOOL_NAMES: frozenset[str] = frozenset(
    {"search_knowledge", "read_document", "list_documents"}
)


def redact_tool_output_for_history(
    tool_name: str,
    output: str,
    *,
    enabled: bool = True,
) -> str:
    """将历史轮次的知识库检索大载荷压缩为一行占位提示（enabled=False 或非检索工具原样返回）。"""
    raise NotImplementedError


def expand_turn_to_messages(
    turn: StoredTurn,
    *,
    redact_retrieval: bool = True,
) -> list[Message]:
    """将一轮 StoredTurn 展开为标准 OpenAI 消息序列，并为每条消息打上 `turn_id=turn.turn_id`。"""
    raise NotImplementedError


async def load_agent_history(
    storage: SQLiteStorage,
    session_id: str,
    *,
    estimator: CalibratedTokenEstimator,
    token_budget: int,
    redact_retrieval: bool = True,
    max_turns: int = 50,
) -> tuple[list[Message], float | None]:
    """从 SQLite 按 Token 预算与最新 Checkpoint 重建多轮历史消息。

    返回 `(history_messages, loaded_token_scale)`：
    - 若数据库已有该会话的 `context_token_scale`，先调用 `estimator.set_scale(loaded_scale)`
      使加载器与后续压缩器使用同一把校准标尺；
    - 仅加载 `completed_only=True` 的已完成轮次；
    - 若存在最新压缩点且其 `turn_id` 位于拉取的轮次中，以摘要消息开头，仅重放该轮之后的轮次；
    - 在 `token_budget` 约束下从最新轮往前连续装填（至少保留最新一轮）。
    """
    raise NotImplementedError
