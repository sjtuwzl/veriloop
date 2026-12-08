# VeriLoop — 可观测、可核验、可评测的 Agentic RAG 与研究任务引擎

**VeriLoop** 是一款从零手写（不依赖 LangChain / CrewAI 黑盒封装）的 Python 异步 Agent 引擎，面向**技术文档、论文研读与实验数据分析**场景。项目深度吸收腾讯开源企业级知识框架 **WeKnora** 的生产级工程思想，并针对其实际短板在**自适应路由、反思核验、事件驱动协作与轨迹级评测**四个维度完成了差异化重构。

---

## 核心架构

```mermaid
flowchart TB
    User["用户输入 / Mid-run Steer"] --> Router["AdaptiveQueryRouter<br/>(0ms 启发式护栏 + FAST 模型分类)"]

    Router -- "寒暄/通用" --> Direct["Direct Chat"]
    Router -- "单跳事实" --> FastRAG["FastRAGRunner<br/>(单次混合检索 + 单次生成)"]
    Router -- "多跳/对比/SQL/脚本" --> Engine["Stateless ReAct Engine<br/>(Think → Analyze → Act → Observe)"]

    subgraph ContextEng["上下文工程层 (veriloop/context/)"]
        Handle["HandleRegistry<br/>UUID ↔ cN/dN/art://N 短句柄隔离"]
        Token["CalibratedTokenEstimator<br/>Usage 增量动态校准 scale"]
        Compact["ContextCompactor + History<br/>安全切点压缩 / Checkpoint 落库 / 历史检索脱敏"]
    end

    subgraph Runtime["工具与多智能体运行时"]
        Registry["ToolRegistry<br/>First-Wins / JSON修复 / 只读并发+写屏障 / 头70尾30截断"]
        RAG["Agentic RAG<br/>BM25+Vector+RRF+Rerank+MMR"]
        Data["DuckDB 只读 SQL 分析"]
        Skills["Skills 三级渐进式披露 (SKILL.md)"]
        Collab["SubAgentOrchestrator<br/>asyncio事件驱动 + 弱模型执行 + art://N 产物共享"]
    end

    subgraph Governance["安全治理、记忆与反思闭环"]
        Guard["PromptInjectionGuardrail (Fail-Closed)"]
        Policy["ExecutionPolicy + HITLBroker (Hot→Suspended)"]
        Verifier["CitationVerifier<br/>0-Token 机械引用核验 + FAST 语义裁判"]
        Memory["MemoryManager<br/>Pending 人工确认 + 拒绝抑制"]
    end

    Engine <--> ContextEng
    Engine <--> Runtime
    Registry --> Guard --> Policy
    Engine --> Verifier
    Engine <--> Memory
```

---

## 核心特性与工程亮点

1. **手写无状态 ReAct 引擎（`veriloop/core/engine.py`, `llm.py`）**
   * 跨轮无状态（历史每轮从 SQLite 按预算重建），原生支持停顿超时（Stall Timeout）、双通道思考切分（`reasoning_content` + `<think>` 状态机）、空回复 Nudge、死循环检测、运行中 **Steer 纠偏**与异常抢救降级合成。
2. **工具治理与并发屏障（`veriloop/tools/registry.py`, `data_tools.py`, `skill_loader.py`）**
   * `first-wins` 防工具同名劫持、字典序稳定导出（保障 Prompt Cache 命中）、JSON 畸形修复与参数类型纠偏、**只读并发 + 副作用串行屏障**、输出头 70% / 尾 30% 截断；
   * **DuckDB 只读 SQL 分析**：固定视图名 `dataset`，纵深拦截写操作及 `read_csv`/`read_parquet` 等外部文件表函数；
   * **Skills 三级渐进式披露**：Prompt 仅注入名称简介（L1）→ 按需读 `SKILL.md`（L2）→ 受限子进程执行 `scripts/*.py`（L3，禁 `shell=True`，强路径隔离）。
3. **透明四阶段混合检索（`veriloop/rag/`）**
   * 章节面包屑 + 代码围栏保护分块 → 中英代码混合分词 BM25 + 硅基流动 `bge-m3` 向量 → **RRF 融合** → `bge-reranker-v2-m3` 重排（含阈值保底抢救与拒绝提示）→ **MMR（$\lambda=0.7$）** 相对比值归一化去冗。
4. **硬核上下文工程（`veriloop/context/`）**
   * 短句柄隔离（`cN/dN/art://N`，固定 `artifact → chunk → doc` 编码顺序与词边界安全解码）；
   * 基于真实 API `Usage` 增量的自校准 Token 估算器；
   * 绝不拆散 `assistant(tool_calls)` 与 `tool` 的安全切点压缩 + 文件/句柄机械保底 + SQLite Checkpoint 持久化 + 历史检索结果一行脱敏。
5. **超越 WeKnora 的四大差异化升级**
   * **自适应复杂度路由（`router.py`）**：0ms 启发式护栏 + `FAST` 模型语义分类，异常安全回退 ReAct；
   * **两阶段反思校验器（`verifier.py`）**：补齐 WeKnora 未落地的 `reflection_enabled`，0-Token 拦住伪造引用 + `FAST` 语义裁判纠偏数值幻觉；
   * **事件驱动强弱模型协作（`collaboration/`）**：`asyncio.Event` 毫秒级唤醒替代 250ms 轮询，子任务默认 `FAST` 模型并通过 `art://N` 共享产物；
   * **轨迹级评测与消融套件（`eval/`）**：统一衡量 `Pass@1`、`Tool F1`、`Citation Groundedness`、`Injection Block Rate`、`Avg Tokens`、`Cache Hit`、`P95 Latency`，6 大特性全部支持环境变量一键消融。
6. **生产级安全治理与可控长期记忆（`governance/`, `memory/`）**
   * 统一权限裁决 `Decide(Action) -> allow / ask / deny` + 两段式 HITL（Hot 热等 → SQLite CAS 挂起恢复）+ **Fail-Closed** 防间接提示词注入审校；
   * 五维跨会话记忆，后台蒸馏默认进入 `PENDING` 需人工确认生效，拒绝自动留下抑制记录。

---

## 快速开始

### 1. 环境安装（Python 3.11+）
```bash
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -e ".[dev]"
cp .env.example .env        # 填入你的 SILICONFLOW_API_KEY
```

### 2. 运行全量单元测试（46 项离线单测，~1 秒全绿）
```bash
pytest -v
```

### 3. 运行内置论文与实验数据表 Demo
```bash
python -m veriloop.main --demo "对比 Transformer 与 FlashAttention-2 在显存访问和并行优化上的核心差异"
```

### 4. 运行消融评测套件
```bash
python -m veriloop.main --eval
```

---

## 目录结构

```text
veriloop/
├── config/settings.py         # 全局配置、硅基流动异构模型路由表、6 个消融开关
├── core/                      # types, llm, engine, router, verifier
├── context/                   # handles, token_estimator, compactor, history
├── rag/                       # ingestion (结构感知分块), retriever (BM25+Vec+RRF+Rerank+MMR)
├── tools/                     # base, registry, rag_tools, data_tools (DuckDB), skill_loader
├── governance/                # policy, hitl (Hot→Suspended), guardrail (Fail-Closed)
├── collaboration/             # artifacts (art://N), orchestrator (asyncio 事件驱动)
├── memory/manager.py          # Pending 确认制 + 拒绝抑制长期记忆
├── storage/db.py              # SQLite 异步持久化 (docs/chunks/turns/checkpoints/traces)
├── eval/                      # metrics, runner, dataset (语料 + benchmark.jsonl)
├── app.py                     # 端到端集成门面 VeriLoopApp
└── main.py                    # CLI 交互与一键消融入口
```

更多架构权衡与核心工程设计细节，请参阅 [DESIGN.md](./DESIGN.md)。
