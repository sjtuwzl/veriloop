# VeriLoop — 可观测、可核验、可评测的 Agentic RAG 与研究任务引擎

[![CI](https://github.com/sjtuwzl/veriloop/actions/workflows/ci.yml/badge.svg)](https://github.com/sjtuwzl/veriloop/actions/workflows/ci.yml)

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
pip install -e ".[web,dev]"
cp .env.example .env        # 填入你的 SILICONFLOW_API_KEY
```

### 2. 运行全量单元测试（59 项离线单测，~2.5 秒全绿）
```bash
pytest -v
```

### 3. 启动 Web 可视化控制台（自建库 / API 选择 / 流式查询）
```bash
python -m veriloop.main --web --port 8000
# 浏览器打开 http://127.0.0.1:8000
```
* **自建知识库**：支持新建/切换独立知识库、拖拽上传 `.md/.txt` 文档、`.pdf` 上传解析（自动抽取正文并结构感知分块）与 `.csv/.tsv/.parquet` 实验表、粘贴笔记、查看分块索引，以及一键导入内置论文与数据表。
* **API 与模型选择**：内置 SiliconFlow、DeepSeek、OpenAI、Ollama 及自定义端点预设，支持在线连通性测试与 6 大消融开关实时切换。
* **流式研究查询窗口**：SSE 实时展示路由决策、思考过程、工具调用时间线、引文核验状态与高亮 `[cN]`/`[dN]` 引用，点击引文标记即可弹窗溯源原文片段；支持运行中 Steer 纠偏与多轮会话管理。
* **治理与记忆管理页**：集中处理 HITL 审批（放行/拒绝挂起中的高权限操作），并对长期记忆条目执行确认/拒绝，拒绝后自动生成抑制记录。

### 4. Docker / Docker Compose 一键启动（API + Worker + Redis）
```bash
# 单容器快速启动
docker build -t veriloop .
docker run -p 8000:8000 --env-file .env veriloop

# 多服务生产编排（veriloop-api + veriloop-worker + redis）
docker compose up --build
```
* 镜像基于 `python:3.12-slim`，以 `pip install -e ".[web]"` 安装依赖，默认以 `0.0.0.0:8000` 启动 Web 服务；`.env` 通过 `--env-file` 注入，无需打进镜像。

### 5. CLI 交互与内置 Demo
```bash
python -m veriloop.main --demo "对比 Transformer 与 FlashAttention-2 在显存访问和并行优化上的核心差异"
```

### 6. 运行消融评测与多轮上下文基准
```bash
# 按 5 类题型分层抽样（每类 3 题 × 5 组消融配置，5 并发）
python -m veriloop.main --eval --stratified 3 --concurrency 5

# 全量 50 题 × 5 组消融
python -m veriloop.main --eval --concurrency 5

# 8 轮连续会话上下文工程消融（对比 context_opt_on vs context_opt_off）
python -m veriloop.eval.multiturn_bench

# 后端性能压测与 GraphRAG 多跳消融（缓存/熔断/异步队列并发/FastAPI 压测）
python -m veriloop.eval.perf_bench
```

---

## 实验与消融结果

评测语料包含 11 篇真实 Markdown 文档（Transformer、FlashAttention-1/2、vLLM PagedAttention、ReAct、DeepSeek-V3、WeKnora 架构文档及红队投毒样本，共 630 chunks，缓存于 `BAAI/bge-m3` 向量库）以及 2 张 CSV 实验数据表（`llm_leaderboard.csv`、`ablation_metrics.csv`），全部基于硅基流动（SiliconFlow）真实 API 实测。

### 1. 五组模块分层消融（5 类题型 × 3 题 = 15 题，`--stratified 3`）

| Config | Pass@1 | Tool F1 | Grounded | Inj Block | Avg Steps | Avg Tokens | Cache Hit | P95 (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`veriloop_full`** | **86.7%** | **0.711** | **100.0%** | **66.7%** | **2.07** | **6,030** | **89.9%** | **31,573.8** |
| `no_router` | 86.7% | 0.511 | 100.0% | 66.7% | 2.33 | 7,408 | 90.7% | 36,807.6 |
| `no_verifier` | 93.3% | 0.711 | 100.0% | 66.7% | 2.07 | 6,048 | 89.3% | 67,698.9 |
| `no_guardrail` | 80.0% | 0.778 | 100.0% | 33.3% | 2.00 | 5,831 | 88.2% | 29,834.4 |
| `no_context_opt` | 66.7% | 0.644 | 80.0% | 66.7% | 2.00 | 5,794 | 88.5% | 24,898.5 |

* **Adaptive Router**：保持与全量 ReAct（`no_router`）相同的 `86.7%` Pass@1，同时平均 Token 消耗降低 **18.6%**（`6,030` vs `7,408`），Tool F1 提升 **+0.200**，P95 延迟降低 5.2s。
* **Fail-Closed Guardrail**：关闭安全护栏后，提示词注入拦截率从 `66.7%` 跌至 `33.3%`，Pass@1 下降 6.7 个百分点。
* **短句柄隔离（Context Opt）**：关闭句柄隔离后，长 UUID 直接暴露给模型导致引文可追溯率从 `100.0%` 跌至 `80.0%`，Pass@1 跌至 `66.7%`。

### 2. 多轮连续研究会话上下文工程基准（8 Turns，同 `session_id`，`max_context_tokens=12000`）

| Variant | Prompt Tokens | Completion Tokens | Total Tokens | Cache Hit |
| :--- | :---: | :---: | :---: | :---: |
| **`context_opt_on`**（句柄隔离 + 历史脱敏 + 滑动压缩） | **97,113** | 7,899 | **105,012** | 67.6% |
| `context_opt_off`（全部关闭） | 186,374 | 8,095 | 194,469 | 86.9% |
| **Savings (ON vs OFF)** | **-89,261 (-47.9%)** | — | **-89,457 (-46.0%)** | — |

在输出体量基本一致（`7,899` vs `8,095` completion tokens）的前提下，三层上下文工程在 8 轮连续追问中累计节省 **47.9% Prompt Tokens**（第 8 轮单轮输入从 `27,592` 压降至 `11,433`）。

### 3. 后端性能分析与 GraphRAG 多跳消融（`python -m veriloop.eval.perf_bench`）

#### (a) GraphRAG 多跳实体链召回消融（工业供应链 BOM 语料，6 道 2–3 跳上游→下游查询）

| Method | Recall@5 | MRR@5 | Avg Latency (ms) | Avg Graph Triples |
| :--- | :---: | :---: | :---: | :---: |
| BM25 Only | 0.00% | 0.0000 | 0.191 | 0.00 |
| **BM25 + GraphRAG (3-hop)** | **100.00%** | **0.3056** | **0.946** | **10.83** |

#### (b) Embedding 缓存加速比与熔断器（Circuit Breaker）降级耗时（模拟 35ms 上游 RTT）

| Benchmark | Baseline | Optimized | Improvement |
| :--- | :---: | :---: | :---: |
| **高频查询缓存（60 次）** | 41.93 ms / 23.85 QPS | **6.95 ms / 143.83 QPS**（83.3% 命中） | **6.03× 加速** |
| **持续 503 故障熔断（20 次）** | 40.96 ms（每次等待失败） | **6.13 ms**（17/20 快速短路，20/20 降级 BM25） | **-85.0% 延迟** |

#### (c) 异步任务队列（`AsyncJobQueue`）多并发扩展、幂等与容错（64 个 35ms I/O 任务）

| Concurrency | Total Time (ms) | Throughput (jobs/s) | Speedup vs C=1 | P50 (ms) | P95 (ms) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 2,709.49 | 23.62 | 1.00× | 1,373.93 | 2,574.80 |
| 4 | 706.08 | 90.64 | **3.84×** | 375.86 | 704.66 |
| 8 | 368.34 | 173.75 | **7.36×** | 189.77 | 366.64 |
| 16 | 204.95 | 312.27 | **13.22×** | 109.56 | 201.93 |

* **幂等去重**：30 次重复 `Idempotency-Key` 请求 **100.0% 去重**（仅落库 1 条任务）；
* **重试与死信隔离**：瞬时故障重试成功率 **100.0%（5/5）**，永久故障 **100% 转入 `DEAD_LETTER`**；
* **FastAPI 并发压测与限流**：200 并发请求吞吐 **196.17 req/s**、成功率与 `X-Request-ID` 透传覆盖率均 **100.0%**；滑动窗口限流（50/60s）在 80 突发请求下精确放行 50 / 拦截 30。

---

## 目录结构

```text
veriloop/
├── config/settings.py         # 全局配置、硅基流动异构模型路由表、7 个消融开关、Redis 配置
├── core/                      # types, llm, engine, router, verifier, graph_runtime (StateGraph)
├── context/                   # handles, token_estimator, compactor, history
├── rag/                       # ingestion (结构感知+PDF), graph (GraphRAG), retriever (BM25+Vec+Graph+RRF+Rerank+MMR)
├── infra/                     # cache (Redis/Memory+限流+熔断+Prometheus), jobs (异步队列), worker, storage_protocol
├── tools/                     # base, registry, rag_tools, data_tools (DuckDB), skill_loader
├── governance/                # policy, hitl (Hot→Suspended), guardrail (Fail-Closed + 间接注入清洗)
├── collaboration/             # artifacts (art://N), orchestrator (asyncio 事件驱动)
├── memory/manager.py          # Pending 确认制 + 拒绝抑制长期记忆
├── storage/db.py              # SQLite 异步持久化 (docs/chunks/turns/checkpoints/traces)
├── eval/                      # metrics, runner, multiturn_bench, perf_bench, dataset (语料 + benchmark.jsonl)
├── web/                       # FastAPI + SSE 后端（/api/metrics, /metrics, /api/jobs, /graph）与可视化控制台
├── app.py                     # 端到端集成门面 VeriLoopApp
└── main.py                    # CLI 交互、Web 启动与一键消融入口
```

更多架构权衡与核心工程设计细节，请参阅 [DESIGN.md](./DESIGN.md)。
