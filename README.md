# AgentInferencePilot

> **面向 Agentic Workloads 的任务感知型推理调度与资源治理平台**  
> *A task-aware inference scheduling platform for agentic workloads.*

AgentInferencePilot 旨在打通 Agent Runtime（如 Claude Code、MultiClaw、自定义多智能体框架）与 LLM Serving（如 vLLM）之间的信息壁垒，将调度粒度从**单次无状态请求**提升到 **Agent 会话与任务 DAG 级别**，在满足 SLO 的前提下降低 KV Cache 抖动（Thrashing）与抢占，提高资源利用率与任务端到端完成效率。

## 核心架构

```text
MultiClaw / Claude Code / Trace Replayer
                  │
       OpenAI-Compatible Ingress Proxy  (Data Plane)
                  │
       SchedulerDecisionService         (Control Plane)
        ├─ Trace Collector & Session Inferrer
        ├─ Task Graph (DAG) & Working-Set Estimator
        ├─ Cardea-style Admission Controller & Tenant DRR
        └─ Cache-Aware & Branch-Balanced Router
           ┌──────┴──────┐
       Sim / vLLM A   Sim / vLLM B
           └──────┬──────┘
        Metrics & Evaluator (Prometheus / Reports)
```

详细技术设计请参阅：[docs/architecture-v1.md](docs/architecture-v1.md)。

## 研发路线

- **v0.1（已完成）**：任务轨迹 Schema、闭环 DAG 回放、CPU 离散仿真（Paged KV + 抢占）与基础调度策略对比。
- **v0.2（已完成）**：对接真实 vLLM CPU，使用 `Qwen3-0.6B` 验证端到端多轮 Agent 推理链路与 `--tokenizer-model` 对齐分块。
- **v0.3（已完成）**：AIMD 自适应准入、多租户 DRR 公平性、精确 `KVBlockEvent` 同步、灰败慢节点熔断与半开探测、`DRAINING` 优雅摘流、DAG 级联取消及流式部分前缀恢复。
- **v0.4（控制面与仿真栈已就绪，多卡 GPU 实机待验证）**：
  - Wave-Based 动态工作集预测与在线 EWMA 校准、`SessionInferrer` 在线分支扇出 / P75 输出预测、`tool_queue_depth` 预卸载提示与动态递归树 API；
  - `AgentX` / OpenTelemetry 轨迹适配器、`TraceReplayer.run_n_lanes` 稳态多路复用与 `llm-d-inference-sim` 兼容本地集群脚本；
  - **Stage 4 分布式集群与分离调度能力**：
    - Prefill-Decode（P/D）分离路由与 KV 传输开销建模（`BackendPoolRole`、`CacheAwareRouter.select_pd_pair`、异构 `compute_scale` 感知）；
    - Kubernetes `EndpointSlice` 自动发现与优雅摘流对接（`K8sEndpointSliceDiscovery` 将 `terminating` 自动映射为 `DRAINING`、`GET /v1/aip/cluster`）；
    - 多副本控制面共享状态同步（`SharedStateStore` / 纯异步 RESP2 `RedisSharedStateStore`，跨 Proxy 共享 KV 预留配额、Session Pin 与 `KVBlockEvent`）；
    - `deploy/Dockerfile`、`deploy/docker-compose.yml`、Helm Chart（`deploy/helm/agent-inference-pilot`）及 `configs/benchmarks/gpu_cluster_suite.yaml`、`configs/benchmarks/pd_disagg_sim_suite.yaml`。

## 快速开始（开发环境）

```bash
uv sync --dev
uv run pytest -v
uv run ruff check src tests scripts
uv run mypy src

# 运行仿真对比、AgentX N-Lane 压测与 P/D 分离异构仿真套件
uv run python scripts/run_sim_suite.py --config configs/benchmarks/dag_vs_thunder_suite.yaml
uv run python scripts/run_sim_suite.py --config configs/benchmarks/agentx_scale_suite.yaml
uv run python scripts/run_sim_suite.py --config configs/benchmarks/chaos_failover_suite.yaml
uv run python scripts/run_sim_suite.py --config configs/benchmarks/pd_disagg_sim_suite.yaml
```
