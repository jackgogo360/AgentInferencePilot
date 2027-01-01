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

- **v0.1**：任务轨迹 Schema、闭环 DAG 回放、CPU 离散仿真（Paged KV + 抢占）与基础调度策略对比。
- **v0.2**：对接真实 vLLM CPU，使用 `Qwen3-0.6B` 验证端到端多轮 Agent 推理链路。
- **v0.3**：AIMD 自适应准入控制、多租户 DRR 公平性、故障注入与 Session Re-homing。
- **v0.4**：多副本 GPU 压测、AgentX 轨迹回放与 Go (`llm-d-router` EPP) / Rust 数据面演进评估。

## 快速开始（开发环境）

```bash
uv sync
uv run pytest
uv run ruff check src tests
uv run mypy src
```
