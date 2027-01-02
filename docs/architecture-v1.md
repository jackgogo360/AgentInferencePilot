# AgentInferencePilot 架构与技术方案设计 (v1.1 — DAG-Aware Focus)

> **定位**：面向 Agentic Workloads 的 **DAG 感知型推理调度与资源治理平台**（A DAG-aware inference scheduling and resource governance platform for agentic workloads）。

---

## 1. 背景、核心痛点与差异化定位

### 1.1 为什么“仅做会话级 KV 准入与缓存路由”还不够

传统 LLM Serving 以单次无状态 HTTP 请求为调度单位，而近期业界（如 **NVIDIA Dynamo**、**llm-d** 与 **[ThunderAgent (`llm-d-router#3076`)](https://github.com/llm-d/llm-d-router/pull/3076)**）已经推进到了**会话（Session）级 KV 准入与严格源节点亲和**：
- 例如 `llm-d` 主干已合并的 `thunder-agent` 插件，维护单会话 working set、`admitted > paused > new` 准入优先级、固定 `idleGracePeriod`（默认 `30s`）与单 Pod 粘性路由（Strict Origin Affinity）。

但在真实多智能体与复杂工作流（`Planner -> 并行 Workers -> Aggregator`、树状分支探索、异构工具调用）中，**仅停留在 Session 级粒度仍存在四个显著盲区**：

1. **无任务 DAG 扇出峰值预测**：Session 准入仅按“当前已观察到的上下文大小”记账，当多个 `Planner` 同时被放行后，其各自扇出的 4–8 个并行 `Worker` 和最终 `Aggregator` 会在数百毫秒后集中爆发，仍会击穿静态配额并诱发 KV Thrashing。
2. **严格单 Pod 粘性制造扇出热点**：将同一 `task_id` 的所有并行分支死锁在同一个副本上，会导致该副本出现算力与 KV 双重拥塞，而其他副本闲置；但盲目轮询又会彻底丧失前缀复用。
3. **无汇合屏障（Barrier）与拖尾（Straggler）感知**：在 Fan-In 汇合点，若 3 个快速 Worker 已完成、正占用 KV 缓存等待第 4 个慢 Worker（Straggler）以解锁 `Aggregator`，普通 FCFS 或仅按 `admitted > new` 调度不会优先加速这个零松弛度的关键路径节点，导致端到端任务 JCT 与 KV 驻留成本（KV-Block-Seconds）成倍拉长。
4. **盲目固定租约无法利用工具等待窗口**：不同工具延迟差异巨大（读文件 `50ms` vs 跑测试/沙箱 `5–15s`）。固定 `30s` 宽限期既可能让长工具等待期白白锁死短任务准入，又可能在未预留的情况下造成频繁 pause/重算。

### 1.2 核心设计原则与差异化创新

因此，**AgentInferencePilot 不重复造轮子（不重造另一个单会话 ThunderAgent）**，而是**以 KV 感知路由与准入为底座，将核心创新聚焦于 DAG-Aware Inference Scheduling**：

- **DAG 拓扑与工作集前瞻**：识别 `planner / worker / aggregator` 与上下游依赖，预估扇出/扇入阶段共享前缀去重后的真实工作集。
- **屏障与拖尾加速（Barrier & Straggler-Aware Micro-Dispatch）**：在控制面与引擎之间维护轻量 **Per-Backend Priority Micro-Dispatch Queue**（不修改 vLLM 内核），优先调度能立即解锁 Fan-In 汇合屏障的拖尾 Worker 与收尾 Aggregator，缩短关键路径并加速释放整组任务 KV。
- **工具等待感知弹性租约与回填（Tool-Wait-Aware Lease & Backfill）**：利用预测或显式声明的 `expected_tool_wait_ms`，在任务进入长外部工具等待时动态释放非活跃算力窗口，允许短 SLO 任务安全回填（Backfill）。
- **异构分支均衡放置（Heterogeneous Branch Placement）**：结合预期长度/等待时间与副本实时投影 KV 负载，在共享前缀收益与防止单点 Compute/KV 过载间动态权衡。
- **显式白盒优先 + 黑盒降级兼容**：支持可控 Harness / `AgentX` 显式透传 DAG 元数据；对未修改客户端（如黑盒 `Claude Code`）保留基于 `xxhash` LCP 的 [`SessionInferrer`](../src/aip/collector/trace_collector.py) 隐式推断能力。

---

## 2. 语言选型与业界技术栈对标

结合对业界同赛道开源仓库的代码构成调研，当前主流选型收敛为三大流派：

| 代表项目 | 语言构成 | 架构流派与定位 |
| :--- | :--- | :--- |
| **ThunderAgent (论文原型)** / **Cardea** | **Python** | **研究与算法验证流派**：快速验证 Program/Task-Aware 调度、Admission Gate 与负载回放收益。 |
| **NVIDIA Dynamo** / **vLLM Router** / **SGLang `sgl-router`** / **AgentX** | **Rust + Python** | **高性能数据面流派**：Rust 实现数据面 HTTP 代理、Tokenizer、前缀树路由和发压核心；Python 负责策略扩展、CLI 与引擎胶水。 |
| **llm-d (`llm-d-router` 含 PR #3076)** / **AIBrix** / **vLLM Semantic Router** | **Go + Python** | **云原生 K8s 网关流派**：基于 Kubernetes Gateway API + Envoy `ext_proc`，EPP 控制面插件全栈 Go，ML 侧与评测用 Python。 |

**AgentInferencePilot 选型结论（Python-First，控制/数据面严格解耦）**：
1. **v0.1 – v0.3 采用纯 Python 3.12（FastAPI + asyncio）**：聚焦验证 DAG-Aware 调度算法、仿真对比与真实 vLLM 链路闭环。实测纯 Python 控制面调度 P99 开销仅 **0.4–0.9 ms**，不构成推理链路瓶颈。
2. **控制决策面与数据面解耦**：通过 [`SchedulerDecisionService`](../src/aip/interfaces.py) 协议将元数据调度决策与 HTTP/SSE 转发解耦。v0.4+ 若接入 K8s/`llm-d` 生态可将 DAG 策略移植为 Go EPP 插件，若打造独立超低延迟网关可将代理/前缀树下沉为 Rust。
3. **低开销工程约束**：统一使用 `orjson`、`xxhash64` 链式分块哈希、避免大 Prompt 深拷贝，并以 `aip_scheduler_overhead_ms` 持续度量控制面开销。

---

## 3. 总体系统架构

```mermaid
flowchart TB
    subgraph Agents["Agent Runtime Layer"]
        A1["MultiClaw / Claude Code"]
        A2["Custom DAG Agent Harness"]
        A3["Trace Replayer (DES / AgentX)"]
    end

    subgraph DataPlane["Data Plane (FastAPI / httpx Streaming)"]
        Proxy["OpenAI-Compatible Ingress Proxy"]
        Fault["Fault & Chaos Injector (v0.3)"]
    end

    subgraph ControlPlane["Control & Scheduling Plane (SchedulerDecisionService)"]
        Collector["Trace Collector & Session Inferrer"]
        DAG["DAG Tracker (Critical Path, Barrier & Working-Set)"]
        Admission["Admission Gate (AIMD KV Budget + Tool-Wait Backfill + DRR)"]
        Router["Cache & Branch-Balanced Router"]
        Dispatch["Per-Backend Micro-Dispatch Queue (Straggler & Aggregator Priority)"]
    end

    subgraph Engines["Execution Backends (InferenceBackend)"]
        Sim["DesSimBackend (Paged KV + Preemption + VirtualClock)"]
        VLLM["HttpOpenAIBackend (vLLM CPU/GPU & llm-d-inference-sim)"]
    end

    subgraph EvalPlane["Observability & Benchmark Plane"]
        Prom["Prometheus Metrics"]
        Eval["Evaluator & Multi-Seed Report Builder"]
    end

    A1 --> Proxy
    A2 --> Proxy
    A3 --> Proxy
    Proxy --> Collector --> DAG --> Admission --> Router --> Dispatch
    Dispatch --> Fault --> Sim
    Fault --> VLLM
    Sim -. "/metrics" .-> Admission
    VLLM -. "/metrics" .-> Admission
    Sim -.-> Dispatch
    VLLM -.-> Dispatch
    Collector --> Eval
    Prom --> Eval
```

---

## 4. 核心 DAG-Aware 调度算法设计

请求经过 **四阶段决策流水线**：
`1. DAG Working-Set Tracking` → `2. Elastic Admission & Tool-Wait Backfill` → `3. Cache & Branch-Balanced Routing` → `4. Per-Backend Critical-Path Micro-Dispatch`

### 4.1 DAG 工作集与关键路径追踪（`DAGTracker`）
- 维护任务状态机 `PENDING_ADMISSION -> READY -> RUNNING_LLM -> WAITING_TOOL -> COMPLETED | REJECTED | FAILED`。
- **共享前缀去重估算**：并发 `Worker` 共享 `Planner` 前缀，仅按唯一落点副本数计入共享前缀块，加上各分支增量块，避免把 $N$ 个并行 Worker 的共享底座重复乘以 $N$ 倍导致过度限流。
- **屏障进度（Barrier Progress）**：记录每个任务已知并行分支数 `total_siblings` 与已完成数 `completed_siblings`。当部分兄弟分支已完成、剩余分支仍在运行或等待时，自动计算 `barrier_pressure = completed_siblings / total_siblings` 与兄弟在屏障处的累积等待时间。

### 4.2 工具等待弹性准入与短任务回填（`TaskAwareAdmissionController`）
1. **Task-In-Flight 闸门与 Continuation 直通**：已获准入任务的后续节点（`worker` / `aggregator`）免除新任务排队阻塞，防止半途被饿死造成缓存失效。
2. **增量抢占驱动的 AIMD 水位控制**：监控相邻采样周期的 `delta(preemption_count_total)` 与 `kv_usage_ratio`；发现新抢占立即乘法降压（`alpha *= 0.92`），连续低水位平滑恢复（`+0.03`）。
3. **Tool-Wait-Aware 弹性窗口与回填（Backfill）**：
   - 当在途任务全部进入 `WAITING_TOOL` 且剩余预期工具等待时间 `tool_remaining_ms` 较长时，其非活跃工作集不锁死计算与空余 KV 窗口：允许预计执行时间 $\hat{T}_{\text{exec}} \le 0.7 \cdot \text{min\_tool\_wait}$ 的短交互任务**安全回填**，避免算力空转。
   - **SLO 不可达快速拒绝（可配模式）**：在 `strict_slo` 下，若预计执行时间已无法满足 `task_deadline_ts_ms`，直接快速拒绝（`429` + `X-AIP-Reject-Reason: slo_infeasible`）。

### 4.3 缓存感知与异构分支路由（`CacheAwareRouter`）
- **投影 KV 拥塞前瞻**：代价函数结合未命中 Prefill Token、当前活跃 Decode Token、本地在途计数 `_backend_inflight`（消除 `/metrics` 采样窗口惊群），以及加入本请求后的**投影 KV 使用率** $\text{projected\_kv} = \frac{U_b + \Delta B_r}{C_b}$，避免大 Prompt `Aggregator` 把半满副本压爆抢占。
- **扇出防热点与异构分流**：同任务并行分支超过 `fanout_cap_per_backend` 或命中高水位时触发可控溢出（Spillover），防止单节点 Compute/KV 过载拖慢汇合屏障。

### 4.4 后端微调度优先级队列（`BackendDispatchGate`）
- 在不改动 vLLM 引擎源码的前提下，为每个后端副本维护轻量的 AIP 侧并发上限 `max_backend_inflight` 与**优先级派发队列**：
  $$\text{DispatchScore}(r) = w_{\text{agg}} \cdot \mathbb{I}[\text{Aggregator}] + w_{\text{barrier}} \cdot \text{BarrierPressure}(r) + w_{\text{slack}} \cdot \frac{1}{\max(50, \text{Slack}(r))} + w_{\text{wait}} \cdot \text{WaitAge}(r)$$
- **效果**：当集群出现并发排队时，**收尾 Aggregator**、**阻塞 Fan-In 屏障的 Straggler Worker** 以及**即将触达任务 SLO 的节点**优先进入引擎执行，快速完成任务并整批释放 KV Cache，而不是被后到的新任务 `Planner` 按 FCFS 堵在引擎队列后方。

---

## 5. 统一对比基线与基准评估体系

### 5.1 五大对比策略矩阵

| 策略标识 | 准入控制 | 路由策略 | 后端派发队列 | 对标定位 |
| :--- | :--- | :--- | :--- | :--- |
| `round_robin` | 无 | 无状态轮询 | FCFS | 传统 L7 网关基线 |
| `shortest_queue` | 无 | 最短队列 | FCFS | 负载均衡网关基线 |
| `cache_aware_only` | 无 | 前缀感知路由 | FCFS | 类似 Dynamo KV Router（无准入控制） |
| `thunder_agent_session` | Session Working Set + 固定 Grace + `admitted > paused > new` | 严格单 Pod Origin Affinity | FCFS | 复现 `llm-d/llm-d-router#3076` 主干方案 |
| `task_aware_full` | DAG Working Set + AIMD 水位 + Tool-Wait Backfill + DRR | 前缀感知 + 投影 KV + 扇出均衡 | Critical-Path & Barrier Priority | **AgentInferencePilot DAG-Aware 完整方案** |

### 5.2 标准测试工作负载（CPU 仿真与真实引擎）
- **Workload A (`react_coding`)**：长上下文多轮 ReAct 编码 Agent。
- **Workload B (`multi_agent_fanout`)**：突发 `Planner -> Workers -> Aggregator` 扇出/扇入风暴。
- **Workload C (`mixed_multitenant`)**：交互式高优租户 vs 批量多智能体租户干扰负载。
- **Workload D (`asymmetric_dag_toolwait`)**：**非对称分支 + 异构工具等待 + 短任务混跑**（专门检验 `DAG-Aware` 在拖尾加速、多分支均衡与长工具等待回填上相对 `thunder_agent_session` 的代差优势）。

---

## 6. 研发路线图与验收进展

- **v0.1（已完成）**：Python 3.12 基础骨架、`VirtualClock`、`DesSimBackend`（Paged KV + 抢占重算）、`TraceReplayer`、多策略对比实验闭环。
- **v0.2（已完成）**：升级 `HttpOpenAIBackend` 与 OpenAI 代理（透传 `tool_calls`、`stream_options` 与 `--tokenizer-model` HF Tokenizer 分块对齐）、对接真实双副本 `vLLM 0.36.0+cpu`（`Qwen/Qwen3-0.6B`），端到端任务 100% 跑通。
- **v0.3（已完成）**：
  - 落地 **`thunder_agent_session`** 对照基线与 **DAG-Aware 核心调度**（`BackendDispatchGate` 屏障/拖尾加速、Tool-Wait 弹性租约与回填、多租户 DRR 与 KV 配额上限）；
  - 落地故障注入中间件与韧性机制：**精确 KV Block 事件同步**（`BlockStored` / `BlockEvicted` + Webhook `/v1/aip/kv-events`）、**Gray-Failure 慢节点熔断与指数退避半开恢复**、**`DRAINING` 优雅摘流**（`/v1/aip/backends/{id}/drain`）、**DAG 级联取消**与可选 SSE 部分前缀恢复。
- **v0.4（仿真/控制面能力已完成，多卡 GPU 待实测）**：
  - **Wave-Based 工作集与在线拓扑学习**：`PLANNER` 采用 Wave-1 活跃窗口 + 在线 EWMA 峰值校准；`SessionInferrer` 在线学习 `(tenant_id, sys_prefix_hash)` 的 P75 输出长度与突发分支扇出；支持流式 Decode KV 增量更新、`POST /v1/aip/tasks/{task_id}/topology` 动态扩树与 `tool_queue_depth` 预卸载提示。
  - **AgentX / OTel 轨迹与 N-Lane 稳态回放**：新增 `load_agentx_traces`、`load_otel_agent_traces`、`TraceReplayer.run_n_lanes` 及 `scripts/run_sim_cluster.py`（兼容 `llm-d-inference-sim` HTTP/Prometheus 接口）。
  - **近期可复现仿真基准对比结果**（5 种子均值 / 12-Lane 稳态压测）：
    - `dag_vs_thunder_suite`（`multi_agent_fanout`）：`task_aware_full` 实现 **100.0% SLO Goodput**、**50.1% KV 命中率**、**2376.9 ms TTFT P95**（较 `thunder_agent_session` 的 `4091.5 ms` 降低 **41.9%**）及 **8981.2 ms Task JCT P95**（对比 `14016.0 ms`）。
    - `dag_vs_thunder_suite`（`asymmetric_dag_toolwait`）：`task_aware_full` 实现 **82.3% SLO Goodput**（超越 `thunder_agent_session` 的 `53.1%` **+29.2 个百分点**）与 **2848.1 ms TTFT P95**（对比 `7019.8 ms`）。
    - `agentx_scale_suite`（4 副本 12-Lane N-Lane 稳态回收）：`task_aware_full` 在两类工作负载均达到 **100.0% SLO Goodput**，抢占总数显著低于对照策略（`multi_agent_fanout` 81.0 vs ThunderAgent 157.0 / CacheAwareOnly 154.0；`asymmetric_dag_toolwait` 21.5 最低）。
    - `chaos_failover_suite`（宕机窗口与抖动注入）：`task_aware_full` 在 `asymmetric_dag_toolwait` 取得 **60.3% Goodput**（`thunder_agent_session` 38.5%）与最少抢占 **19.7**；`mixed_multitenant` 取得 **100.0% Goodput** 与 **1.000** Jain 公平性。
  - **Stage 4 分布式扩展与生产部署能力（代码已完成，多卡 GPU 实机待验证）**：
    - **P/D 分离与异构算力路由**：扩展 [`BackendSnapshot`](../src/aip/models/domain.py)（`pool_role` / `compute_scale`）、[`DispatchLease`](../src/aip/models/domain.py)（`prefill_backend_id` / `estimated_kv_transfer_ms`）、[`CacheAwareRouter.select_pd_pair`](../src/aip/router/policies.py)（动态权衡本地 Colocated 执行与 `Prefill -> KV 传输 -> Decode` 总代价）以及 [`DesSimBackend.receive_transferred_kv`](../src/aip/backends/des_sim.py) / Proxy 级分阶段转发，并新增 `configs/benchmarks/pd_disagg_sim_suite.yaml` 与 `configs/benchmarks/gpu_cluster_suite.yaml`。
    - **Kubernetes EndpointSlice 自动发现**：实现 [`K8sEndpointSliceDiscovery`](../src/aip/discovery/k8s.py) 与 [`PilotSchedulerService.reconcile_endpoints`](../src/aip/scheduler.py)，支持基于 Pod Annotation（`aip.io/pool-role`、`aip.io/compute-scale`）与 `conditions.terminating -> BackendHealth.DRAINING` 的自动拓扑扩缩与摘流，并提供 `GET /v1/aip/cluster` 运行时视图。
    - **多副本共享状态同步**：实现 [`SharedStateStore`](../src/aip/discovery/state_store.py) 协议、`InMemorySharedStateStore` 与零第三方依赖的纯异步 RESP2 [`RedisSharedStateStore`](../src/aip/discovery/state_store.py)，跨多个 Proxy 副本同步在途 KV 预留（防止高并发双花超售）、Session 粘性与增量 `KVBlockEvent`。
    - **云原生交付清单**：提供 `deploy/Dockerfile`、`deploy/docker-compose.yml`（双 Proxy HA + Redis + Prometheus）及 Helm Chart（`deploy/helm/agent-inference-pilot/`）。
