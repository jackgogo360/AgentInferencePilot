from prometheus_client import Counter, Gauge, Histogram

REQUESTS_TOTAL = Counter(
    "aip_requests_total",
    "Total inference requests handled by AgentInferencePilot.",
    labelnames=("policy", "tenant_id", "outcome"),
)

ADMISSIONS_TOTAL = Counter(
    "aip_admissions_total",
    "Admission decisions by outcome and reason.",
    labelnames=("tenant_id", "decision", "reason"),
)

SCHEDULER_OVERHEAD_MS = Histogram(
    "aip_scheduler_overhead_ms",
    "Pure control-plane scheduling decision latency excluding queue wait.",
    labelnames=("policy",),
    buckets=(0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0),
)

REQUEST_TTFT_MS = Histogram(
    "aip_request_ttft_ms",
    "End-to-end time-to-first-token including admission queue wait.",
    labelnames=("policy", "tenant_id"),
    buckets=(10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0, 15000.0),
)

REQUEST_TPOT_MS = Histogram(
    "aip_request_tpot_ms",
    "Time per output token in milliseconds.",
    labelnames=("policy", "tenant_id"),
    buckets=(2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 150.0, 300.0),
)

KV_CACHE_HIT_RATIO = Histogram(
    "aip_kv_cache_hit_ratio",
    "Per-request matched KV prefix ratio.",
    labelnames=("policy",),
    buckets=(0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0),
)

BACKEND_KV_USAGE_RATIO = Gauge(
    "aip_backend_kv_usage_ratio",
    "Current KV block utilization ratio per backend replica.",
    labelnames=("backend_id",),
)

BACKEND_PREEMPTIONS_TOTAL = Gauge(
    "aip_backend_preemptions_total",
    "Cumulative preemption count reported by backend replica.",
    labelnames=("backend_id",),
)

BACKEND_PREFIX_CACHE_HITS_TOTAL = Gauge(
    "aip_backend_prefix_cache_hits_total",
    "Cumulative prefix cache token hits reported by backend replica.",
    labelnames=("backend_id",),
)

BACKEND_PREFIX_CACHE_QUERIES_TOTAL = Gauge(
    "aip_backend_prefix_cache_queries_total",
    "Cumulative prefix cache token queries reported by backend replica.",
    labelnames=("backend_id",),
)

ADMISSION_WATERMARK_ALPHA = Gauge(
    "aip_admission_watermark_alpha",
    "Current dynamic AIMD KV cache budget watermark factor.",
)

TASK_E2E_MS = Histogram(
    "aip_task_e2e_ms",
    "End-to-end completion time for an entire agentic task DAG.",
    labelnames=("policy", "tenant_id", "slo_met"),
    buckets=(100.0, 500.0, 1000.0, 2500.0, 5000.0, 10000.0, 20000.0, 45000.0, 90000.0),
)
