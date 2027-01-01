#!/usr/bin/env bash
set -euo pipefail

VLLM_VENV="${VLLM_VENV:-${HOME}/.venv-vllm}"
MODEL="${MODEL:-Qwen/Qwen3-0.6B}"
REPLICAS="${REPLICAS:-2}"
BASE_PORT="${BASE_PORT:-8101}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-2048}"
KV_CACHE_SPACE_GB="${KV_CACHE_SPACE_GB:-1}"
BLOCK_SIZE="${BLOCK_SIZE:-32}"
DTYPE="${DTYPE:-float32}"

if [[ ! -x "${VLLM_VENV}/bin/vllm" ]]; then
  echo "ERROR: vLLM not found at ${VLLM_VENV}/bin/vllm" >&2
  echo "Install official CPU wheel (Ubuntu 24.04 x86_64):" >&2
  echo "  uv venv ${VLLM_VENV} --python 3.12" >&2
  echo "  uv pip install --python ${VLLM_VENV}/bin/python https://github.com/vllm-project/vllm/releases/download/v0.36.0/vllm-0.36.0%2Bcpu-cp311-abi3-manylinux_2_39_x86_64.whl --torch-backend cpu --index-strategy unsafe-best-match" >&2
  exit 1
fi

IOMP_SO=$(find "${VLLM_VENV}" -name "libiomp5.so" 2>/dev/null | head -n 1 || true)
if [[ -n "${IOMP_SO}" ]]; then
  export LD_PRELOAD="${IOMP_SO}${LD_PRELOAD:+:${LD_PRELOAD}}"
fi

export VLLM_CPU_KVCACHE_SPACE="${KV_CACHE_SPACE_GB}"
export VLLM_CPU_OMP_THREADS_BIND="${VLLM_CPU_OMP_THREADS_BIND:-nobind}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"

PIDS=()
cleanup() {
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
}
trap cleanup EXIT INT TERM

for ((i = 0; i < REPLICAS; i++)); do
  PORT=$((BASE_PORT + i))
  LOG_FILE="/tmp/vllm_cpu_${PORT}.log"
  echo "Starting vLLM CPU replica ${i} (${MODEL}) on port ${PORT} -> ${LOG_FILE}"
  "${VLLM_VENV}/bin/vllm" serve "${MODEL}" \
    --host 127.0.0.1 \
    --port "${PORT}" \
    --dtype "${DTYPE}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --enforce-eager \
    --enable-prefix-caching \
    --block-size "${BLOCK_SIZE}" \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    >"${LOG_FILE}" 2>&1 &
  PIDS+=("$!")
  sleep 2
done

echo "Waiting for replicas to become healthy..."
for ((i = 0; i < REPLICAS; i++)); do
  PORT=$((BASE_PORT + i))
  for _ in $(seq 1 180); do
    if curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      echo "Replica ${i} on port ${PORT} is READY."
      break
    fi
    sleep 1
  done
done

echo "All ${REPLICAS} vLLM CPU replicas running. Press Ctrl+C to stop."
wait
