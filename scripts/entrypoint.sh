#!/bin/sh
# Starts local llama.cpp CUDA server (Qwen3-1.7B Q4_K_M), then the Tinyville web server.
# Tinyville starts immediately on PORT (default 8093) so /health responds while llama loads.
set -eu
export LLAMA_URL="${LLAMA_URL:-http://127.0.0.1:8092}"
LLAMA_PORT="${LLAMA_URL##*:}"
MODEL_PATH="${MODEL_PATH:-/app/models/llm/Qwen3-1.7B-Q4_K_M.gguf}"
LLAMA_PID=""
APP_PID=""
STOPPING=0

cleanup() {
  STOPPING=1
  [ -n "$APP_PID" ] && kill "$APP_PID" 2>/dev/null || true
  [ -n "$LLAMA_PID" ] && kill "$LLAMA_PID" 2>/dev/null || true
  [ -n "${CPU_LLAMA_PID:-}" ] && kill "$CPU_LLAMA_PID" 2>/dev/null || true
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

if [ "${START_LLAMA:-1}" = "1" ]; then
  EXTRA_ARGS=""
  [ -n "${LLAMA_NGL:-}" ] && EXTRA_ARGS="$EXTRA_ARGS -ngl ${LLAMA_NGL}"
  [ "${LLAMA_FLASH_ATTN:-1}" = "1" ] && EXTRA_ARGS="$EXTRA_ARGS -fa on"
  if [ "${LLAMA_FLASH_ATTN:-1}" = "1" ] && [ "${LLAMA_KV_Q8:-1}" = "1" ]; then
    EXTRA_ARGS="$EXTRA_ARGS -ctk q8_0 -ctv q8_0"
  fi
  [ -n "${LLAMA_PARALLEL:-2}" ] && EXTRA_ARGS="$EXTRA_ARGS -np ${LLAMA_PARALLEL:-2}"
  echo "Starting llama-server model=${MODEL_PATH} ctx=${LLM_CTX:-4096} threads=${LLAMA_THREADS:-4} extra=${EXTRA_ARGS}"
  # shellcheck disable=SC2086
  llama-server -m "$MODEL_PATH" --host "${LLAMA_HOST:-127.0.0.1}" --port "$LLAMA_PORT" \
    -c "${LLM_CTX:-4096}" -t "${LLAMA_THREADS:-4}" $EXTRA_ARGS --no-ui &
  LLAMA_PID=$!
fi

# Optional second llama-server on the CPU only (-ngl 0, 2 threads) for short jobs.
# Off by default (CPU_LLM=off). The model is not baked into the image: mount it and
# set CPU_LLM_MODEL_PATH, e.g. /app/models/cpu/Qwen3-0.6B-Q4_K_M.gguf
CPU_LLAMA_PID=""
case "$(echo "${CPU_LLM:-off}" | tr 'A-Z' 'a-z')" in
  1|on|true|yes)
    CPU_MODEL="${CPU_LLM_MODEL_PATH:-/app/models/cpu/Qwen3-0.6B-Q4_K_M.gguf}"
    if [ -f "$CPU_MODEL" ]; then
      echo "Starting CPU llama-server model=${CPU_MODEL} threads=${CPU_LLM_THREADS:-2}"
      llama-server -m "$CPU_MODEL" --host 127.0.0.1 --port "${CPU_LLM_PORT:-8094}" \
        -c "${CPU_LLM_CTX:-2048}" -t "${CPU_LLM_THREADS:-2}" -np 1 -ngl 0 --no-ui &
      CPU_LLAMA_PID=$!
      export CPU_LLM_URL="http://127.0.0.1:${CPU_LLM_PORT:-8094}"
    else
      echo "CPU_LLM requested but model not found at ${CPU_MODEL}; short jobs stay on the GPU model"
    fi
    ;;
esac

echo "Starting Tinyville server on port ${PORT:-8093}"
set +e
python3 /app/app/server.py &
APP_PID=$!
wait "$APP_PID"
app_status=$?
set -e
if [ "$STOPPING" -eq 0 ] && [ "$app_status" -ne 0 ]; then
  echo "ERROR Tinyville exited with status ${app_status}"
fi
exit "$app_status"
