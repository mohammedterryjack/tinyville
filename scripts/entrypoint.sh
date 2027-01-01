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
  # llama.cpp keeps finished prompts in a host-RAM cache (default 8192 MiB).
  # That cache grows with every distinct prompt and OOM-killed the 6 GiB Jetson
  # container. Disable it; slot KV cache still reuses the current prompt.
  EXTRA_ARGS="$EXTRA_ARGS --cache-ram ${LLAMA_CACHE_RAM:-0}"
  echo "Starting llama-server model=${MODEL_PATH} ctx=${LLM_CTX:-4096} threads=${LLAMA_THREADS:-4} extra=${EXTRA_ARGS}"
  # shellcheck disable=SC2086
  llama-server -m "$MODEL_PATH" --host "${LLAMA_HOST:-127.0.0.1}" --port "$LLAMA_PORT" \
    -c "${LLM_CTX:-4096}" -t "${LLAMA_THREADS:-4}" $EXTRA_ARGS --no-ui &
  LLAMA_PID=$!
fi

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
