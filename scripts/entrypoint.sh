#!/bin/sh
# Starts local llama.cpp CUDA server (Qwen3 Q4_K_M, 1.7B or 4B), then the Tinyville web server.
# Tinyville starts immediately on PORT (default 8093) so /health responds while llama loads.
set -eu
export LLAMA_URL="${LLAMA_URL:-http://127.0.0.1:8092}"
LLAMA_PORT="${LLAMA_URL##*:}"
# LLM_MODEL selects the language model: "1.7b" (default) or "4b".
# An explicit MODEL_PATH still wins, for a model stored somewhere else.
LLM_MODEL="${LLM_MODEL:-1.7b}"
case "$(echo "$LLM_MODEL" | tr 'A-Z' 'a-z')" in
  4b|qwen3-4b|qwen3-4b-q4_k_m)
    MODEL_FILE="Qwen3-4B-Q4_K_M.gguf"; MODEL_LABEL="Qwen3-4B-Q4_K_M"; MODEL_TIMEOUT=120 ;;
  1.7b|qwen3-1.7b|qwen3-1.7b-q4_k_m)
    MODEL_FILE="Qwen3-1.7B-Q4_K_M.gguf"; MODEL_LABEL="Qwen3-1.7B-Q4_K_M"; MODEL_TIMEOUT=45 ;;
  *)
    echo "ERROR unknown LLM_MODEL=${LLM_MODEL}; use 1.7b or 4b" >&2; exit 1 ;;
esac
if [ -z "${MODEL_PATH:-}" ]; then
  MODEL_PATH="/app/models/llm/${MODEL_FILE}"
fi
export LLM_MODEL_NAME="${LLM_MODEL_NAME:-$MODEL_LABEL}"
# The 4B generates more slowly, so give each call longer before the HTTP timeout.
export LLM_TIMEOUT_S="${LLM_TIMEOUT_S:-$MODEL_TIMEOUT}"
if [ "${START_LLAMA:-1}" = "1" ] && [ ! -f "$MODEL_PATH" ]; then
  echo "ERROR model file not found: $MODEL_PATH" >&2; exit 1
fi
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
