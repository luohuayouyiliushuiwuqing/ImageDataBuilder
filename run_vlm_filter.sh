#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_DIR="${DATA_DIR:-$ROOT_DIR/data}"
OUTPUT_DIR="${OUTPUT_DIR:-$DATA_DIR/vlm_filtered}"
WORKERS="${WORKERS:-4}"
CONTEXT_SIZE="${CONTEXT_SIZE:-$((8192 * WORKERS))}"
SERVER_PORT="${SERVER_PORT:-8081}"
SERVER_URL="${SERVER_URL:-http://127.0.0.1:$SERVER_PORT}"
START_SERVER="${START_SERVER:-1}"

LLAMA_DIR="${LLAMA_DIR:-/code/llama.cpp}"
LLAMA_BIN_DIR="${LLAMA_BIN_DIR:-$LLAMA_DIR/llama-b12359}"
CUDA_LIB_DIR="${CUDA_LIB_DIR:-$LLAMA_DIR/cudart-llama-b12359-bin-ubuntu-cuda-12.8-x64}"
MODEL_PATH="${MODEL_PATH:-/data/llm/qwen3-vl-8b/Qwen3-VL-8B-Instruct-Q4_K_M.gguf}"
MMPROJ_PATH="${MMPROJ_PATH:-/data/llm/qwen3-vl-8b/mmproj-F16.gguf}"
LOG_FILE="${LOG_FILE:-$OUTPUT_DIR/llama-server.log}"

if [[ "${1:-}" == "--help" ]]; then
  cat <<EOF
用法: WORKERS=4 $0 [main.py filter 参数]

常用环境变量:
  DATA_DIR     输入数据目录，默认 $ROOT_DIR/data
  OUTPUT_DIR   过滤结果目录，默认 $DATA_DIR/vlm_filtered
  WORKERS      并发推理请求数，默认 4
  MODEL_PATH   VLM 主模型路径
  MMPROJ_PATH  视觉投影模型路径
  SERVER_URL   已有 llama-server 地址
  SERVER_PORT  自动启动服务使用的端口，默认 8081
  START_SERVER 服务未运行时是否自动启动，默认 1

示例:
  $0 --limit 20
  DATA_DIR=/path/to/data OUTPUT_DIR=/path/to/output $0
EOF
  exit 0
fi

for command_name in curl python3; do
  if ! command -v "$command_name" >/dev/null 2>&1; then
    echo "缺少命令: $command_name" >&2
    exit 1
  fi
done
mkdir -p "$OUTPUT_DIR"

server_pid=""
cleanup() {
  if [[ -n "$server_pid" ]] && kill -0 "$server_pid" 2>/dev/null; then
    echo "停止本次启动的 llama-server (pid=$server_pid)" >&2
    kill -TERM "$server_pid" 2>/dev/null || true
    for _ in $(seq 1 15); do
      kill -0 "$server_pid" 2>/dev/null || return 0
      sleep 1
    done
    kill -KILL "$server_pid" 2>/dev/null || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if curl -fsS --max-time 2 "$SERVER_URL/health" >/dev/null 2>&1; then
  echo "使用已运行的 llama-server: $SERVER_URL"
elif [[ "$START_SERVER" == "1" ]]; then
  for required_path in "$LLAMA_BIN_DIR/llama-server" "$CUDA_LIB_DIR" "$MODEL_PATH" "$MMPROJ_PATH"; do
    if [[ ! -e "$required_path" ]]; then
      echo "找不到 VLM 运行依赖: $required_path" >&2
      exit 1
    fi
  done
  export LD_LIBRARY_PATH="$LLAMA_BIN_DIR:$CUDA_LIB_DIR${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  echo "启动 Qwen3-VL-8B: context=$CONTEXT_SIZE parallel=$WORKERS"
  setsid nohup "$LLAMA_BIN_DIR/llama-server" \
    -m "$MODEL_PATH" \
    --mmproj "$MMPROJ_PATH" \
    --host 127.0.0.1 \
    --port "$SERVER_PORT" \
    -ngl 99 \
    -c "$CONTEXT_SIZE" \
    --parallel "$WORKERS" \
    --jinja \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    >"$LOG_FILE" 2>&1 </dev/null &
  server_pid=$!
  echo "等待模型加载，日志: $LOG_FILE"
  for _ in $(seq 1 120); do
    if curl -fsS --max-time 2 "$SERVER_URL/health" >/dev/null 2>&1; then
      break
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
      echo "llama-server 启动失败:" >&2
      tail -n 80 "$LOG_FILE" >&2
      exit 1
    fi
    sleep 2
  done
  if ! curl -fsS --max-time 2 "$SERVER_URL/health" >/dev/null 2>&1; then
    echo "等待 llama-server 超时，请检查 $LOG_FILE" >&2
    exit 1
  fi
else
  echo "llama-server 未运行，且 START_SERVER=$START_SERVER: $SERVER_URL" >&2
  exit 1
fi

cd "$ROOT_DIR"
python3 main.py filter \
  --data-dir "$DATA_DIR" \
  --output "$OUTPUT_DIR" \
  --server-url "$SERVER_URL" \
  --workers "$WORKERS" \
  "$@"
