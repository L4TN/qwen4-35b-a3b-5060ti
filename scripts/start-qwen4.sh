#!/usr/bin/env bash
# Start qwen4.service and wait until the OpenAI-compatible API answers.
# Loading ~30 GB of GGUF from a SATA SSD takes a few minutes on first start (page cache cold).
set -euo pipefail
Q4_HOME="${Q4_HOME:-$HOME/llm-qwen4}"
PORT="${Q4_PORT:-18080}"
LOG="$Q4_HOME/bel-server.log"
sudo systemctl restart qwen4.service
echo -n "waiting for http://127.0.0.1:$PORT/health "
for _ in $(seq 1 450); do
  if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null; then
    echo " OK"; curl -s "http://127.0.0.1:$PORT/v1/models" | head -c 400; echo
    exit 0
  fi
  systemctl is-active --quiet qwen4.service || { echo " FAILED"; tail -40 "$LOG"; exit 1; }
  echo -n "."; sleep 2
done
echo " TIMEOUT"; tail -40 "$LOG"; exit 1
