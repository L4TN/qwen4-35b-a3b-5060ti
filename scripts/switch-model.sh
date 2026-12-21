#!/usr/bin/env bash
# Switch the GPU between LLM services that share port 18080 (one model fits in 16 GB at a time).
#   ./scripts/switch-model.sh qwen4            # stop the others, start qwen4 now
#   ./scripts/switch-model.sh muse --boot      # also make it the one that starts on boot
# Known services: qwen4.service (this repo), muse.service (muse-glimmer-5060ti).
set -euo pipefail
target="${1:?usage: switch-model.sh qwen4|muse [--boot]}"; boot="${2:-}"
all=(qwen4 muse)
systemctl cat "$target.service" >/dev/null 2>&1 || { echo "$target.service is not installed"; exit 1; }
for s in "${all[@]}"; do
  [ "$s" = "$target" ] && continue
  systemctl cat "$s.service" >/dev/null 2>&1 || continue
  sudo systemctl stop "$s.service" || true
  [ "$boot" = "--boot" ] && sudo systemctl disable "$s.service" >/dev/null 2>&1 || true
done
[ "$boot" = "--boot" ] && sudo systemctl enable "$target.service"
sudo systemctl restart "$target.service"
echo -n "waiting for $target on :18080 "
for _ in $(seq 1 450); do
  curl -sf http://127.0.0.1:18080/health >/dev/null && { echo " OK"; curl -s http://127.0.0.1:18080/v1/models | grep -o '"id":"[^"]*"' | head -1; exit 0; }
  systemctl is-active --quiet "$target.service" || { echo " FAILED (journalctl -u $target.service)"; exit 1; }
  echo -n "."; sleep 2
done
echo " TIMEOUT"; exit 1
