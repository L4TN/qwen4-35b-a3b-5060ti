#!/usr/bin/env bash
# Stop qwen4.service (the container is removed automatically).
set -uo pipefail
sudo systemctl stop qwen4.service && echo "qwen4 stopped"
