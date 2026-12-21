#!/usr/bin/env bash
# Install qwen4.service (systemd) that runs scripts/qwen4-run.sh.
#   ./scripts/install-service.sh                       # install, no autostart
#   ./scripts/install-service.sh --enable              # install + start on boot (WSL2: when the distro boots)
#   ./scripts/install-service.sh --conflicts muse.service
#       --conflicts: another GPU service that must not run at the same time (systemd Conflicts=,
#       works both ways: starting either one stops the other).
set -euo pipefail
REPO="$(cd "$(dirname "$0")/.." && pwd)"
Q4_HOME="${Q4_HOME:-$HOME/llm-qwen4}"
ENABLE=0; CONFLICTS=""
while [ $# -gt 0 ]; do
  case "$1" in
    --enable) ENABLE=1 ;;
    --conflicts) CONFLICTS="$2"; shift ;;
    *) echo "unknown option $1"; exit 2 ;;
  esac; shift
done
[ "$(ps -p 1 -o comm=)" = "systemd" ] || { echo "systemd is not PID 1 (WSL2: set [boot] systemd=true in /etc/wsl.conf)"; exit 1; }
mkdir -p "$Q4_HOME"

sudo tee /etc/systemd/system/qwen4.service >/dev/null <<EOF
[Unit]
Description=Qwen4-35B-A3B (Betelgeuse, DFlash2 + BasinKV) on 127.0.0.1
After=docker.service network-online.target
Requires=docker.service
${CONFLICTS:+Conflicts=$CONFLICTS}

[Service]
Type=simple
User=$USER
Environment=Q4_HOME=$Q4_HOME
ExecStart=$REPO/scripts/qwen4-run.sh
ExecStop=/usr/bin/docker stop -t 20 qwen4
StandardOutput=append:$Q4_HOME/bel-server.log
StandardError=append:$Q4_HOME/bel-server.log
Restart=on-failure
RestartSec=15
TimeoutStopSec=40

[Install]
WantedBy=multi-user.target
EOF
chmod +x "$REPO"/scripts/*.sh
sudo systemctl daemon-reload
if [ "$ENABLE" = 1 ]; then sudo systemctl enable qwen4.service; else sudo systemctl disable qwen4.service >/dev/null 2>&1 || true; fi
echo "qwen4.service installed (enabled=$(systemctl is-enabled qwen4.service 2>/dev/null))${CONFLICTS:+, conflicts with $CONFLICTS}"
