#!/usr/bin/env bash
# One-time host setup for Ubuntu 24.04 (WSL2 or native): Docker Engine + NVIDIA Container Toolkit.
# WSL2: do NOT install a Linux NVIDIA driver; WSL2 uses the Windows driver. No CUDA toolkit needed on the host
# (it lives in the build image).
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
sudo apt-get install -y -qq ca-certificates curl gnupg git python3-venv

sudo install -m 0755 -d /etc/apt/keyrings
sudo curl -fsSL https://download.docker.com/linux/ubuntu/gpg -o /etc/apt/keyrings/docker.asc
sudo chmod a+r /etc/apt/keyrings/docker.asc
. /etc/os-release
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.asc] https://download.docker.com/linux/ubuntu ${UBUNTU_CODENAME} stable" \
  | sudo tee /etc/apt/sources.list.d/docker.list >/dev/null

curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null

sudo apt-get update -qq
sudo apt-get install -y -qq docker-ce docker-ce-cli containerd.io docker-buildx-plugin nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo usermod -aG docker "$USER"
sudo systemctl enable --now docker
sudo systemctl restart docker
sudo docker run --rm --gpus all nvidia/cuda:13.3.1-base-ubuntu24.04 \
  nvidia-smi --query-gpu=name,compute_cap,driver_version,memory.free --format=csv
echo "OK. Open a new shell (docker group) before running the other scripts."
