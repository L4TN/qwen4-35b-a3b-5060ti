#!/usr/bin/env bash
# Runs Basalt for Qwen4-35B-A3B in the foreground inside Docker. Called by scripts/qwen4-run.sh when
# Q4_ENGINE=basalt (the default), which has already read qwen4.env.
# Writes $Q4_HOME/basalt/basalt_config.json from the Q4_* settings on every start, checks it, then serves it.
set -euo pipefail
Q4_HOME="${Q4_HOME:-$HOME/llm-qwen4}"
Q4_MODELS="${Q4_MODELS:-$Q4_HOME/models}"
export Q4_HOST="${Q4_HOST:-127.0.0.1}"               # 127.0.0.1 = this PC only; 0.0.0.0 = also the local network
export Q4_PORT="${Q4_PORT:-18080}"
export Q4_ALIAS="${Q4_ALIAS:-Qwen4-35B-A3B}"
export Q4_CTX="${Q4_CTX:-262144}"
export Q4_KV="${Q4_KV:-int8}"                         # int8 | nvfp4 (smaller, lossy) | fp16
export Q4_SPEC="${Q4_SPEC:-}"                         # empty = Basalt's default (8); 32 helps only very repetitive text
export Q4_ADAPT_EVERY="${Q4_ADAPT_EVERY:-}"           # empty = Basalt's default (1); 8 = fewer expert swaps over PCIe
export Q4_VRAM_RESERVE="${Q4_VRAM_RESERVE:-700}"      # MiB left free; 1024 if the Windows desktop stutters
export Q4_CKPT_POOL="${Q4_CKPT_POOL:-1024}"           # MiB of page-locked RAM for prefix checkpoints (Basalt's default is 4096)
export Q4_PLE_IO="${Q4_PLE_IO:-direct}"               # direct = n-gram table read from the SSD; ram = 10.7 GiB of RAM
export Q4_VISION="${Q4_VISION:-off}"                  # off | dynamic
export Q4_REASONING_EFFORT="${Q4_REASONING_EFFORT:-xhigh}"
export Q4_TEMP="${Q4_TEMP:-1.0}" Q4_TOP_P="${Q4_TOP_P:-0.95}" Q4_TOP_K="${Q4_TOP_K:-20}" Q4_MIN_P="${Q4_MIN_P:-0}"
Q4_BASALT_IMAGE="${Q4_BASALT_IMAGE:-basalt:0.11.0}"   # docker/basalt/Dockerfile
Q4_PACK="${Q4_PACK:-auto}"                            # auto | nvfp4 | stq3 | file name under $Q4_MODELS/basalt

NVFP4=Qwen4-35B-A3B-NVFP4.basalt
STQ3=Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt
packs="$Q4_MODELS/basalt"
ram_gb=$(awk '/^MemTotal/ {printf "%d", $2 / 1000000}' /proc/meminfo)

if [ "$Q4_PACK" = auto ]; then
  # NVFP4 keeps ~7-10 GiB of experts in RAM; STQ 3.0 almost none. Under WSL2 this is the VM's RAM, not the PC's.
  if [ "$ram_gb" -ge 22 ] && [ -f "$packs/$NVFP4" ]; then Q4_PACK=nvfp4
  elif [ -f "$packs/$STQ3" ]; then Q4_PACK=stq3
  else Q4_PACK=nvfp4; fi
fi
case "$Q4_PACK" in
  nvfp4) Q4_FILE=$NVFP4 ;;
  stq3) Q4_FILE=$STQ3 ;;
  *) Q4_FILE=$Q4_PACK ;;
esac
export Q4_FILE
[ -f "$packs/$Q4_FILE" ] || { echo "missing $packs/$Q4_FILE: run scripts/download-model.sh" >&2; exit 1; }

# Container RAM cap: leaves 2 GB for the rest of the VM, so an overrun kills the server and not WSL.
Q4_MEM_LIMIT="${Q4_BASALT_MEM_LIMIT:-$(( ram_gb > 6 ? ram_gb - 2 : 4 ))g}"

data="$Q4_HOME/basalt"; mkdir -p "$data"
python3 - "$data/basalt_config.json" <<'PY'
import json, os, sys
e = os.environ
model = {
    "model": "/models/basalt/" + e["Q4_FILE"], "alias": e["Q4_ALIAS"], "gpu": 0,
    "kv": e["Q4_KV"], "max-context": int(e["Q4_CTX"]), "max-running": 1,
    "vision": e["Q4_VISION"], "ple-io": e["Q4_PLE_IO"],
    "vram-reserve-mib": int(e["Q4_VRAM_RESERVE"]), "checkpoint-pool-mib": int(e["Q4_CKPT_POOL"]),
    # learned expert placement, one file per pack: the next start is warm
    "expert-profile-save": "/data/" + e["Q4_FILE"].removesuffix(".basalt") + ".prof",
    "reasoning-effort": e["Q4_REASONING_EFFORT"],
    "temperature": float(e["Q4_TEMP"]), "top-p": float(e["Q4_TOP_P"]),
    "top-k": int(e["Q4_TOP_K"]), "min-p": float(e["Q4_MIN_P"]),
}
if e["Q4_SPEC"]:
    model["spec"] = int(e["Q4_SPEC"])
if e["Q4_ADAPT_EVERY"]:
    model["adapt-every"] = int(e["Q4_ADAPT_EVERY"])
config = {"version": 2, "models": [model],
          # 503 while loading: start-qwen4.sh and switch-model.sh take a 200 as ready
          "server": {"host": e["Q4_HOST"], "port": int(e["Q4_PORT"]), "health-loading": "503"}}
with open(sys.argv[1], "w") as f:
    json.dump(config, f, indent=2)
PY

run=(docker run --rm --gpus all --network host --ipc host --ulimit memlock=-1
     --memory "$Q4_MEM_LIMIT" --memory-swap "$Q4_MEM_LIMIT" --user "$(id -u):$(id -g)"
     -v "$Q4_MODELS:/models:ro" -v "$data:/data")
docker rm -f qwen4 >/dev/null 2>&1 || true
"${run[@]}" "$Q4_BASALT_IMAGE" config check /data/basalt_config.json
echo "basalt: $Q4_FILE, kv $Q4_KV, context $Q4_CTX, RAM cap $Q4_MEM_LIMIT"
exec "${run[@]}" --name qwen4 "$Q4_BASALT_IMAGE" serve --config /data/basalt_config.json
