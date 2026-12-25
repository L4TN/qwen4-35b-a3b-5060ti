#!/usr/bin/env bash
# Runs the Qwen4-35B-A3B server in the foreground inside Docker (used by qwen4.service; can also be run by hand).
# Settings come from $Q4_HOME/qwen4.env (optional).
#   Q4_ENGINE=basalt (default)  -> scripts/basalt-run.sh
#   Q4_ENGINE=betelgeuse        -> the first version of this repo, below: 51 tok/s code / 31 prose with 16 GB of RAM
set -euo pipefail
Q4_HOME="${Q4_HOME:-$HOME/llm-qwen4}"
set -a                                               # basalt-run.sh reads these from the environment
# shellcheck source=/dev/null
[ -f "$Q4_HOME/qwen4.env" ] && . "$Q4_HOME/qwen4.env"
# shellcheck source=/dev/null
[ -n "${Q4_OVERRIDE:-}" ] && . "$Q4_OVERRIDE"        # bench/tune.py: settings of the candidate under test
set +a

if [ "${Q4_ENGINE:-basalt}" = basalt ]; then
  export Q4_HOME
  exec "$(cd "$(dirname "$0")" && pwd)/basalt-run.sh"
fi

# ---- Betelgeuse: defaults = profile validated on RTX 5060 Ti 16 GB + 16 GB RAM (WSL2 memory=13GB), see RESULTS.md.
Q4_IMAGE="${Q4_IMAGE:-betelgeuse:sm120-q4}"          # Betelgeuse + patches 1-4 (docker/Dockerfile)
Q4_MODELS="${Q4_MODELS:-$Q4_HOME/models}"
Q4_QUANT="${Q4_QUANT:-UD-IQ4_XS}"
Q4_HOST="${Q4_HOST:-127.0.0.1}"                      # 127.0.0.1 = this PC only; 0.0.0.0 = also the local network
Q4_PORT="${Q4_PORT:-18080}"
Q4_ALIAS="${Q4_ALIAS:-Qwen4-35B-A3B}"
Q4_CTX="${Q4_CTX:-262144}"                           # >32768 = LONG host-store path (BasinKV)
Q4_NCMOE="${Q4_NCMOE:-18}"                           # expert layers kept in host RAM
Q4_MOE_CACHE="${Q4_MOE_CACHE:-1792}"                 # GPU cache (MiB) for the host-resident experts (VRAM ~15.2 GB)
Q4_CPU_SHARE="${Q4_CPU_SHARE:-0.75}"                 # share of cache misses computed by the CPU instead of uploaded over PCIe (PCIe 3.0 x8: high wins)
Q4_KV_HOST="${Q4_KV_HOST:-}"                         # host KV budget MiB; empty = auto from ctx
Q4_KV_HOT="${Q4_KV_HOT:-64}"
Q4_UBATCH="${Q4_UBATCH:-}"                           # empty = 256 for LONG, 512 for FAST
Q4_THREADS="${Q4_THREADS:-6}"
Q4_DRAFT="${Q4_DRAFT:-dflash2}"                      # dflash2 | none
Q4_DRAFT_NMAX="${Q4_DRAFT_NMAX:-7}"
Q4_REASONING_EFFORT="${Q4_REASONING_EFFORT:-xhigh}"   # xhigh | high | low | off (clients can override per request)
Q4_SAMPLING="${Q4_SAMPLING:---temp 1.0 --top-p 0.95 --top-k 20 --min-p 0}"
Q4_LOAD_MODE="${Q4_LOAD_MODE:-none}"                 # none = host experts read into RAM; mmap = paged from disk on demand
Q4_MEM_LIMIT="${Q4_MEM_LIMIT:-11g}"                  # container RAM cap: an overrun kills the server, not the whole WSL VM
Q4_EXTRA="${Q4_EXTRA:-}"

S1="/models/qwen4/$Q4_QUANT/Qwen4-35B-A3B-$Q4_QUANT-00001-of-00002.gguf"
S2="/models/qwen4/$Q4_QUANT/Qwen4-35B-A3B-$Q4_QUANT-00002-of-00002.gguf"

if [ "$Q4_CTX" -gt 32768 ]; then                     # LONG: host-backed NVFP4 history
  ub="${Q4_UBATCH:-256}"
  kvh="${Q4_KV_HOST:-$(( Q4_CTX * 5760 / 1048576 + 192 ))}"  # 576 B/cell x 10 KV layers + metadata (256K -> 1632)
  ctx_args=(-c "$Q4_CTX" -b "$ub" -ub "$ub" -ctk nvfp4 -ctv nvfp4 --kv-host-mib "$kvh"
            --kv-hot-mib "$Q4_KV_HOT" --prefill-min-tokens 32768 -kvu)
else                                                 # FAST: short/medium contexts
  ub="${Q4_UBATCH:-512}"
  ctx_args=(-c "$Q4_CTX" -b "$ub" -ub "$ub" -ctk nvfp4 -ctv nvfp4 --kv-host-mib 256)
fi

draft_args=()
if [ "$Q4_DRAFT" = "dflash2" ]; then
  draft_args=(--spec-type draft-dflash2 -md /models/draft/Qwen4-35B-A3B-DFlash2-MXFP4.gguf -ngld 99
              -ctkd bf16 -ctvd bf16 --spec-draft-n-ubatch 64 --spec-draft-n-max "$Q4_DRAFT_NMAX"
              --spec-draft-n-min 1 --spec-draft-p-min 0 --spec-draft-adaptive
              --spec-verify batched --cuda-graph-min-free-mib 96)
fi

docker rm -f qwen4 >/dev/null 2>&1 || true
# shellcheck disable=SC2086
exec docker run --rm --name qwen4 --gpus all --network host --ipc host --ulimit memlock=-1 \
  --memory "$Q4_MEM_LIMIT" --memory-swap "$Q4_MEM_LIMIT" \
  -v "$Q4_MODELS:/models:ro" "$Q4_IMAGE" \
  -m "$S1" --ple "$S2" \
  --host "$Q4_HOST" --port "$Q4_PORT" -a "$Q4_ALIAS" -np 1 -ngl 99 -fa on -t "$Q4_THREADS" \
  "${ctx_args[@]}" \
  --load-mode "$Q4_LOAD_MODE" --lazy-mode on --cache-ram 0 --no-warmup --fit off \
  --n-cpu-moe "$Q4_NCMOE" -ot 'per_layer_token_embd\.weight=CPU' \
  --moe-cache-mib "$Q4_MOE_CACHE" --moe-cache-cpu-share "$Q4_CPU_SHARE" \
  "${draft_args[@]}" \
  --jinja --reasoning-effort "$Q4_REASONING_EFFORT" $Q4_SAMPLING $Q4_EXTRA
