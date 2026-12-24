#!/usr/bin/env bash
# Download the model for the chosen engine and verify SHA-256 against the hashes published by Hugging Face.
#   scripts/download-model.sh             # Basalt pack that fits this RAM: stq3 below 22 GB, nvfp4 from there
#   scripts/download-model.sh stq3        # STQ 3.0 bpw, 28.5 GB: experts almost all in VRAM, for 16 GB of RAM
#   scripts/download-model.sh nvfp4       # official 4-bit pack, 34.4 GB: better quality, for 32 GB of RAM
#   scripts/download-model.sh betelgeuse  # UD-IQ4_XS GGUF + Sagittarius-A draft, ~32 GB (QUANT=UD-IQ4_NL for another one)
# No mmproj / separate vision files.
set -euo pipefail
Q4_HOME="${Q4_HOME:-$HOME/llm-qwen4}"
DEST="${Q4_MODELS:-$Q4_HOME/models}"
ram_gb=$(awk '/^MemTotal/ {printf "%d", $2 / 1000000}' /proc/meminfo)
what="${1:-$([ "$ram_gb" -ge 22 ] && echo nvfp4 || echo stq3)}"

mkdir -p "$DEST"
if ! command -v hf >/dev/null; then
  [ -x "$Q4_HOME/.venv/bin/hf" ] || { python3 -m venv "$Q4_HOME/.venv"; "$Q4_HOME/.venv/bin/pip" install -q -U huggingface_hub hf_xet; }
  PATH="$Q4_HOME/.venv/bin:$PATH"
fi

need() { # GB, file that makes the check unnecessary
  [ -f "$2" ] && return 0
  local free_gb; free_gb=$(df -BG --output=avail "$DEST" | tail -1 | tr -dc 0-9)
  [ "$free_gb" -ge "$1" ] || { echo "Need ~$1 GB free in $DEST, have ${free_gb} GB" >&2; exit 1; }
}

verify() { # repo rev path localfile
  local want
  want=$(curl -fsSL "https://huggingface.co/api/models/$1/tree/$2/$(dirname "$3" | sed 's#^\.$##')" \
    | python3 -c "import sys,json;p=sys.argv[1];print(next(f['lfs']['oid'] for f in json.load(sys.stdin) if f['path']==p))" "$3")
  echo "$want  $4" | sha256sum -c -
}

pack() { # repo file GB
  local rev="${PACK_REV:-main}"
  need "$3" "$DEST/basalt/$2"
  hf download "$1" "$2" --revision "$rev" --local-dir "$DEST/basalt"
  verify "$1" "$rev" "$2" "$DEST/basalt/$2"
}

case "$what" in
  nvfp4) pack jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt 37 ;;
  stq3) pack florian862-art/Qwen4-35B-A3B-STQ-Basalt Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt 31 ;;
  betelgeuse)
    QUANT="${QUANT:-UD-IQ4_XS}"
    TARGET_REPO="unsloth/Qwen4-35B-A3B-GGUF"
    TARGET_REV="${TARGET_REV:-3260a77d6f04ad2a5b227b1915b6a1d148140fad}"   # 2026-12-09 (after the Dec 7 MTP re-quant)
    DRAFT_REPO="Betelgeuse-AI/sagittarius-a"
    DRAFT_REV="${DRAFT_REV:-94f939c574afbe8c33aee717997969d8315371c0}"     # 2026-12-10
    S1="$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf"
    S2="$QUANT/Qwen4-35B-A3B-$QUANT-00002-of-00002.gguf"
    DRAFT="Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
    need 34 "$DEST/qwen4/$S2"
    hf download "$TARGET_REPO" "$S1" "$S2" --revision "$TARGET_REV" --local-dir "$DEST/qwen4"
    hf download "$DRAFT_REPO" "$DRAFT" --revision "$DRAFT_REV" --local-dir "$DEST/draft"
    verify "$TARGET_REPO" "$TARGET_REV" "$S1" "$DEST/qwen4/$S1"
    verify "$TARGET_REPO" "$TARGET_REV" "$S2" "$DEST/qwen4/$S2"
    verify "$DRAFT_REPO" "$DRAFT_REV" "$DRAFT" "$DEST/draft/$DRAFT"
    ;;
  *) echo "unknown option $what (stq3 | nvfp4 | betelgeuse)" >&2; exit 2 ;;
esac
echo "$what OK in $DEST"
