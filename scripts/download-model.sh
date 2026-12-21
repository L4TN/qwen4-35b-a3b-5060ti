#!/usr/bin/env bash
# Download Qwen4-35B-A3B UD-IQ4_XS (model shard + PLE/n-gram table shard) and the
# Sagittarius-A DFlash2 drafter, pinned to known revisions, then verify SHA-256
# against the LFS hashes published by Hugging Face. No mmproj / vision files.
#
# Usage: scripts/download-model.sh            (default quant UD-IQ4_XS)
#        QUANT=UD-IQ4_NL scripts/download-model.sh
set -euo pipefail
Q4_HOME="${Q4_HOME:-$HOME/llm-qwen4}"
DEST="${Q4_MODELS:-$Q4_HOME/models}"
QUANT="${QUANT:-UD-IQ4_XS}"

TARGET_REPO="unsloth/Qwen4-35B-A3B-GGUF"
TARGET_REV="${TARGET_REV:-3260a77d6f04ad2a5b227b1915b6a1d148140fad}"   # 2026-12-09 (after the Dec 7 MTP re-quant)
DRAFT_REPO="Betelgeuse-AI/sagittarius-a"
DRAFT_REV="${DRAFT_REV:-94f939c574afbe8c33aee717997969d8315371c0}"     # 2026-12-10

S1="$QUANT/Qwen4-35B-A3B-$QUANT-00001-of-00002.gguf"
S2="$QUANT/Qwen4-35B-A3B-$QUANT-00002-of-00002.gguf"
DRAFT="Qwen4-35B-A3B-DFlash2-MXFP4.gguf"

mkdir -p "$DEST/qwen4" "$DEST/draft"
if ! command -v hf >/dev/null; then
  [ -x "$Q4_HOME/.venv/bin/hf" ] || { python3 -m venv "$Q4_HOME/.venv"; "$Q4_HOME/.venv/bin/pip" install -q -U huggingface_hub hf_xet; }
  PATH="$Q4_HOME/.venv/bin:$PATH"
fi

need_gb=34
free_gb=$(df -BG --output=avail "$DEST" | tail -1 | tr -dc 0-9)
[ "$free_gb" -ge "$need_gb" ] || { echo "Need ~${need_gb} GB free in $DEST, have ${free_gb} GB" >&2; exit 1; }

hf download "$TARGET_REPO" "$S1" "$S2" --revision "$TARGET_REV" --local-dir "$DEST/qwen4"
hf download "$DRAFT_REPO" "$DRAFT" --revision "$DRAFT_REV" --local-dir "$DEST/draft"

verify() { # repo rev path localfile
  local want
  want=$(curl -fsSL "https://huggingface.co/api/models/$1/tree/$2/$(dirname "$3" | sed 's#^\.$##')" \
    | python3 -c "import sys,json;p=sys.argv[1];print(next(f['lfs']['oid'] for f in json.load(sys.stdin) if f['path']==p))" "$3")
  echo "$want  $4" | sha256sum -c -
}
verify "$TARGET_REPO" "$TARGET_REV" "$S1" "$DEST/qwen4/$S1"
verify "$TARGET_REPO" "$TARGET_REV" "$S2" "$DEST/qwen4/$S2"
verify "$DRAFT_REPO" "$DRAFT_REV" "$DRAFT" "$DEST/draft/$DRAFT"
echo "models OK in $DEST"
