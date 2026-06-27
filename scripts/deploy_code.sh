#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 USER@HOST REMOTE_PROJECT_DIR" >&2
  exit 2
fi

TARGET=$1
REMOTE_DIR=$2
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

ssh -o ConnectTimeout=8 "$TARGET" "mkdir -p '$REMOTE_DIR'"
rsync -av --delete \
  --exclude '.git/' \
  --exclude '.venv/' \
  --exclude 'models/*.onnx' \
  --exclude 'models/candidates/*.onnx' \
  "$ROOT/" "$TARGET:$REMOTE_DIR/"
