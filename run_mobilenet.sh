#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
if [[ -z "${VIRTUAL_ENV:-}" ]]; then echo "Activate your Python virtual environment first." >&2; exit 2; fi
CONFIG="${CONFIG:-configs/classification.yaml}"
python - "$CONFIG" <<'PY'
import sys,yaml
from pathlib import Path
c=yaml.safe_load(Path(sys.argv[1]).read_text()); p=Path(c['data']['train_csv'])
if not p.exists(): raise SystemExit(f"Training CSV not found: {p}")
PY
mkdir -p outputs/mobilenet_v3_large
exec python -u scripts/train.py --config "$CONFIG" --model mobilenet_v3_large "$@" 2>&1 | tee -a outputs/mobilenet_v3_large/train_launcher.log
