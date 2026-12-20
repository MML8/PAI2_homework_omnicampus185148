#!/usr/bin/env bash
# H-F⑤：未使用シード5000-5299で確認実験（元モデル / DAgger第1回 / 第3回 × 方策のみ・回復付き）
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
run() { # name policy extra
  D=outputs/search/confirm_$1; mkdir -p "$D"
  $PY - "$D" <<'PY'
import json, sys
d = sys.argv[1]
jobs = [dict(cond=c, params=p, seed=s) for s in range(5000, 5300) for c, p in [("pol", {}), ("he", dict(adm=True, retry=True))]]
open(f"{d}/jobs.jsonl", "w").write("\n".join(json.dumps(j) for j in jobs))
PY
  PYTHONIOENCODING=utf-8 $PY src/search_launch.py --jobs "$D/jobs.jsonl" --nworkers 4 --label "P5.7⑤ 確認 $1" ${2:+"$2"}
}
run dagger3 "--extra=--policy models/dagger3/step_012000 --save-npz"
run orig ""
run dagger1 "--extra=--policy models/dagger1/step_012000"
