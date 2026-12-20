#!/usr/bin/env bash
# P5.8 G1：探索用シード（1000-1099）で DAgger 第1回・第3回の時系列を保存し、接触時の上下ずれ（較正値）を求めるための実行
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
for M in dagger1 dagger3; do
  D=outputs/search/calib_$M; mkdir -p "$D"
  $PY - "$D" <<'PY'
import json, sys
d = sys.argv[1]
jobs = [dict(cond="pol", params={}, seed=s) for s in range(1000, 1100)]
open(f"{d}/jobs.jsonl", "w").write("\n".join(json.dumps(j) for j in jobs))
PY
  PYTHONIOENCODING=utf-8 $PY src/search_launch.py --jobs "$D/jobs.jsonl" --nworkers 4 --label "P5.8 較正用 $M" "--extra=--policy models/$M/step_012000 --save-npz"
done
