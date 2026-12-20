#!/usr/bin/env bash
# P5.8 G1：探索用シード（1000-1099）で高さの較正量 z_bias を振る（DAgger 第1回・第3回、方策のみ）
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
for M in dagger3 dagger1; do
  D=outputs/search/g1_$M; mkdir -p "$D"
  $PY - "$D" "$M" <<'PY'
import json, sys
d, m = sys.argv[1], sys.argv[2]
# DAgger 第3回は上に +7 mm ずれる癖（下げる）、第1回は平均 +0.6 mm で失敗は下側・落下（上下両方を振る）
conds = [("z4", dict(z_bias=0.004)), ("z6", dict(z_bias=0.006)), ("z8", dict(z_bias=0.008)), ("z10", dict(z_bias=0.010)),
         ("z6s5", dict(z_bias=0.006, split=0.5))]
if m == "dagger1":
    conds = [("zm4", dict(z_bias=-0.004)), ("zm2", dict(z_bias=-0.002)), ("z2", dict(z_bias=0.002)), ("z4", dict(z_bias=0.004))]
jobs = [dict(cond=c, params=p, seed=s) for s in range(1000, 1100) for c, p in conds]
open(f"{d}/jobs.jsonl", "w").write("\n".join(json.dumps(j) for j in jobs))
PY
  PYTHONIOENCODING=utf-8 $PY src/search_launch.py --jobs "$D/jobs.jsonl" --nworkers 4 --label "P5.8 G1 較正量の探索 $M" "--extra=--policy models/$M/step_012000"
done
