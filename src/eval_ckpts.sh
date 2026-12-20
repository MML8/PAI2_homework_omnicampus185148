#!/usr/bin/env bash
# H-F④：追加学習モデルのチェックポイントを探索用シード（1000-1099）で評価する（方策のみ / P5.5回復付き）。
# 使い方: bash src/eval_ckpts.sh ft_r1 4000 8000 12000 16000 20000
set -u
cd "$(dirname "$0")/.."
NAME=$1; shift
for S in "$@"; do
  STEP=$(printf "%06d" "$S")
  D=outputs/search/ckpt_${NAME}_${STEP}
  mkdir -p "$D"
  .venv/Scripts/python.exe - "$D" <<'PY'
import json, sys
d = sys.argv[1]
jobs = [dict(cond=c, params=p, seed=s) for s in range(1000, 1100) for c, p in [("pol", {}), ("he", dict(adm=True, retry=True))]]
open(f"{d}/jobs.jsonl", "w").write("\n".join(json.dumps(j) for j in jobs))
PY
  .venv/Scripts/python.exe src/search_launch.py --jobs "$D/jobs.jsonl" --nworkers 4 --label "P5.7④ 評価 ${NAME} step${S}" --extra="--policy models/${NAME}/step_${STEP}"
done
