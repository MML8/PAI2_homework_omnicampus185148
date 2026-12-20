#!/usr/bin/env bash
# H-F④'：DAgger を R 回まわす。各回：生徒で収集（教師ラベル付き）→ 教師実演＋これまでの収集分で追加学習 → 評価（シード1000-1099）
# 使い方: bash src/dagger_loop.sh <初期モデル> <開始回> <終了回> <学習ステップ>
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
MODEL=$1; R0=$2; R1=$3; STEPS=$4
DEMOS="outputs/search/expert2/demo"
for r in $(seq 1 $((R0-1))); do DEMOS="$DEMOS outputs/search/dagger$r/demo"; done
for r in $(seq "$R0" "$R1"); do
  S0=$((6000 + 300*(r-1))); S1=$((S0 + 300))
  $PY tools/update_status.py current "P5.7 DAgger 第${r}回：生徒（${MODEL}）で収集中（シード${S0}-${S1}）" >/dev/null
  for w in 0 1 2 3; do
    PYTHONIOENCODING=utf-8 $PY src/dagger_collect.py --policy "$MODEL" --seeds $S0 $S1 --out outputs/search/dagger$r/demo \
      --worker $w --nworkers 4 > outputs/logs/p57_dagger${r}_w$w.out 2>&1 &
  done
  wait
  DEMOS="$DEMOS outputs/search/dagger$r/demo"
  $PY tools/update_status.py current "P5.7 DAgger 第${r}回：追加学習中（${STEPS}ステップ）" >/dev/null
  PYTHONIOENCODING=utf-8 $PY src/finetune.py --demo $DEMOS --name dagger$r --init "$MODEL" --steps $STEPS --val-every 3000 --frame-stride 2 \
    > outputs/logs/p57_ft_dagger$r.out 2>&1
  MODEL=models/dagger$r/step_$(printf "%06d" "$STEPS")
  $PY tools/update_status.py current "P5.7 DAgger 第${r}回：評価中" >/dev/null
  bash src/eval_ckpts.sh dagger$r "$STEPS" > outputs/logs/p57_eval_dagger$r.out 2>&1
done
