#!/usr/bin/env bash
# P5.8 / H-H：L18 組み合わせ実験を方策ごとに実行（完了済みジョブはスキップされる）
set -u
cd "$(dirname "$0")/.."
PY=.venv/Scripts/python.exe
export PYTHONIOENCODING=utf-8
$PY src/search_launch.py --jobs outputs/search/hh_d1/jobs.jsonl --nworkers 4 --label "P5.8 H-H L18 d1" "--extra=--policy models/dagger1/step_012000"
$PY src/search_launch.py --jobs outputs/search/hh_d3/jobs.jsonl --nworkers 4 --label "P5.8 H-H L18 d3" "--extra=--policy models/dagger3/step_012000"
$PY src/search_launch.py --jobs outputs/search/hh_ens/jobs.jsonl --nworkers 4 --label "P5.8 H-H L18 ens" "--extra=--policy models/dagger1/step_012000 --policy2 models/dagger3/step_012000"
