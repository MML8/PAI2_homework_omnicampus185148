"""P5.8：条件（params の辞書）× シードのジョブを作って search_launch.py で実行する（完了済みはワーカー側でスキップ）。

実行例:
  .venv\\Scripts\\python.exe src/sweep.py g2_dagger1 --policy models/dagger1/step_012000 --seeds 1000 1100 \
      --conds '{"y4": {"y_bias": 0.004}, "y4jam": {"y_bias": 0.004, "jam": true}}'
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--policy", required=True)
    ap.add_argument("--policy2", default=None)
    ap.add_argument("--seeds", type=int, nargs=2, required=True, help="開始 終了（終了は含まない）")
    ap.add_argument("--conds", required=True, help="JSON {cond: params}")
    ap.add_argument("--nworkers", type=int, default=4)
    ap.add_argument("--save-npz", action="store_true")
    args = ap.parse_args()
    d = ROOT / "outputs" / "search" / args.name
    d.mkdir(parents=True, exist_ok=True)
    conds = json.loads(args.conds)
    jobs = [dict(cond=c, params=p, seed=s) for s in range(*args.seeds) for c, p in conds.items()]
    (d / "jobs.jsonl").write_text("\n".join(json.dumps(j) for j in jobs), encoding="utf-8")
    (d / "conds.json").write_text(json.dumps(dict(policy=args.policy, policy2=args.policy2, conds=conds), indent=1), encoding="utf-8")
    extra = f"--policy {args.policy}" + (f" --policy2 {args.policy2}" if args.policy2 else "") + (" --save-npz" if args.save_npz else "")
    cmd = [sys.executable, str(ROOT / "src" / "search_launch.py"), "--jobs", str(d / "jobs.jsonl"),
           "--nworkers", str(args.nworkers), "--label", f"P5.8 {args.name}", f"--extra={extra}"]
    sys.exit(subprocess.call(cmd, cwd=ROOT, env=dict(os.environ, PYTHONIOENCODING="utf-8")))


if __name__ == "__main__":
    main()
