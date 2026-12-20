"""H-F: ジョブ表を N 個のワーカープロセスで並列実行し、進捗を status.json の run に反映する。

実行例: python src/search_launch.py --jobs outputs/search/l18/jobs.jsonl --nworkers 4 --label "P5.7① L18"
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools import update_status as _us  # noqa: E402


def count(res_dir: Path):
    n = s = 0
    for f in res_dir.glob("w*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                n += 1
                s += int(json.loads(line)["success"])
    return n, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--nworkers", type=int, default=4)
    ap.add_argument("--label", default="search")
    ap.add_argument("--extra", default="", help="ワーカーに渡す追加引数（例 '--save-npz'）")
    args = ap.parse_args()
    jobs = Path(args.jobs)
    total = sum(1 for l in jobs.read_text(encoding="utf-8").splitlines() if l.strip())
    py = sys.executable
    procs = [subprocess.Popen([py, str(ROOT / "src" / "search_worker.py"), "--jobs", str(jobs), "--worker", str(w),
                              "--nworkers", str(args.nworkers), *args.extra.split()],
                             stdout=subprocess.DEVNULL, stderr=open(jobs.parent / f"w{w}.err", "w"))
             for w in range(args.nworkers)]
    n0, _ = count(jobs.parent)
    t0 = time.time()
    while True:
        alive = [p.poll() is None for p in procs]
        n, s = count(jobs.parent)
        sec = (time.time() - t0) / max(n - n0, 1)
        try:
            _us.update_run(n, total, s, sec, args.label)
        except Exception:  # noqa: BLE001
            pass
        if not any(alive):
            break
        time.sleep(30)
    codes = [p.returncode for p in procs]
    print(f"完了 {n}/{total}、ワーカー終了コード {codes}")
    sys.exit(0 if all(c == 0 for c in codes) and n >= total else 1)


if __name__ == "__main__":
    main()
