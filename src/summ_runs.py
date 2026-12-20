"""P5.8：探索実行（outputs/search/<dir>/w*.jsonl）の条件別成功率を表示する。基準（方策のみ）との対応のある比較つき。

実行: .venv\\Scripts\\python.exe src/summ_runs.py g1_dagger3 --base calib_dagger3
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]


def load(d: str) -> pd.DataFrame:
    rows = []
    for f in glob.glob(str(ROOT / f"outputs/search/{d}/w*.jsonl")):
        rows += [json.loads(x) for x in open(f, encoding="utf-8") if x.strip()]
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--base", default=None, help="基準の実行（cond=pol）")
    args = ap.parse_args()
    df = pd.concat([load(d).assign(src=d) for d in args.dirs], ignore_index=True)
    base = None
    if args.base:
        b = load(args.base)
        base = b[b.cond == "pol"].set_index("seed").success
        print(f"基準 {args.base}: {base.mean() * 100:.1f}% (n={len(base)})")
    rows = []
    for (src, c), g in df.groupby(["src", "cond"]):
        r = dict(src=src, cond=c, n=len(g), success=g.success.mean() * 100)
        if base is not None:
            s = g.set_index("seed").success
            common = s.index.intersection(base.index)
            gain = int((s[common] & ~base[common]).sum())
            loss = int((~s[common] & base[common]).sum())
            r.update(gain=gain, loss=loss, p=binomtest(gain, gain + loss).pvalue if gain + loss else 1.0)
        rows.append(r)
    print(pd.DataFrame(rows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
