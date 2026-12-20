"""エピソード .npz 群から受入試験指標を集計する（H-A）。P2 では試走の簡易サマリにも使う。

実行: .venv\\Scripts\\python.exe src/metrics.py [--n 10] [--out outputs/tables/xxx.csv]
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EP_DIR = ROOT / "data" / "episodes"
FPS = 50


def load_table(n: int | None = None) -> pd.DataFrame:
    rows = []
    files = sorted(EP_DIR.glob("ep[0-9][0-9][0-9][0-9].npz"))
    for p in files:
        i = int(p.stem[2:])
        if n is not None and i >= n:
            continue
        z = np.load(p)
        c = z["contact"]  # (T, G, 3)
        groups = list(z["contact_groups"])
        fn = c[:, :, 0]
        row = dict(ep=i, seed=int(z["seed"]), success=bool(z["success"]), max_reward=int(z["max_reward"]),
                   n_steps=int(z["n_steps"]))
        for k, s in zip(range(1, 5), z["first_step_ge"]):
            row[f"t_ge{k}_s"] = (int(s) + 1) / FPS if s >= 0 else np.nan
        row["cycle_s"] = row["t_ge4_s"] if row["success"] else np.nan
        for gi, g in enumerate(groups):
            row[f"steps_{g}"] = int((c[:, gi, 2] > 0).sum())
            row[f"fn_med_{g}"] = float(np.median(fn[fn[:, gi] > 0, gi])) if (fn[:, gi] > 0).any() else 0.0
        row["fn_max_all"] = float(fn.max())
        rows.append(row)
    return pd.DataFrame(rows)


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def summary(df: pd.DataFrame) -> dict:
    n, k = len(df), int(df.success.sum())
    lo, hi = wilson(k, n)
    cyc = df.cycle_s.dropna()
    return {
        "n": n, "successes": k, "success_rate": k / n if n else math.nan,
        "success_rate_95ci": (lo, hi),
        "interventions_per_100": 100 * (n - k) / n if n else math.nan,
        "cycle_p50_s": float(cyc.quantile(0.5)) if len(cyc) else math.nan,
        "cycle_p95_s": float(cyc.quantile(0.95)) if len(cyc) else math.nan,
        "max_reward_counts": df.max_reward.value_counts().sort_index().to_dict(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    df = load_table(a.n)
    s = summary(df)
    for k, v in s.items():
        print(f"{k}: {v}")
    cols = ["ep", "seed", "success", "max_reward", "n_steps", "t_ge1_s", "t_ge2_s", "t_ge3_s", "t_ge4_s",
            "steps_rfinger_peg", "steps_lfinger_socket", "steps_peg_socket", "steps_peg_pin",
            "fn_med_rfinger_peg", "fn_med_lfinger_socket", "fn_med_peg_socket", "fn_max_all"]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(a.out, index=False)
        print("saved:", a.out)


if __name__ == "__main__":
    main()
