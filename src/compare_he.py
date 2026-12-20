"""H-E: 方策のみ（基準）と回復コントローラの対応のある比較。

入力:
  data/episodes/            P3 本番（方策のみ、8 s）…ノイズの大きさ（成否の反転率）を測る参照
  data/he_base600/          方策のみ、12 s 上限で再実行
  data/he_recover600/       回復コントローラあり、12 s 上限
シミュレーションは決定的なので、12 s 上限の実行から「8 s 時点で成功していたか」も分かる。
出力: outputs/tables/p55_he_*.csv
実行: .venv\\Scripts\\python.exe src/compare_he.py [--n 300]
"""
from __future__ import annotations

import argparse
import sys
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from classify import load_classes  # noqa: E402
from metrics import wilson  # noqa: E402

FPS = 50
TAB = ROOT / "outputs" / "tables"
LIMITS = {"8s": 400, "12s": 600}


def load_run(dirname: str, n: int) -> pd.DataFrame:
    rows = []
    for i in range(n):
        p = ROOT / "data" / dirname / f"ep{i:04d}.npz"
        if not p.exists():
            continue
        z = np.load(p)
        s4 = int(z["first_step_ge"][3])
        row = dict(ep=i, n_steps=int(z["n_steps"]), max_reward=int(z["max_reward"]),
                   t_success_s=(s4 + 1) / FPS if s4 >= 0 else np.nan,
                   n_retry=int(z["ctrl_n_retry"]) if "ctrl_n_retry" in z.files else 0,
                   adm_steps=int((z["ctrl_mode"] == 1).sum()) if "ctrl_mode" in z.files else 0)
        for k, lim in LIMITS.items():
            row[f"succ_{k}"] = bool(s4 >= 0 and s4 < lim)
        rows.append(row)
    return pd.DataFrame(rows)


def mcnemar_exact(b: int, c: int) -> float:
    """b: 基準のみ成功, c: 回復のみ成功。両側の正確二項検定。"""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def summarize(d: pd.DataFrame, col: str, lim_s: float) -> dict:
    n, k = len(d), int(d[col].sum())
    lo, hi = wilson(k, n)
    cyc = d.loc[d[col], "t_success_s"]
    total = np.where(d[col], d.t_success_s, lim_s).sum()  # 失敗は時間上限まで使う
    return dict(n=n, successes=k, success_rate=k / n, ci_lo=lo, ci_hi=hi,
                interventions_per_100=100 * (n - k) / n,
                cycle_p50_s=float(cyc.median()) if k else np.nan, cycle_p95_s=float(cyc.quantile(.95)) if k else np.nan,
                sec_per_success=total / k if k else np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--base", default="he_base600")
    ap.add_argument("--treat", default="he_recover600")
    ap.add_argument("--tag", default="p55")
    a = ap.parse_args()
    TAB.mkdir(parents=True, exist_ok=True)

    p3 = load_run("episodes", a.n)
    base = load_run(a.base, a.n)
    rec = load_run(a.treat, a.n)
    eps = sorted(set(base.ep) & set(rec.ep) & set(p3.ep))
    p3, base, rec = (x.set_index("ep").loc[eps].reset_index() for x in (p3, base, rec))
    cls = load_classes(a.n).set_index("ep").loc[eps, "cls"].values

    rows, tests = [], []
    for k, lim in LIMITS.items():
        for name, d in [("方策のみ（P3）", p3), ("方策のみ（再実行）", base), ("回復コントローラ", rec)]:
            if name == "方策のみ（P3）" and k == "12s":
                continue  # P3 は 8 s 上限で打ち切っている
            rows.append(dict(limit=k, condition=name, **summarize(d, f"succ_{k}", lim / FPS)))
        b = int((base[f"succ_{k}"] & ~rec[f"succ_{k}"]).sum())
        c = int((~base[f"succ_{k}"] & rec[f"succ_{k}"]).sum())
        tests.append(dict(limit=k, comparison="回復 vs 方策のみ（再実行）", base_only=b, treat_only=c,
                          mcnemar_p=mcnemar_exact(b, c)))
    # ノイズの大きさ：同じ方策・同じ初期配置の再実行で 8 s の成否が反転した数
    b = int((p3.succ_8s & ~base.succ_8s).sum())
    c = int((~p3.succ_8s & base.succ_8s).sum())
    tests.append(dict(limit="8s", comparison="ノイズ：方策のみ P3 vs 再実行", base_only=b, treat_only=c,
                      mcnemar_p=mcnemar_exact(b, c)))
    summ, tests = pd.DataFrame(rows), pd.DataFrame(tests)

    # 失敗の種類（P3 の分類）ごとの遷移
    ep_tab = pd.DataFrame(dict(ep=eps, cls_p3=cls, p3_8s=p3.succ_8s, base_8s=base.succ_8s, base_12s=base.succ_12s,
                               rec_8s=rec.succ_8s, rec_12s=rec.succ_12s, base_maxr=base.max_reward,
                               rec_maxr=rec.max_reward, n_retry=rec.n_retry, adm_steps=rec.adm_steps))
    bycls = (ep_tab.groupby("cls_p3")
             .agg(n=("ep", "size"), base_8s=("base_8s", "sum"), rec_8s=("rec_8s", "sum"),
                  base_12s=("base_12s", "sum"), rec_12s=("rec_12s", "sum"),
                  base_grasp=("base_maxr", lambda x: (x >= 2).sum()),
                  rec_grasp=("rec_maxr", lambda x: (x >= 2).sum()),
                  ctrl_active=("adm_steps", lambda x: (x > 0).sum()), retried=("n_retry", lambda x: (x > 0).sum()))
             .reset_index())
    ep_tab.to_csv(TAB / f"{a.tag}_he_by_episode.csv", index=False)
    summ.to_csv(TAB / f"{a.tag}_he_summary.csv", index=False, encoding="utf-8-sig")
    tests.to_csv(TAB / f"{a.tag}_he_tests.csv", index=False, encoding="utf-8-sig")
    bycls.to_csv(TAB / f"{a.tag}_he_by_class.csv", index=False)
    pd.set_option("display.width", 220)
    print(summ.round(3).to_string(index=False))
    print(tests.round(4).to_string(index=False))
    print(bycls.to_string(index=False))


if __name__ == "__main__":
    main()
