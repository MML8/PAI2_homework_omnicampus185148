"""H-F⑤：未使用シード5000-5299での確認実験を集計する。

入力: outputs/search/confirm_{orig,dagger1,dagger3}/w*.jsonl
出力: outputs/tables/p57_confirm.csv, p57_confirm_tests.csv, outputs/figures/p57_confirm.png
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
MODELS = [("orig", "元の方策"), ("dagger1", "DAgger第1回"), ("dagger3", "DAgger第3回")]
CONDS = [("pol", "方策のみ"), ("he", "＋把持時のアドミッタンス制御")]
FPS = 50
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]


def load(m: str) -> pd.DataFrame:
    rows = [json.loads(l) for f in glob.glob(str(ROOT / f"outputs/search/confirm_{m}/w*.jsonl")) for l in open(f) if l.strip()]
    d = pd.DataFrame(rows)
    d["model"] = m
    return d


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def mcnemar(a: pd.Series, b: pd.Series) -> tuple[int, int, float]:
    """a, b: シードで揃えた成功フラグ。正確McNemar（二項検定）の両側p値。"""
    n01 = int(((~a) & b).sum())
    n10 = int((a & ~b).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return n01, n10, p


def main() -> None:
    df = pd.concat([load(m) for m, _ in MODELS])
    df["success"] = df["success"].astype(bool)
    rows = []
    for m, mj in MODELS:
        for c, cj in CONDS:
            d = df[(df.model == m) & (df.cond == c)].sort_values("seed")
            k, n = int(d.success.sum()), len(d)
            lo, hi = wilson(k, n)
            t = d[d.success]["first_ge"].map(lambda f: f[3]) / FPS
            rows.append(dict(model=mj, cond=cj, n=n, success=k, rate=k / n, ci_lo=lo, ci_hi=hi,
                             interventions_per100=100 * (n - k) / n,
                             cycle_p50_s=float(t.median()) if len(t) else np.nan,
                             cycle_p95_s=float(t.quantile(0.95)) if len(t) else np.nan,
                             max_reward_ge3=float((d.max_reward >= 3).mean())))
    tab = pd.DataFrame(rows)
    out_t = ROOT / "outputs/tables"
    tab.to_csv(out_t / "p57_confirm.csv", index=False, float_format="%.4f")
    print(tab.to_string(index=False))

    def flags(m, c):
        return df[(df.model == m) & (df.cond == c)].set_index("seed").success.sort_index()

    tests = []
    pairs = [(("orig", "pol"), ("dagger3", "pol")), (("orig", "he"), ("dagger3", "he")), (("orig", "pol"), ("dagger1", "pol")),
             (("dagger1", "pol"), ("dagger3", "pol")), (("dagger3", "pol"), ("dagger3", "he")), (("orig", "pol"), ("orig", "he"))]
    name = dict(MODELS) | dict(CONDS)
    for (m1, c1), (m2, c2) in pairs:
        a, b = flags(m1, c1), flags(m2, c2)
        n01, n10, p = mcnemar(a, b)
        tests.append(dict(A=f"{name[m1]}・{name[c1]}", B=f"{name[m2]}・{name[c2]}", A_rate=a.mean(), B_rate=b.mean(),
                          A_fail_B_succ=n01, A_succ_B_fail=n10, p_mcnemar=p))
    tt = pd.DataFrame(tests)
    tt.to_csv(out_t / "p57_confirm_tests.csv", index=False, float_format="%.4g")
    print(tt.to_string(index=False))

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    x = np.arange(len(MODELS))
    w = 0.36
    for i, (c, cj) in enumerate(CONDS):
        t = tab[tab.cond == cj]
        r = t.rate.values * 100
        err = np.vstack([r - t.ci_lo.values * 100, t.ci_hi.values * 100 - r])
        bars = ax.bar(x + (i - 0.5) * w, r, w - 0.03, yerr=err, capsize=4, label=cj,
                      color=["#4C72B0", "#DD8452"][i])
        for bx, v, top in zip(bars, r, t.ci_hi.values * 100):
            ax.text(bx.get_x() + bx.get_width() / 2, top + 1.5, f"{v:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(x, [mj for _, mj in MODELS])
    ax.set_ylabel("成功率 [%]（8秒以内）")
    ax.set_ylim(0, 100)
    ax.set_title("未使用の初期配置（シード5000–5299）各300回での成功率と95%信頼区間")
    ax.legend(loc="upper left")
    fig.text(0.01, 0.01, "出典: outputs/search/confirm_*/w*.jsonl → outputs/tables/p57_confirm.csv", fontsize=7, color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(ROOT / "outputs/figures/p57_confirm.png", dpi=150)


if __name__ == "__main__":
    main()
