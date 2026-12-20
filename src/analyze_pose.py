"""H-F 補足：初期配置（peg・socket の置き位置）と成功の関係を機械学習で分析する（品質工学の「許容差設計」に相当）。

現場では部品の供給位置を治具やトレイで絞れる。どの置き位置で失敗しやすいかを学習し、
「供給範囲をこの領域に絞れば成功率は何%になるか」を、学習に使っていないエピソードで確かめる。
初期配置はシードから gym_aloha.utils.sample_insertion_pose(seed) で決まる（peg x∈[0.1,0.2], y∈[0.4,0.6]、
socket x∈[-0.2,-0.1], y∈[0.4,0.6]、高さ・向きは固定）。

データ：P5.5 の回復コントローラ条件（he）の全試行（8 秒以内の成否）
  outputs/search/collect1（シード2000〜3599）, outputs/search/l18 の he（1000〜1099）, data/he_recover600（0〜299）
出力: outputs/tables/p57_pose_cv.csv, p57_pose_region.csv, outputs/figures/p57_pose_map.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from gym_aloha.utils import sample_insertion_pose
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
TAB, FIG = ROOT / "outputs" / "tables", ROOT / "outputs" / "figures"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
COLS = ["peg_x", "peg_y", "socket_x", "socket_y"]


def jsonl(d: Path, cond: str):
    recs = []
    for f in d.glob("w*.jsonl"):
        recs += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    df = pd.DataFrame(recs)
    return df[df["cond"] == cond][["seed", "success"]]


def load():
    parts = [jsonl(ROOT / "outputs" / "search" / "collect1", "he"), jsonl(ROOT / "outputs" / "search" / "l18", "he")]
    rows = []
    for f in sorted((ROOT / "data" / "he_recover600").glob("ep*.npz")):
        z = np.load(f)
        fs = z["first_step_ge"]
        rows.append(dict(seed=int(z["seed"]), success=bool(fs[3] >= 0 and fs[3] < 400)))
    parts.append(pd.DataFrame(rows))
    df = pd.concat(parts, ignore_index=True).drop_duplicates("seed")
    pose = np.array([np.concatenate(sample_insertion_pose(int(s))) for s in df["seed"]])
    df["peg_x"], df["peg_y"] = pose[:, 0], pose[:, 1]
    df["socket_x"], df["socket_y"] = pose[:, 7], pose[:, 8]
    df["y"] = df["success"].astype(int)
    return df.reset_index(drop=True)


def models():
    return {
        "LR2": make_pipeline(PolynomialFeatures(2), StandardScaler(), LogisticRegression(C=1.0, max_iter=5000)),
        "GBDT": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=0),
    }


def main():
    df = load()
    X, y = df[COLS].values, df["y"].values
    print(f"エピソード {len(df)}、成功率 {y.mean():.3f}")
    res = []
    for name, m in models().items():
        aucs = []
        for tr, te in RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0).split(X, y):
            m.fit(X[tr], y[tr])
            aucs.append(roc_auc_score(y[te], m.predict_proba(X[te])[:, 1]))
        res.append(dict(model=name, auroc_mean=np.mean(aucs), auroc_sd=np.std(aucs), n=len(y), success_rate=y.mean()))
    cv = pd.DataFrame(res)
    print(cv.round(3).to_string(index=False))

    # 許容差設計：学習用の分割で「成功しやすい領域」を決め（予測成功確率の上位 q）、検証用の分割で実際の成功率を測る
    reg = []
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=1).split(X, y):
        m = models()["GBDT"].fit(X[tr], y[tr])
        oof[te] = m.predict_proba(X[te])[:, 1]
        for q in [1.0, 0.75, 0.5, 0.25, 0.1]:
            thr = np.quantile(m.predict_proba(X[tr])[:, 1], 1 - q)  # 学習側で決めたしきい値（供給範囲の q 割を残す）
            sel = oof[te] >= thr
            reg.append(dict(keep=q, n_sel=int(sel.sum()), k_sel=int(y[te][sel].sum())))
    reg = pd.DataFrame(reg).groupby("keep").sum()
    reg["success_rate"] = reg["k_sel"] / reg["n_sel"]
    reg["coverage"] = reg["n_sel"] / len(y)
    print(reg.round(3))
    m = models()["GBDT"].fit(X, y)
    pi = permutation_importance(m, X, y, scoring="roc_auc", n_repeats=20, random_state=0)
    imp = pd.Series(pi.importances_mean, index=COLS)
    print("並べ替え重要度（AUROC の低下）:", imp.round(4).to_dict())
    TAB.mkdir(parents=True, exist_ok=True)
    cv.assign(**{f"imp_{c}": imp[c] for c in COLS}).to_csv(TAB / "p57_pose_cv.csv", index=False, encoding="utf-8")
    reg.to_csv(TAB / "p57_pose_region.csv", encoding="utf-8")

    # 図：peg と socket の置き位置ごとの成功率（実測、ビン集計）
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw=dict(wspace=0.35))
    for ax, (cx, cy, title) in zip(axes, [("peg_x", "peg_y", "peg の置き位置"), ("socket_x", "socket_y", "socket の置き位置")]):
        bx = np.linspace(df[cx].min(), df[cx].max() + 1e-9, 6)
        by = np.linspace(df[cy].min(), df[cy].max() + 1e-9, 6)
        ix, iy = np.digitize(df[cx], bx) - 1, np.digitize(df[cy], by) - 1
        grid = np.full((5, 5), np.nan)
        cnt = np.zeros((5, 5), int)
        for i in range(5):
            for j in range(5):
                s = (ix == i) & (iy == j)
                cnt[j, i] = s.sum()
                if s.sum():
                    grid[j, i] = 100 * y[s].mean()
        im = ax.imshow(grid, origin="lower", cmap="Blues", vmin=0, vmax=50, extent=[bx[0], bx[-1], by[0], by[-1]], aspect="auto")
        for i in range(5):
            for j in range(5):
                if cnt[j, i]:
                    ax.text((bx[i] + bx[i + 1]) / 2, (by[j] + by[j + 1]) / 2, f"{grid[j, i]:.0f}%\n(n={cnt[j, i]})",
                            ha="center", va="center", fontsize=7, color="#111" if grid[j, i] < 30 else "white")
        ax.set_xlabel(f"{cx} [m]"); ax.set_ylabel(f"{cy} [m]"); ax.set_title(title, fontsize=10)
    fig.colorbar(im, ax=axes, label="成功率（8秒以内, %）", shrink=0.85)
    fig.suptitle(f"初期配置と成功率（P5.5回復条件, {len(df)}試行）", fontsize=11)
    fig.text(0.01, -0.04, "出典: outputs/search/collect1, l18, data/he_recover600 → src/analyze_pose.py", fontsize=7, color="#777")
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "p57_pose_map.png", dpi=150, bbox_inches="tight")


if __name__ == "__main__":
    main()
