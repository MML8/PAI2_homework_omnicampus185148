"""P6 / H-D：指先の力センサーの品質を落とすと、失敗予測（H-C）の性能はどう落ちるか。

P3 本番300エピソード（data/episodes/*.npz）の指先接触力に、実機の力センサーで起きる4種類の劣化を加え、
predict.py と同じ特徴量・同じ交差検証（ロジスティック回帰、エピソード単位の層化5分割×5回）で再評価する。
劣化は「指先センサー」の3チャネル（左指・右指・指–テーブル）の合計値（法線力・接線力）に加える。

劣化モデル（各水準は configs ではなくこのファイルの LEVELS に集約）
  noise    : 白色ガウス雑音 σ [N] を加え、3σ 以下は 0（接触なし）とみなす不感帯をかける（雑音で常時「接触あり」にならないよう）
  quant    : 分解能 q [N] で量子化（round(f/q)*q）
  lowpass  : 1次ローパス（遮断周波数 fc [Hz]、50 Hz サンプリング）。応答の遅いセンサー相当。0.05 N 以下は 0
  range    : 測定範囲（フルスケール）で飽和。安価なセンサーほど小さい
基準（劣化なし）は各劣化の最初の水準で、関節角のみ（J）は力を使わないので劣化の影響を受けない（比較の床）。

出力: outputs/tables/p6_degrade_auroc.csv, p6_degrade_folds.csv, outputs/figures/p6_degrade.png
実行: .venv\\Scripts\\python.exe src/degrade.py [--plot-only]
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from classify import load_classes  # noqa: E402
from predict import (FPS, PCFG, SENSOR_CHANNELS, build_dataset, cv_eval, load_episodes,  # noqa: E402
                     operating_point)

sys.path.insert(0, str(ROOT))
from tools.update_status import set_current  # noqa: E402

T_EVAL = [3, 4, 5, 6, 7]
LEVELS = {
    "noise": [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],          # σ [N]
    "quant": [0.0, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0],          # 分解能 [N]（0=劣化なし）
    "lowpass": [0.0, 10.0, 5.0, 2.0, 1.0, 0.5],              # 遮断周波数 [Hz]（0=フィルタなし）
    "range": [1000.0, 200.0, 50.0, 20.0, 10.0, 5.0],         # フルスケール [N]（1000=predict.py の頭打ちと同じ＝劣化なし）
}
LABEL = {"noise": ("白色雑音 σ [N]", "雑音"), "quant": ("分解能 [N]", "量子化"),
         "lowpass": ("遮断周波数 [Hz]（左ほど劣化なし）", "応答遅れ（ローパス）"), "range": ("測定範囲 [N]（左ほど劣化なし）", "飽和（測定範囲）")}


def degrade_signal(f: np.ndarray, kind: str, v: float, rng: np.random.Generator) -> np.ndarray:
    if kind == "noise" and v > 0:
        g = f + rng.normal(0, v, f.shape)
        return np.where(g > 3 * v, g, 0.0)
    if kind == "quant" and v > 0:
        return np.round(f / v) * v
    if kind == "lowpass" and v > 0:
        a = 1 - np.exp(-2 * np.pi * v / FPS)
        g = np.zeros_like(f)
        for i in range(1, len(f)):
            g[i] = g[i - 1] + a * (f[i] - g[i - 1])
        g[0] = a * f[0]
        return np.where(g > 0.05, g, 0.0)
    if kind == "range":
        return np.minimum(f, v)
    return f


def make_contact_fn(kind: str, v: float):
    def fn(e: dict) -> np.ndarray:
        c = e["contact"].copy()
        rng = np.random.default_rng(10_000 * e["ep"] + int(v * 100))
        for ch, gs in SENSOR_CHANNELS.items():
            idx = [e["groups"].index(g) for g in gs]
            for comp in (0, 1):  # 0=法線力, 1=接線力
                total = c[:, idx, comp].sum(1)
                c[:, idx, comp] = 0.0
                c[:, idx[0], comp] = degrade_signal(total, kind, v, rng)
        return c
    return fn


def main():
    out_t, out_f = ROOT / "outputs/tables", ROOT / "outputs/figures"
    eps = load_episodes()
    cls = load_classes().set_index("ep")["cls"]
    rows, folds = [], []
    jobs = [("none", 0.0, None)] + [(k, v, make_contact_fn(k, v)) for k, vs in LEVELS.items() for v in vs[1:]]
    for n, (kind, v, fn) in enumerate(jobs):
        set_current(f"P6 H-D: センサー劣化 {kind}={v} を評価中（{n + 1}/{len(jobs)}）")
        for t in T_EVAL:
            X, meta = build_dataset(eps, t, fn)
            y = meta.y.values
            sets = ["J", "S", "J+S"] if kind == "none" else ["S", "J+S"]
            for s in sets:
                aucs, score = cv_eval(X[s], y, "LR")
                thr, tpr, fpr = operating_point(y, score, PCFG["fpr_max"])
                a2 = meta.assign(alarm=score >= thr, cls=meta.ep.map(cls))
                a2 = a2[(a2.y == 1) & (a2.cls == "A2")]
                c2 = meta.assign(alarm=score >= thr, cls=meta.ep.map(cls))
                c2 = c2[(c2.y == 1) & (c2.cls == "C2")]
                rows.append(dict(kind=kind, level=v, t_s=t, set=s, n=len(y), auroc_mean=aucs.mean(),
                                 auroc_sd=aucs.std(ddof=1), auroc_oof=roc_auc_score(y, score), tpr_at_fpr=tpr,
                                 tpr_grasp_miss=a2.alarm.mean() if len(a2) else np.nan,
                                 tpr_insert_stall=c2.alarm.mean() if len(c2) else np.nan))
                folds += [dict(kind=kind, level=v, t_s=t, set=s, fold=i, auroc=a) for i, a in enumerate(aucs)]
        print(kind, v, flush=True)
    df = pd.DataFrame(rows)
    fd = pd.DataFrame(folds)
    # 劣化なしの行を各劣化系列の先頭水準として複製
    base = df[df.kind == "none"]
    for k, vs in LEVELS.items():
        df = pd.concat([df, base[base.set != "J"].assign(kind=k, level=vs[0])], ignore_index=True)
        fd = pd.concat([fd, fd[(fd.kind == "none") & (fd.set != "J")].assign(kind=k, level=vs[0])], ignore_index=True)
    # 対応のある差：同じ分割での J+S(劣化) − J
    fj = fd[(fd.kind == "none") & (fd.set == "J")][["t_s", "fold", "auroc"]].rename(columns={"auroc": "auroc_J"})
    d = fd[(fd.set == "J+S") & (fd.kind != "none")].merge(fj, on=["t_s", "fold"])
    d["gain"] = d.auroc - d.auroc_J
    g = d.groupby(["kind", "level", "t_s"]).gain.agg(gain_mean="mean", share_positive=lambda x: (x > 0).mean()).reset_index()
    df = df.merge(g, on=["kind", "level", "t_s"], how="left")
    df.to_csv(out_t / "p6_degrade_auroc.csv", index=False, float_format="%.4f")
    fd.to_csv(out_t / "p6_degrade_folds.csv", index=False, float_format="%.4f")
    pd.set_option("display.width", 200)
    print(df[(df.set == "J+S") & (df.t_s.isin([4, 5, 7]))].pivot_table(index=["kind", "level"], columns="t_s",
                                                                          values=["auroc_mean", "gain_mean"]).round(3))
    plot(df)


def plot(df: pd.DataFrame):
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharey=True)
    axes = axes.ravel()
    jb = df[(df.kind == "none") & (df.set == "J")].set_index("t_s").auroc_mean
    colors = {4: "#9ecae1", 5: "#4292c6", 7: "#08519c"}
    for ax, (k, vs) in zip(axes, LEVELS.items()):
        d = df[(df.kind == k) & (df.set == "J+S")]
        x = np.arange(len(vs))
        for t, col in colors.items():
            y = [d[(d.level == v) & (d.t_s == t)].auroc_mean.iloc[0] for v in vs]
            ax.plot(x, y, "o-", color=col, lw=2, ms=5, label=f"関節角＋指先の力（t={t}s）")
            ax.axhline(jb[t], color=col, ls=":", lw=1.2)
        ax.set_xticks(x, ["なし" if (v == 0 or (k == "range" and v == 1000)) else f"{v:g}" for v in vs])
        ax.set_xlabel(LABEL[k][0])
        ax.set_title(LABEL[k][1])
        ax.grid(axis="y", alpha=0.3)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("AUROC（交差検証の平均）")
    axes[2].set_ylabel("AUROC（交差検証の平均）")
    axes[0].set_ylim(0.65, 0.9)
    axes[0].legend(loc="lower left", fontsize=8, frameon=False)
    fig.suptitle("H-D 指先の力センサーの品質を落としたときの失敗予測の性能\n（実線＝関節角＋指先の力、点線＝関節角のみ。色は予測時刻）", fontsize=12)
    fig.text(0.01, 0.01, "出典: outputs/tables/p6_degrade_auroc.csv（P3 本番300回、ロジスティック回帰、5分割×5回）", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.03, 1, 0.94))
    fig.savefig(ROOT / "outputs/figures/p6_degrade.png", dpi=150)


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(ROOT / "outputs/tables/p6_degrade_auroc.csv"))
    else:
        main()
