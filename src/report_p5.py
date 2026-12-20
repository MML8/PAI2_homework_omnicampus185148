"""P5: H-C（接触信号による失敗予測）の図を作る。

入力: outputs/tables/p5_auroc.csv, p5_oof_scores.csv（src/predict.py の出力）, data/episodes/*.npz
出力: outputs/figures/p5_hc_auroc_vs_time.png, p5_hc_detection_by_class.png, p5_force_profiles.png
実行: .venv\\Scripts\\python.exe src/report_p5.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from classify import load_classes  # noqa: E402
from metrics import load_table  # noqa: E402
from predict import SENSOR_CHANNELS  # noqa: E402

FPS = 50
# 配色（dataviz 参照パレット。#257de0,#f47230,#00b894 を validate_palette.js で検証：全PASS、コントラストWARN→直接ラベルで補う）
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "sans-serif"], "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
})
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"
MODEL = "LR"  # 主に示すモデル（ロジスティック回帰）。RF の数値は p5_auroc.csv に併記
SETS = [  # (特徴量セット, 表示名, 色, 線種)
    ("J", "関節角のみ", ORANGE, "-"),
    ("J+S", "関節角＋指先接触力", BLUE, "-"),
    ("J+O", "参考：全接触ペア", GRAY, "--"),
]


def source(fig, text):
    fig.text(0.01, 0.01, f"出典: {text}", fontsize=7, color=INK2)


def phase_marks(ax, marks, y=0.02, va="bottom"):
    for t, lab in marks:
        ax.axvline(t, color=GRID, lw=1, zorder=0)
        ax.text(t, y, lab, transform=ax.get_xaxis_transform(), fontsize=7.5, color=INK2,
                ha="center", va=va, bbox=dict(fc="white", ec="none", pad=1))


def phase_times():
    df = load_table(300)
    ft = []
    for i in range(300):
        z = np.load(ROOT / "data" / "episodes" / f"ep{i:04d}.npz")
        g, c = list(z["contact_groups"]), z["contact"]
        on = (c[:, g.index("rfinger_peg"), 2] > 0) | (c[:, g.index("lfinger_socket"), 2] > 0)
        ft.append((np.argmax(on) + 1) / FPS if on.any() else np.nan)
    return [(float(np.nanmedian(ft)), "最初の指接触"), (float(df.t_ge2_s.median()), "両手で把持"),
            (float(df.t_ge3_s.median()), "ペグ–ソケット接触")]


def fig_auroc(auc: pd.DataFrame, marks):
    d = auc[auc.model == MODEL]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, col, ylab, target, tlab in [
        (axes[0], "auroc_mean", "AUROC（交差検証の平均）", 0.8, "判定基準 0.8"),
        (axes[1], "tpr_at_fpr", "失敗の検知率（誤報率≤10%の動作点）", None, None),
    ]:
        for s, lab, colr, ls in SETS:
            x = d[d.set == s].sort_values("t_s")
            ax.plot(x.t_s, x[col], color=colr, ls=ls, lw=2, marker="o", ms=5, zorder=3)
            if col == "auroc_mean":
                ax.fill_between(x.t_s, x[col] - x.auroc_sd, x[col] + x.auroc_sd, color=colr, alpha=0.10, lw=0)
            y_end = x[col].iloc[-1]
            off = {"J": -0.03, "J+S": 0.0, "J+O": 0.03}[s]
            ax.annotate(lab if ax is axes[0] else f"{y_end:.0%}", (x.t_s.iloc[-1], y_end), xytext=(8, off * 300),
                        textcoords="offset points", va="center", fontsize=8.5, color=INK)
        if target:
            ax.axhline(target, color=INK2, lw=1, ls=":")
            ax.text(2.0, target + 0.005, tlab, fontsize=8, color=INK2, va="bottom")
        phase_marks(ax, marks)
        ax.set_xlabel("予測する時刻 t [s]（この時刻までの信号だけを使う）")
        ax.set_ylabel(ylab)
        ax.set_xlim(1.7, 7.3 if ax is axes[1] else 7.3)
        ax.set_xticks(sorted(d.t_s.unique()))
    axes[0].set_ylim(0.5, 1.0)
    axes[1].set_ylim(0, 1.0)
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_title("(a) 失敗と成功の識別性能（AUROC）", loc="left", fontsize=11, color=INK)
    axes[1].set_title("(b) 誤報率10%以下での失敗の検知率", loc="left", fontsize=11, color=INK)
    fig.subplots_adjust(left=0.07, right=0.86, wspace=0.62, bottom=0.17, top=0.88)
    n7 = d[d.t_s == 7].iloc[0]
    source(fig, f"outputs/tables/p5_auroc.csv（ロジスティック回帰、5分割×5回、色の帯＝交差検証25回のばらつき（±1標準偏差））。各tでまだ成功していない"
                f"エピソードが対象（t=7sは失敗{n7.n_fail}・成功{n7.n_succ}）。\n縦線=各工程に到達した時刻の中央値。灰破線＝物体同士の接触（ペグ–ソケット等）も使う参考値（実機のセンサーでは測れない）")
    fig.savefig(FIG / "p5_hc_auroc_vs_time.png", dpi=160)
    plt.close(fig)


def fig_by_class(oof: pd.DataFrame, marks):
    o = oof[(oof.model == MODEL) & (oof.y == 1)].copy()
    o["grp"] = o.cls.map({"A2": "把持ミス（A2）", "C2": "挿入詰まり（C2）", "B1": "落下（B1+C1）", "C1": "落下（B1+C1）"})
    o = o.dropna(subset=["grp"])
    r = o.groupby(["grp", "set", "t_s"]).agg(n=("alarm", "size"), rate=("alarm", "mean")).reset_index()
    groups = ["把持ミス（A2）", "挿入詰まり（C2）", "落下（B1+C1）"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
    for ax, g in zip(axes, groups):
        for s, lab, colr, ls in SETS[:2]:
            x = r[(r.grp == g) & (r.set == s)].sort_values("t_s")
            ax.plot(x.t_s, x.rate, color=colr, ls=ls, lw=2, marker="o", ms=5)
            ax.lines[-1].set_label(lab)
        n = int(r[(r.grp == g)].n.max())
        ax.set_title(f"{g}  n={n}", loc="left", fontsize=10.5, color=INK)
        phase_marks(ax, marks)
        ax.set_xticks(sorted(r.t_s.unique()))
        ax.set_xlabel("予測する時刻 t [s]")
        ax.set_ylim(0, 1.08)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes[0].set_ylabel("検知率（誤報率≤10%）")
    axes[1].legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.07, right=0.98, wspace=0.12, bottom=0.2, top=0.86)
    source(fig, "outputs/tables/p5_oof_scores.csv（ロジスティック回帰、しきい値は各tで全体の誤報率≤10%に設定）。"
                "失敗の種類は src/classify.py（P4）")
    fig.savefig(FIG / "p5_hc_detection_by_class.png", dpi=160)
    plt.close(fig)


def fig_force(cls: pd.DataFrame, marks):
    groups = [("S", "成功", BLUE), ("A2", "把持ミス", ORANGE), ("C2", "挿入詰まり", AQUA)]
    T = 400
    t = (np.arange(T) + 1) / FPS
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0), sharey=True)
    for ax, ch, title in [(axes[0], "Rfinger", "右指（peg を持つ側）の法線力"),
                          (axes[1], "Lfinger", "左指（socket を持つ側）の法線力")]:
        for cl, lab, colr in groups:
            eps = cls[cls.cls == cl].ep.values
            M = np.full((len(eps), T), np.nan)
            for j, i in enumerate(eps):
                z = np.load(ROOT / "data" / "episodes" / f"ep{i:04d}.npz")
                g, c = list(z["contact_groups"]), z["contact"]
                f = c[:, [g.index(x) for x in SENSOR_CHANNELS[ch]], 0].sum(1)
                M[j, :len(f)] = np.clip(f, 0, 1000)
            alive = (~np.isnan(M)).sum(0)
            med = np.where(alive >= 10, np.nanmedian(M, 0), np.nan)
            q1 = np.where(alive >= 10, np.nanpercentile(M, 25, 0), np.nan)
            q3 = np.where(alive >= 10, np.nanpercentile(M, 75, 0), np.nan)
            ax.fill_between(t, q1 + 0.1, q3 + 0.1, color=colr, alpha=0.15, lw=0)
            ax.plot(t, med + 0.1, color=colr, lw=1.8)
            ax.lines[-1].set_label(f"{lab}（n={len(eps)}）")
        ax.set_yscale("log")
        ax.set_ylim(0.1, 2000)
        ax.set_xlim(0, 8.2)
        phase_marks(ax, marks, y=0.98, va="top")
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.set_xlabel("時刻 [s]")
    axes[0].set_ylabel("法線力 [N]（対数）")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, 0.9), frameon=False, fontsize=8.5)
    fig.subplots_adjust(left=0.08, right=0.97, wspace=0.1, bottom=0.18, top=0.88)
    source(fig, "data/episodes/ep0000-0299.npz（線=中央値、帯=四分位範囲。対数表示のため +0.1 N。1000 N で頭打ち。成功は終了後に除外し、残り10本未満の区間は描かない）")
    fig.savefig(FIG / "p5_force_profiles.png", dpi=160)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    auc = pd.read_csv(TAB / "p5_auroc.csv")
    oof = pd.read_csv(TAB / "p5_oof_scores.csv")
    cls = load_classes()
    marks = phase_times()
    print("工程の中央値時刻:", [(round(a, 2), b) for a, b in marks])
    fig_auroc(auc, marks)
    fig_by_class(oof, marks)
    fig_force(cls, marks)
    print("saved:", [p.name for p in FIG.glob("p5_*.png")])


if __name__ == "__main__":
    main()
