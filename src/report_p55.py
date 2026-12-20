"""P5.5: H-E（把持の力制御による失敗回復）の図を作る。

入力: outputs/tables/p55_he_summary.csv, p55_he_by_episode.csv（src/compare_he.py の出力）,
      data/he_base600/*.npz, data/he_recover600/*.npz
出力: outputs/figures/p55_he_success.png, p55_he_grasp_funnel.png, p55_he_force_example.png
実行: .venv\\Scripts\\python.exe src/report_p55.py [--ep 7]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG, TAB = ROOT / "outputs" / "figures", ROOT / "outputs" / "tables"
FPS = 50
# 配色（dataviz 参照パレット、validate_palette.js で検証済み。コントラストWARN→値ラベルを直接付けて補う）
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "sans-serif"], "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
})
COND = [("方策のみ（再実行）", "方策のみ", ORANGE), ("回復コントローラ", "＋把持時のアドミッタンス制御", BLUE)]


def source(fig, text):
    fig.text(0.01, 0.01, f"出典: {text}", fontsize=7, color=INK2)


def fig_success(summ: pd.DataFrame, tests: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    w = 0.36
    for j, lim in enumerate(["8s", "12s"]):
        for i, (key, lab, col) in enumerate(COND):
            r = summ[(summ.limit == lim) & (summ.condition == key)].iloc[0]
            x = j + (i - 0.5) * w
            ax.bar(x, r.success_rate, w - 0.02, color=col, label=lab if j == 0 else None)
            ax.errorbar(x, r.success_rate, yerr=[[r.success_rate - r.ci_lo], [r.ci_hi - r.success_rate]],
                        color=INK2, capsize=3, lw=1)
            ax.text(x, r.ci_hi + 0.012, f"{r.success_rate:.1%}\n({r.successes}/{r.n})", ha="center", va="bottom",
                    fontsize=8.5, color=INK)
        t = tests[(tests.limit == lim) & tests.comparison.str.startswith("回復")].iloc[0]
        ax.text(j, -0.075, f"片方だけ成功：方策のみ {t.base_only} / 制御あり {t.treat_only}（McNemar p={t.mcnemar_p:.3f}）",
                ha="center", va="top", fontsize=8, color=INK2, transform=ax.get_xaxis_transform())
    ax.set_xticks([0, 1], ["時間上限 8 秒（従来どおり）", "時間上限 12 秒（制御による動作時間を許容）"])
    ax.tick_params(axis="x", pad=22)
    ax.set_ylabel("成功率（95%信頼区間）")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, max(summ.ci_hi) + 0.12)
    ax.legend(frameon=False, loc="upper left")
    ax.set_title("同じ300個の初期配置での成功率", loc="left", fontsize=11, color=INK)
    noise = tests[tests.comparison.str.startswith("ノイズ")].iloc[0]
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.27, top=0.9)
    source(fig, "outputs/tables/p55_he_summary.csv, p55_he_tests.csv。\n参考：方策のみを同条件で再実行しただけでも"
                f"8秒の成否が {noise.base_only + noise.treat_only} 件反転（P3 との比較、GPU推論の数値誤差）")
    fig.savefig(FIG / "p55_he_success.png", dpi=160)
    plt.close(fig)


def fig_funnel(ep: pd.DataFrame):
    """P3 で把持ミス（A2）だったエピソードが、各工程にどこまで到達したか。"""
    a2 = ep[ep.cls_p3 == "A2"]
    stages = [("把持（報酬2）", lambda d, c: d[f"{c}_maxr"] >= 2),
              ("peg–socket接触（報酬3）", lambda d, c: d[f"{c}_maxr"] >= 3),
              ("成功（12秒以内）", lambda d, c: d[f"{c}_12s"])]
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    w = 0.36
    for i, (pre, lab, col) in [(0, ("base", "方策のみ", ORANGE)), (1, ("rec", "＋把持時のアドミッタンス制御", BLUE))]:
        for j, (sname, f) in enumerate(stages):
            k = int(f(a2, pre).sum())
            x = j + (i - 0.5) * w
            ax.bar(x, k / len(a2), w - 0.02, color=col, label=lab if j == 0 else None)
            ax.text(x, k / len(a2) + 0.01, f"{k}", ha="center", va="bottom", fontsize=9, color=INK)
    ax.set_xticks(range(len(stages)), [s for s, _ in stages])
    ax.set_ylabel(f"到達した割合（n={len(a2)}）")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("方策のみで「把持ミス」だった初期配置は、把持時のアドミッタンス制御でどこまで進むか", loc="left", fontsize=10.5, color=INK)
    fig.subplots_adjust(left=0.11, right=0.97, bottom=0.16, top=0.9)
    source(fig, "outputs/tables/p55_he_by_episode.csv（分類は P3 本番の src/classify.py）")
    fig.savefig(FIG / "p55_he_grasp_funnel.png", dpi=160)
    plt.close(fig)


def fig_force(ep_no: int):
    fig, axes = plt.subplots(2, 1, figsize=(9, 5.2), sharex=True)
    for ax, (d, lab, col) in zip(axes, [("he_base600", "方策のみ", ORANGE), ("he_recover600", "＋把持時のアドミッタンス制御", BLUE)]):
        z = np.load(ROOT / "data" / d / f"ep{ep_no:04d}.npz")
        g, c = list(z["contact_groups"]), z["contact"]
        f = c[:, g.index("rfinger_peg"), 0] + c[:, g.index("rfinger_socket"), 0]
        t = (np.arange(len(f)) + 1) / FPS
        if "ctrl_mode" in z.files:
            mode = z["ctrl_mode"]
            on = z["ctrl_dx"] > 0.001  # 手先を 1 mm 以上逃がしている区間
            ax.fill_between(t, 0.1, 2000, where=on, color=BLUE, alpha=0.10, lw=0, step="mid")
            k = np.where(on)[0]
            if len(k):
                ax.text(t[k[0]], 1200, " 力制限で手先を逃がしている区間", fontsize=8, color=INK2, va="top")
        ax.plot(t, np.clip(f, 0, 1000) + 0.1, color=col, lw=1.4)
        r = z["reward"]
        for s, name, yy in [(2, "把持", 0.15), (3, "peg–socket接触", 0.6), (4, "成功", 2.4)]:
            hit = np.where(r >= s)[0]
            if len(hit):
                ax.axvline(t[hit[0]], color=INK2, lw=0.8, ls=":")
                ax.text(t[hit[0]], yy, f" {name}", fontsize=8, color=INK2, va="bottom",
                        bbox=dict(fc="white", ec="none", pad=0.5))
        ax.set_yscale("log")
        ax.set_ylim(0.1, 2000)
        ax.set_ylabel("右指–peg 法線力 [N]")
        ax.set_title(f"{lab}（初期配置 seed={ep_no}）", loc="left", fontsize=10, color=INK)
    axes[1].set_xlabel("時刻 [s]")
    axes[1].set_xlim(0, 12)
    fig.subplots_adjust(left=0.1, right=0.97, bottom=0.12, top=0.93, hspace=0.3)
    source(fig, f"data/he_base600/ep{ep_no:04d}.npz, data/he_recover600/ep{ep_no:04d}.npz（+0.1 N して対数表示、1000 N で頭打ち）")
    fig.savefig(FIG / "p55_he_force_example.png", dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ep", type=int, default=None, help="力の時系列を示すエピソード（既定：A2→回復成功の最初の1件）")
    a = ap.parse_args()
    summ = pd.read_csv(TAB / "p55_he_summary.csv")
    tests = pd.read_csv(TAB / "p55_he_tests.csv")
    ep = pd.read_csv(TAB / "p55_he_by_episode.csv")
    fig_success(summ, tests)
    fig_funnel(ep)
    if a.ep is None:
        cand = ep[(ep.cls_p3 == "A2") & ep.rec_12s & ~ep.base_12s]
        cand = cand if len(cand) else ep[(ep.cls_p3 == "A2") & (ep.rec_maxr >= 3)]
        a.ep = int(cand.ep.iloc[0])
    fig_force(a.ep)
    print("example ep", a.ep, "saved:", [p.name for p in FIG.glob("p55_*.png")])


if __name__ == "__main__":
    main()
