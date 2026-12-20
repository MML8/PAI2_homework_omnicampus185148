"""P4: H-A（受入試験指標）と H-B（失敗フェーズ分類）の表と図を作る。

入力: data/episodes/ep0000-0299.npz（src/metrics.py, src/classify.py 経由）
出力: outputs/tables/p4_ha_metrics.csv, outputs/figures/p4_*.png
実行: .venv\\Scripts\\python.exe src/report_p4.py
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from classify import CLASSES, load_classes  # noqa: E402
from metrics import load_table, wilson  # noqa: E402

N = 300
FPS = 50
EP_S = 400 / FPS  # 失敗エピソードは 8 秒の時間切れ
PUBLISHED = 0.206  # モデルカード本文（500回）
REQ_SUCCESS = 0.999  # 現場要求（99.9%）

# 配色（dataviz 参照パレット、validate_palette.js で検証済み）
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Yu Gothic", "Meiryo", "sans-serif"], "font.size": 10,
    "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
})
FIG = ROOT / "outputs" / "figures"
TAB = ROOT / "outputs" / "tables"


def source(fig, text):
    fig.text(0.01, 0.01, f"出典: {text}", fontsize=7, color=INK2)


def ha_metrics(df: pd.DataFrame) -> pd.DataFrame:
    n, k = len(df), int(df.success.sum())
    p = k / n
    lo, hi = wilson(k, n)
    f_lo, f_hi = wilson(n - k, n)
    cyc = df.cycle_s.dropna()
    total_time = df.cycle_s.fillna(EP_S).sum()  # 成功はサイクルタイム、失敗は 8 秒（リセット時間は含めない）
    req_int = 100 * (1 - REQ_SUCCESS)
    rows = [
        ("試行数", n, "回", ""),
        ("成功数", k, "回", ""),
        ("公表成功率（モデルカード, 500回）", 100 * PUBLISHED, "%", "参考：元論文 20%"),
        ("成功率（＝初回成功率）", 100 * p, "%", f"95%CI {100*lo:.1f}–{100*hi:.1f}%。各初期配置で1回だけ試行するため初回成功率と同義"),
        ("10回連続成功の確率", 100 * p ** 10, "%", "p^10"),
        ("100回あたり介入回数", 100 * (1 - p), "回/100回", f"95%CI {100*f_lo:.1f}–{100*f_hi:.1f}。失敗＝人がリセット"),
        ("現場要求の介入回数（99.9%）", req_int, "回/100回", ""),
        ("要求との差（桁）", math.log10(100 * (1 - p) / req_int), "桁", "log10(実測/要求)"),
        ("平均介入間隔（MCBI）", 1 / (1 - p), "サイクル", "1/(1-p)"),
        ("サイクルタイム P50（成功のみ）", float(cyc.quantile(0.5)), "秒", "報酬4到達まで"),
        ("サイクルタイム P95（成功のみ）", float(cyc.quantile(0.95)), "秒", ""),
        ("実効サイクルタイム（失敗込み）", total_time / k, "秒/成功1回", "失敗は8秒で計上、リセット時間は除く"),
        ("99.9%を95%信頼で示すのに要る連続成功数", math.ceil(math.log(0.05) / math.log(REQ_SUCCESS)), "回", "失敗0回の場合（3の法則）"),
    ]
    return pd.DataFrame(rows, columns=["指標", "値", "単位", "注記"])


def fig_ha(df: pd.DataFrame):
    n, k = len(df), int(df.success.sum())
    p = k / n
    lo, hi = wilson(k, n)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"wspace": 0.6})
    # 左：成功率
    labels = ["公表値\n（モデルカード）", "本研究\n300回", "現場導入水準"]
    vals = [100 * PUBLISHED, 100 * p, 100 * REQ_SUCCESS]
    cols = [GRAY, BLUE, INK2]
    y = np.arange(3)[::-1]
    ax1.barh(y, vals, color=cols, height=0.5)
    ax1.errorbar(100 * p, y[1], xerr=[[100 * (p - lo)], [100 * (hi - p)]], color=INK, capsize=4, lw=1.2)
    ends = [vals[0], 100 * hi, vals[2]]  # 本研究はエラーバーの右端の外に書く
    for yi, v, e in zip(y, vals, ends):
        ax1.text(e + 1.5, yi, f"{v:.1f}%", va="center", color=INK, fontsize=10)
    ax1.set_yticks(y, labels)
    ax1.set_xlim(0, 115)
    ax1.set_xlabel("成功率 [%]（エラーバー＝95%信頼区間）")
    ax1.set_title("(a) 成功率：公表値・本研究・現場導入水準", loc="left", color=INK, fontsize=11)
    # 右：介入回数（対数）
    v2 = [100 * (1 - p), 100 * (1 - REQ_SUCCESS)]
    y2 = np.arange(2)[::-1]
    ax2.barh(y2, v2, color=[BLUE, INK2], height=0.5)
    ax2.set_xscale("log")
    ax2.set_xlim(0.03, 400)
    for yi, v in zip(y2, v2):
        ax2.text(v * 1.25, yi, f"{v:.1f}" if v >= 1 else f"{v:.1f}", va="center", color=INK)
    ax2.set_yticks(y2, ["本研究\n300回", "現場導入水準\n（99.9%）"])
    ax2.set_xlabel("100回あたりの介入回数（対数）")
    gap = math.log10(v2[0] / v2[1])
    ax2.set_title(f"(b) 介入回数：現場導入水準と約{gap:.1f}桁の差", loc="left", color=INK, fontsize=11)
    source(fig, "data/episodes/ep0000-0299.npz（src/report_p4.py）、公表値＝lerobot/act_aloha_sim_insertion_human モデルカード")
    fig.subplots_adjust(bottom=0.25, left=0.12, right=0.97)
    fig.savefig(FIG / "p4_ha_reliability_gap.png", dpi=200)
    plt.close(fig)


def fig_cycle(df: pd.DataFrame):
    cyc = df.cycle_s.dropna()
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bins = np.arange(np.floor(cyc.min() * 4) / 4, 8.25, 0.25)
    ax.hist(cyc, bins=bins, color=BLUE, edgecolor="white", linewidth=2)
    for q, name in [(0.5, "P50"), (0.95, "P95")]:
        v = cyc.quantile(q)
        ax.axvline(v, color=INK, lw=1, ls="--")
        ax.text(v, ax.get_ylim()[1] * 0.95, f" {name} {v:.2f}秒", color=INK, va="top", fontsize=9)
    ax.axvline(8.0, color=INK2, lw=1)
    ax.text(8.0, ax.get_ylim()[1] * 0.6, " 打ち切り\n 8秒", color=INK2, fontsize=8, va="top")
    ax.set_xlabel("サイクルタイム（報酬4到達まで）[秒]")
    ax.set_ylabel("成功エピソード数")
    ax.set_title(f"成功時のサイクルタイム分布（n={len(cyc)}）", loc="left", color=INK, fontsize=11)
    source(fig, "data/episodes/*.npz の first_step_ge（src/report_p4.py）")
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(FIG / "p4_ha_cycle_time.png", dpi=200)
    plt.close(fig)


def fig_stage_funnel(df: pd.DataFrame):
    names = ["両手が触れた\n（報酬≥1）", "両手で把持し浮かせた\n（報酬≥2）", "peg–socket 接触\n（報酬≥3）", "挿入成功\n（報酬4）"]
    cnt = [int((df.max_reward >= k).sum()) for k in range(1, 5)]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    y = np.arange(4)[::-1]
    ax.barh(y, cnt, color=BLUE, height=0.55)
    for yi, c in zip(y, cnt):
        ax.text(c + 3, yi, f"{c}（{100*c/len(df):.0f}%）", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, names)
    ax.set_xlim(0, len(df) * 1.2)
    ax.set_xlabel(f"到達したエピソード数（全{len(df)}回）")
    ax.set_title("各工程への到達数（報酬段階）", loc="left", color=INK, fontsize=11)
    source(fig, "data/episodes/*.npz の max_reward（src/report_p4.py）")
    fig.subplots_adjust(left=0.27, bottom=0.22)
    fig.savefig(FIG / "p4_stage_funnel.png", dpi=200)
    plt.close(fig)


def fig_hb(cl: pd.DataFrame):
    fail = cl[~cl.success]
    order = ["A1", "A2", "B1", "B2", "C1", "C2", "X"]
    cnt = [int((fail.cls == k).sum()) for k in order]
    color = {"接触": BLUE, "自由空間": ORANGE, "シミュレーション": GRAY}
    cols = [color[CLASSES[k][1]] for k in order]
    phase = {"A": "把持", "B": "搬送", "C": "挿入", "X": "—"}
    labels = [f"{phase[k[0]]}：{CLASSES[k][0]}" for k in order]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    y = np.arange(len(order))[::-1]
    ax.barh(y, cnt, color=cols, height=0.6)
    for yi, c in zip(y, cnt):
        ax.text(c + 1.5, yi, f"{c}（{100*c/len(fail):.0f}%）", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, labels)
    ax.set_xlim(0, max(cnt) * 1.25)
    ax.set_xlabel(f"失敗エピソード数（全{len(fail)}件）")
    by = fail.phase_type.value_counts()
    ax.set_title(f"失敗の分類：接触工程 {by.get('接触',0)}件（{100*by.get('接触',0)/len(fail):.0f}%）／自由空間 {by.get('自由空間',0)}件",
                 loc="left", color=INK, fontsize=11)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=color[t], label=t) for t in ["接触", "自由空間", "シミュレーション"]],
              loc="center right", frameon=False, fontsize=9)
    source(fig, "outputs/tables/p4_failure_classes_by_episode.csv（src/classify.py のルール分類）")
    fig.subplots_adjust(left=0.3, bottom=0.2)
    fig.savefig(FIG / "p4_hb_failure_classes.png", dpi=200)
    plt.close(fig)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    df = load_table(N)
    assert len(df) == N, len(df)
    m = ha_metrics(df)
    m.to_csv(TAB / "p4_ha_metrics.csv", index=False, encoding="utf-8-sig")
    print(m.to_string(index=False, float_format=lambda x: f"{x:.3g}"))
    cl = load_classes(N)
    fig_ha(df)
    fig_cycle(df)
    fig_stage_funnel(df)
    fig_hb(cl)
    print("figures:", sorted(p.name for p in FIG.glob("p4_*.png")))


if __name__ == "__main__":
    main()
