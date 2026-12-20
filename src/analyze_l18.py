"""H-F 段階①の解析：L18 直交表の SN 比・要因効果・分散分析（寄与率）・最適水準の推定。

SN 比（成否データ用の Ω 変換）: SN = 10·log10(p/(1−p)) [dB]、p は (成功数+0.5)/(試行数+1) で 0/1 を避ける。
寄与率 ρ: 各因子の平方和（SN の水準平均の偏差から）÷ 全平方和。誤差は L18 の空き自由度（2）。
補助解析：エピソード単位のロジスティック回帰（因子を水準ダミー化、初期配置シードを固定効果として共通化しない単純版）。
出力: outputs/tables/p57_l18_rows.csv, p57_l18_effects.csv, p57_l18_anova.csv, p57_l18_opt.json
      outputs/figures/p57_l18_effects.png
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from make_l18 import FACTORS, to_params  # noqa: E402

RES = ROOT / "outputs" / "search" / "l18"
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "MS Gothic", "sans-serif"]
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"


def sn(k, n):
    p = (k + 0.5) / (n + 1)
    return 10 * np.log10(p / (1 - p))


def inv_sn(s):
    return 1 / (1 + 10 ** (-s / 10))


def load():
    recs = []
    for f in RES.glob("w*.jsonl"):
        recs += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(recs)


def main():
    df = load()
    design = pd.read_csv(RES / "design.csv")
    # 全条件がそろっているシードだけを使う（途中結果でも条件間が同じ初期配置で比べられる）
    conds = list(design["cond"]) + ["base", "he"]
    full = df.groupby("seed")["cond"].nunique()
    seeds = full[full == len(conds)].index
    df = df[df["seed"].isin(seeds)]
    n_seed = len(seeds)
    g = df.groupby("cond")["success"].agg(["sum", "count"]).rename(columns={"sum": "k", "count": "n"})
    g["p"] = g["k"] / g["n"]
    g["SN"] = sn(g["k"], g["n"])
    rows = design.merge(g, left_on="cond", right_index=True)
    TAB.mkdir(parents=True, exist_ok=True)
    rows.drop(columns=["params"]).to_csv(TAB / "p57_l18_rows.csv", index=False, encoding="utf-8")

    names = [f[0] for f in FACTORS]
    mean_sn = rows["SN"].mean()
    eff, anova = [], []
    ss_total = ((rows["SN"] - mean_sn) ** 2).sum()
    for name, vals, desc in FACTORS:
        lv = rows.groupby(name).agg(SN=("SN", "mean"), p=("p", "mean"), m=("SN", "size"))
        ss = (lv["m"] * (lv["SN"] - mean_sn) ** 2).sum()
        anova.append(dict(factor=name, desc=desc, dof=len(vals) - 1, SS=ss))
        for l, r in lv.iterrows():
            eff.append(dict(factor=name, desc=desc, level=int(l), value=str(vals[int(l) - 1]), SN=r["SN"], p=r["p"]))
    eff = pd.DataFrame(eff)
    anova = pd.DataFrame(anova)
    ss_err = ss_total - anova["SS"].sum()
    anova.loc[len(anova)] = dict(factor="error", desc="誤差（空き列）", dof=17 - anova["dof"].sum(), SS=ss_err)
    anova["rho_pct"] = 100 * anova["SS"] / ss_total
    eff.to_csv(TAB / "p57_l18_effects.csv", index=False, encoding="utf-8")
    anova.to_csv(TAB / "p57_l18_anova.csv", index=False, encoding="utf-8")

    # 最適水準と工程平均の推定（寄与率の大きい因子だけで加法モデル、残りはプール）
    a2 = anova[anova["factor"] != "error"].sort_values("rho_pct", ascending=False)
    strong = list(a2[a2["rho_pct"] >= 5.0]["factor"])
    opt = {}
    pred = mean_sn
    for name, vals, _ in FACTORS:
        e = eff[eff["factor"] == name].set_index("level")
        best = int(e["SN"].idxmax())
        opt[name] = vals[best - 1]
        if name in strong:
            pred += e.loc[best, "SN"] - mean_sn
    out = dict(n_seed=int(n_seed), mean_SN=float(mean_sn), strong_factors=strong,
               opt_levels={k: (v if not isinstance(v, (np.bool_,)) else bool(v)) for k, v in opt.items()},
               opt_params=to_params(opt), pred_SN=float(pred), pred_p=float(inv_sn(pred)),
               base_p=float(g.loc["base", "p"]), he_p=float(g.loc["he", "p"]),
               best_row=rows.sort_values("SN").iloc[-1]["cond"], best_row_p=float(rows["p"].max()))
    (TAB / "p57_l18_opt.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(rows[["cond", *names, "k", "n", "p", "SN"]].to_string(index=False))
    print(anova.round(2).to_string(index=False))
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))

    # 要因効果図（成功率 %, 各因子の水準平均）。比較線：方策のみ・P5.5
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 8, figsize=(17, 4.6), sharey=True)
    ylo = 0
    for ax, (name, vals, desc) in zip(axes, FACTORS):
        e = eff[eff["factor"] == name]
        ax.plot(range(len(e)), 100 * e["p"], "-o", color=BLUE, lw=2, ms=8)
        ax.axhline(100 * g.loc["base", "p"], color=GRAY, lw=1, ls="--")
        ax.axhline(100 * g.loc["he", "p"], color=ORANGE, lw=1, ls=":")
        TICK = {"chunk100": "チャンク100", "chunk25": "チャンク25", "te": "時間アンサンブル", "False": "なし", "True": "あり"}
        ax.set_xticks(range(len(e)), [TICK.get(str(v), str(v)) for v in e["value"]], fontsize=8, rotation=20)
        rho = float(anova.set_index("factor").loc[name, "rho_pct"])
        ax.set_title(desc.replace("（", "\n（").replace("の", "の\n", 1) if len(desc) > 9 else desc, fontsize=8.5)
        ax.text(0.5, 0.03, f"寄与率 {rho:.0f}%", transform=ax.transAxes, ha="center", va="bottom", fontsize=9, color="#333")
        ax.grid(axis="y", color="#e6e6e6")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("成功率（8秒以内, %）\n各水準の平均")
    axes[-1].text(1.02, 100 * g.loc["base", "p"], "方策のみ", transform=axes[-1].get_yaxis_transform(), color="#555", fontsize=8, va="center")
    axes[-1].text(1.02, 100 * g.loc["he", "p"], "＋把持時のアドミッタンス制御", transform=axes[-1].get_yaxis_transform(), color="#555", fontsize=8, va="center")
    fig.suptitle(f"H-F 直交表実験（L18）：因子の水準ごとの平均成功率（各条件 {n_seed} 回、探索用の初期配置）", fontsize=11)
    fig.text(0.01, 0.01, "出典: outputs/search/l18/w*.jsonl → src/analyze_l18.py", fontsize=7, color="#777")
    fig.tight_layout(rect=(0, 0.03, 0.97, 0.95))
    fig.savefig(FIG / "p57_l18_effects.png", dpi=150)


if __name__ == "__main__":
    main()
