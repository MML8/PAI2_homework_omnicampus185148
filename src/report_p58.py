"""P5.8 図表：H-G（理論にもとづく挿入補助の探索）と H-H（有効要因の組み合わせ L18）。

入力: outputs/search/{calib_*, g1_dagger3, g2_*, hh_*}/w*.jsonl, outputs/search/hh_design.csv
出力:
  outputs/tables/p58_g_sweep.csv, outputs/figures/p58_g_sweep.png           （--part g）
  outputs/tables/p58_hh_rows.csv, p58_hh_effects.csv, p58_hh_anova.csv,
  outputs/tables/p58_hh_pred.json, outputs/figures/p58_hh_effects.png       （--part h）
  outputs/tables/p58_confirm.csv, p58_confirm_mcnemar.csv, p58_confirm_offsets.csv,
  outputs/figures/p58_confirm.png（--part c：未使用シード 8000–8299 の確認実験）, outputs/tables/p58_ensz.csv（追加検証 9000–9299）
実行: .venv\\Scripts\\python.exe src/report_p58.py --part g|h|c
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from make_l18_hh import FACTORS  # noqa: E402
from metrics import wilson as _wilson  # noqa: E402
from summ_runs import load  # noqa: E402

TAB, FIG = ROOT / "outputs/tables", ROOT / "outputs/figures"
plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
BLUE, ORANGE, GRAY = "#4C72B0", "#DD8452", "#999999"
CLEAR = 8.0  # 棒と筒のすきま [mm]（上下左右とも）


def wilson(k, n):
    lo, hi = _wilson(k, n)
    return lo * 100, hi * 100


def part_g():
    spec = [  # (モデル, フォルダ, cond, 表示名, 種類)
        ("DAgger第3回", "calib_dagger3", "pol", "方策のみ", "base"),
        ("DAgger第3回", "g2_dagger3", "z3", "位置補正 下 3mm", "g1"),
        ("DAgger第3回", "g1_dagger3", "z4", "位置補正 下 4mm", "g1"),
        ("DAgger第3回", "g2_dagger3", "z5", "位置補正 下 5mm", "g1"),
        ("DAgger第3回", "g1_dagger3", "z6", "位置補正 下 6mm", "g1"),
        ("DAgger第3回", "g1_dagger3", "z8", "位置補正 下 8mm", "g1"),
        ("DAgger第3回", "g1_dagger3", "z10", "位置補正 下 10mm", "g1"),
        ("DAgger第3回", "g2_dagger3", "z4adm", "位置補正 4mm＋挿入時アドミッタンス", "g2"),
        ("DAgger第3回", "g2_dagger3", "z4jam", "位置補正 4mm＋再挿入動作", "g3"),
        ("DAgger第1回", "calib_dagger1", "pol", "方策のみ", "base"),
        ("DAgger第1回", "g2_dagger1", "y2", "位置補正 横 2mm", "g1"),
        ("DAgger第1回", "g2_dagger1", "y4", "位置補正 横 4mm", "g1"),
        ("DAgger第1回", "g2_dagger1", "y6", "位置補正 横 6mm", "g1"),
        ("DAgger第1回", "g2_dagger1", "y4adm", "位置補正 横4mm＋挿入時アドミッタンス", "g2"),
        ("DAgger第1回", "g2_dagger1", "y4jam", "位置補正 横4mm＋再挿入動作", "g3"),
    ]
    cache, rows = {}, []
    for model, d, c, lab, kind in spec:
        df = cache.setdefault(d, load(d))
        g = df[df.cond == c]
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        rows.append(dict(model=model, src=d, cond=c, label=lab, kind=kind, n=n, success=k, rate=k / n * 100, lo=lo, hi=hi))
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "p58_g_sweep.csv", index=False, float_format="%.2f", encoding="utf-8")
    print(t[["model", "label", "n", "rate", "lo", "hi"]].round(1).to_string(index=False))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw=dict(width_ratios=[9, 6]))
    col = dict(base=GRAY, g1=BLUE, g2=ORANGE, g3="#55A868")
    for ax, model in zip(axes, ["DAgger第3回", "DAgger第1回"]):
        s = t[t.model == model].reset_index(drop=True)
        x = np.arange(len(s))
        ax.bar(x, s.rate, color=[col[k] for k in s.kind], width=0.7)
        ax.errorbar(x, s.rate, yerr=[s.rate - s.lo, s.hi - s.rate], fmt="none", ecolor="#333", lw=1, capsize=3)
        for i, r in s.iterrows():
            ax.text(i, r.hi + 1.5, f"{r.rate:.0f}%", ha="center", fontsize=9)
        ax.axhline(s.rate[0], color=GRAY, ls="--", lw=1)
        ax.set_xticks(x, s.label, rotation=40, ha="right", fontsize=9)
        ax.set_ylim(0, 105)
        ax.set_ylabel("成功率 [%]（各100回、95%信頼区間）")
        miss = "上ずれ" if "3" in model else "横ずれ"
        ax.set_title(f"{model}（失敗の主因＝{miss}）")
        ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=col[k], label=l) for k, l in
                            [("base", "方策のみ"), ("g1", "位置補正（運動学）"), ("g2", "＋挿入時のアドミッタンス制御"), ("g3", "＋再挿入動作")]],
               frameon=False, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, 0.03))
    fig.suptitle("H-G：位置補正（運動学）は成功率を上げ、挿入時のアドミッタンス制御は下げ、再挿入動作は変えなかった", fontsize=12)
    fig.text(0.01, 0.01, "出典: outputs/search/{calib_*,g1_dagger3,g2_*}/w*.jsonl → outputs/tables/p58_g_sweep.csv（探索用シード1000–1099）", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    fig.savefig(FIG / "p58_g_sweep.png", dpi=150)


def omega(p):
    p = np.clip(p, 0.005, 0.995)
    return -10 * np.log10(1 / p - 1)


def inv_omega(sn):
    return 1 / (1 + 10 ** (-sn / 10))


TITLE = dict(A_exec="実行方式", B_policy="方策（ens＝2モデル平均）", C_z="位置補正 下", D_y="位置補正 横",
             E_jam="再挿入動作の下げ量", F_rec="把持時のアドミッタンス制御", G_grip="右グリッパの締め込み")


def part_h():
    des = pd.read_csv(ROOT / "outputs/search/hh_design.csv")
    df = pd.concat([load(f"hh_{p}") for p in ["d1", "d3", "ens"]], ignore_index=True)
    rate = df.groupby("cond").success.agg(["mean", "size"]).rename(columns={"mean": "p", "size": "n"})
    des = des.merge(rate, left_on="cond", right_index=True)
    des["SN"] = omega(des.p)
    des.to_csv(TAB / "p58_hh_rows.csv", index=False, float_format="%.4f", encoding="utf-8")
    print(des[["cond", "policy", "p", "n", "SN"]].round(3).to_string(index=False))
    m = des.SN.mean()
    eff, anova = [], []
    sst = ((des.SN - m) ** 2).sum()
    for name, vals, desc in FACTORS:
        g = des.groupby(name)
        ss = sum(len(x) * (x.SN.mean() - m) ** 2 for _, x in g)
        anova.append(dict(factor=name, desc=desc, dof=len(vals) - 1, SS=ss))
        for l, x in g:
            eff.append(dict(factor=name, desc=desc, level=l, value=str(vals[l - 1]), SN=x.SN.mean(), p=x.p.mean()))
    eff, anova = pd.DataFrame(eff), pd.DataFrame(anova)
    anova["rho_pct"] = anova.SS / sst * 100
    eff.to_csv(TAB / "p58_hh_effects.csv", index=False, float_format="%.4f", encoding="utf-8")
    anova.to_csv(TAB / "p58_hh_anova.csv", index=False, float_format="%.4f", encoding="utf-8")
    print(anova.round(2).to_string(index=False))
    # 交互作用（方策 × G1）：L18 では完全には分離できないため、各セルの平均を記述的に示す
    for f in ["C_z", "D_y", "A_exec"]:
        print(des.pivot_table(index="B_policy", columns=f, values="p", aggfunc="mean").round(3))
    # 加法モデルによる最良組み合わせの予測（寄与の大きい因子のみ。誤差列 H より小さい因子は使わない）
    err = anova.loc[anova.factor == "H_err", "SS"].iloc[0] / 2
    best, sn_pred = {}, m
    for _, a in anova[anova.factor != "H_err"].iterrows():
        e = eff[eff.factor == a.factor].sort_values("SN", ascending=False).iloc[0]
        best[a.factor] = dict(level=int(e.level), value=e.value)
        if a.SS / a.dof > err:
            sn_pred += e.SN - m
    pred = dict(best=best, sn_mean=m, sn_pred=sn_pred, p_pred=inv_omega(sn_pred), err_ms=err)
    (TAB / "p58_hh_pred.json").write_text(json.dumps(pred, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(pred, ensure_ascii=False, indent=1))
    fig, axes = plt.subplots(1, 7, figsize=(15, 3.8), sharey=True)
    for ax, (name, vals, desc) in zip(axes, FACTORS[:7]):
        e = eff[eff.factor == name]
        ax.plot(range(len(e)), e.p * 100, "o-", color=BLUE, lw=2, ms=7)
        mm = name in ("C_z", "D_y", "E_jam")
        ax.set_xticks(range(len(e)), [f"{v * 1000:g}" if mm else str(v) for v in vals], fontsize=8)
        if mm:
            ax.set_xlabel("[mm]", fontsize=8)
        rho = anova.loc[anova.factor == name, "rho_pct"].iloc[0]
        ax.set_title(f"{TITLE[name]}\n寄与率 {rho:.0f}%", fontsize=9)
        ax.axhline(des.p.mean() * 100, color=GRAY, ls="--", lw=1)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("水準ごとの平均成功率 [%]")
    fig.suptitle("H-H 直交表実験（L18）：因子の水準ごとの平均成功率（各行100回、探索用の初期配置）", fontsize=11)
    fig.text(0.01, 0.01, "出典: outputs/search/hh_*/w*.jsonl → outputs/tables/p58_hh_effects.csv, p58_hh_anova.csv", fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(FIG / "p58_hh_effects.png", dpi=150)


def offsets(d: str, cond: str) -> pd.DataFrame:
    """接触した瞬間（報酬3に初めて到達）の、筒の座標系での棒の上下・左右ずれ [mm]。原因分析専用（制御には使わない）。"""
    import glob
    from analyze_insert import rel_pose
    rows = []
    for f in sorted(glob.glob(str(ROOT / f"outputs/search/{d}/npz/{cond}/*.npz"))):
        z = np.load(f)
        t3 = int(z["first_step_ge"][2])
        if t3 < 0:
            continue
        rel, _ = rel_pose(z["obj_pose"][t3 + 1])
        rows.append(dict(seed=int(z["seed"]), success=bool(z["success"]), dy_mm=rel[1] * 1000, dz_mm=rel[2] * 1000))
    return pd.DataFrame(rows)


def part_c():
    from scipy.stats import binomtest
    spec = [("conf58_d1", "pol", "DAgger第1回の方策"), ("conf58_ens", "ens", "2モデル平均（第1回＋第3回）"),
            ("conf58_ens", "ens_te", "2モデル平均＋時間アンサンブル"), ("conf58_ens", "best", "L18 の最良組み合わせ")]
    s = {}
    rows = []
    for d, c, lab in spec:
        g = load(d)
        g = g[g.cond == c].set_index("seed").sort_index()
        s[c] = g
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        ok = g[g.success]
        cyc = np.array([fg[3] for fg in ok.first_ge]) / 50
        rows.append(dict(cond=c, label=lab, n=n, k=k, rate=k / n * 100, lo=lo, hi=hi, interv_per100=(n - k) / n * 100,
                         p95_cycle_s=np.percentile(cyc, 95), median_cycle_s=np.median(cyc), sec_per_ep=g.sec.mean()))
    tab = pd.DataFrame(rows)

    def mcnemar(a, b):
        sa, sb = s[a].success, s[b].success
        i = sa.index.intersection(sb.index)
        gain, loss = int((sb[i] & ~sa[i]).sum()), int((~sb[i] & sa[i]).sum())
        return gain, loss, binomtest(gain, gain + loss).pvalue if gain + loss else 1.0

    cmp = []
    for a, b in [("pol", "ens"), ("pol", "ens_te"), ("pol", "best"), ("ens", "ens_te"), ("ens", "best"), ("ens_te", "best")]:
        g_, l_, p = mcnemar(a, b)
        cmp.append(dict(base=a, cond=b, gain=g_, loss=l_, p=p))
    cmp = pd.DataFrame(cmp)
    pred = json.loads((TAB / "p58_hh_pred.json").read_text(encoding="utf-8"))
    off = {k: offsets(d, c) for k, (d, c) in
           dict(d1=("calib_dagger1", "pol"), d3=("calib_dagger3", "pol"), ens=("conf58_ens", "ens")).items()}
    ost = []
    for k, o in off.items():
        inside = ((o.dz_mm.abs() < CLEAR) & (o.dy_mm.abs() < CLEAR)).mean() * 100
        ost.append(dict(policy=k, n=len(o), dz_mean=o.dz_mm.mean(), dz_sd=o.dz_mm.std(), dy_mean=o.dy_mm.mean(),
                        dy_sd=o.dy_mm.std(), inside_pct=inside, success_pct=o.success.mean() * 100))
    ost = pd.DataFrame(ost)
    tab.to_csv(TAB / "p58_confirm.csv", index=False, float_format="%.3f", encoding="utf-8")
    cmp.to_csv(TAB / "p58_confirm_mcnemar.csv", index=False, float_format="%.4g", encoding="utf-8")
    ost.to_csv(TAB / "p58_confirm_offsets.csv", index=False, float_format="%.3f", encoding="utf-8")
    pd.set_option("display.width", 200)
    print(tab.round(2).to_string(index=False))
    print(cmp.to_string(index=False))
    print(ost.round(2).to_string(index=False))
    # 追加検証：アンサンブル＋G1 下げ（新しいシード 9000-9299、アンサンブル単独も同じシードで再測定）
    z = load("p58_ensz")
    zb = z[z.cond == "ens"].set_index("seed").success
    zr = []
    for c in ["ens", "ens_z3", "ens_z5"]:
        sz = z[z.cond == c].set_index("seed").success
        i = sz.index.intersection(zb.index)
        g_, l_ = int((sz[i] & ~zb[i]).sum()), int((~sz[i] & zb[i]).sum())
        lo, hi = wilson(int(sz.sum()), len(sz))
        zr.append(dict(cond=c, n=len(sz), rate=sz.mean() * 100, lo=lo, hi=hi, gain_vs_ens=g_, loss_vs_ens=l_,
                       p=binomtest(g_, g_ + l_).pvalue if g_ + l_ else 1.0))
    zr = pd.DataFrame(zr)
    zr.to_csv(TAB / "p58_ensz.csv", index=False, float_format="%.4g", encoding="utf-8")
    print(zr.round(3).to_string(index=False))
    print(f"加法モデルの予測 {pred['p_pred'] * 100:.1f}% → 実測 {tab.loc[tab.cond == 'best', 'rate'].iloc[0]:.1f}%")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw=dict(width_ratios=[1.1, 1]))
    ax = axes[0]
    x = np.arange(len(tab))
    ax.bar(x, tab.rate, color=[GRAY, BLUE, BLUE, BLUE], width=0.6)
    ax.errorbar(x, tab.rate, yerr=[tab.rate - tab.lo, tab.hi - tab.rate], fmt="none", ecolor="k", capsize=4, lw=1)
    for i, r in tab.iterrows():
        ax.text(i - 0.18 if i == 3 else i, r.hi + 1.5, f"{r.rate:.1f}%", ha="center", fontsize=10)
    ax.plot([3], [pred["p_pred"] * 100], marker="D", color=ORANGE, ms=8, ls="none", label=f"L18 加法モデルの予測 {pred['p_pred'] * 100:.1f}%")
    ax.set_xticks(x, ["DAgger第1回\nの方策", "2モデル平均\n（第1回＋第3回）", "2モデル平均\n＋時間アンサンブル", "L18 の最良\n組み合わせ"], fontsize=9)
    ax.set_ylim(50, 108)
    ax.set_ylabel("成功率 [%]（誤差棒は95%信頼区間）")
    pb = cmp.loc[(cmp.base == "pol") & (cmp.cond == "ens"), "p"].iloc[0]
    ax.set_title(f"(a) 未使用の初期配置（シード8000–8299）各300回\n第1回の方策→2モデル平均 p={pb:.1g}（McNemar）", fontsize=10)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    ax = axes[1]
    col = dict(d1=ORANGE, d3="#55A868", ens=BLUE)
    name = dict(d1="DAgger第1回", d3="DAgger第3回", ens="2モデル平均")
    for k, o in off.items():
        r = ost[ost.policy == k].iloc[0]
        ax.scatter(o.dy_mm, o.dz_mm, s=10, alpha=0.5, color=col[k],
                   label=f"{name[k]}：上下 {r.dz_mean:+.1f}±{r.dz_sd:.1f}、左右 {r.dy_mean:+.1f}±{r.dy_sd:.1f} mm、すきま内 {r.inside_pct:.0f}%")
    ax.add_patch(plt.Rectangle((-CLEAR, -CLEAR), 2 * CLEAR, 2 * CLEAR, fill=False, ls="--", color="k"))
    ax.text(-CLEAR + 0.4, -CLEAR - 2.0, "すきま ±8 mm（この枠内なら入る）", fontsize=9)
    ax.set_xlim(-16, 14)
    ax.set_ylim(-15, 30)
    ax.set_xlabel("接触時の左右のずれ [mm]（ペグ中心 − ソケット中心）")
    ax.set_ylabel("接触時の上下のずれ [mm]")
    ax.set_title("(b) 接触時のずれ：2モデル平均でばらつきが縮み、すきま内の割合が増える", fontsize=10)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, "出典: outputs/search/conf58_*/w*.jsonl → outputs/tables/p58_confirm*.csv；ずれ: calib_dagger1/3（シード1000–1099）と conf58_ens（8000–8299）の npz",
             fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(FIG / "p58_confirm.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["g", "h", "c"], required=True)
    a = ap.parse_args()
    dict(g=part_g, h=part_h, c=part_c)[a.part]()
