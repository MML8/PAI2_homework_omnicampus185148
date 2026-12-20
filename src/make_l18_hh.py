"""P5.8 / H-H：個別に有効と確認した要因の組み合わせを L18 直交表（2水準×1 + 3水準×7）で調べるジョブ表を作る。

内側配列（制御因子）を L18 の8列に割り付け（H 列は空き＝誤差の見積もり用）、外側（誤差因子）は探索用シード 1000〜1099。
方策ごとに実行するため、ジョブ表は方策ごとのフォルダ outputs/search/hh_<policy>/ に分ける。
出力: outputs/search/hh_*/jobs.jsonl, outputs/search/hh_design.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from make_l18 import L18, check_orthogonal

ROOT = Path(__file__).resolve().parents[1]
SEEDS = list(range(1000, 1100))
JAM = dict(jam=True, f_jam=5.0, jam_steps=3, back_m=0.01)

FACTORS = [
    ("A_exec", ["chunk100", "te"], "行動列の実行方式"),
    ("B_policy", ["d1", "d3", "ens"], "方策（DAgger第1回／第3回／2つの平均）"),
    ("C_z", [0.0, 0.002, 0.004], "G1 下げ量 [m]"),
    ("D_y", [0.0, 0.001, 0.002], "G1 横ずらし量 [m]"),
    ("E_jam", [0.0, 0.004, 0.008], "G3 入れ直しで下げる量 [m]（0=使わない）"),
    ("F_rec", ["off", "retry", "adm+retry"], "H-E 把持の回復"),
    ("G_grip", [0.0, 0.1, 0.2], "右グリッパ（peg）の締め込み量"),
    ("H_err", ["-", "-", "-"], "空き列（誤差）"),
]


def to_params(lv: dict) -> dict:
    p = dict(z_bias=lv["C_z"], y_bias=lv["D_y"], grip_off_r=lv["G_grip"])
    if lv["A_exec"] == "te":
        p["exec"] = "te"
    if lv["E_jam"] > 0:
        p.update(JAM, jam_dz=lv["E_jam"])
    if lv["F_rec"] != "off":
        p.update(retry=True, adm=lv["F_rec"] == "adm+retry")
    return p


def main():
    check_orthogonal(L18)
    rows = []
    for r, lv in enumerate(L18, start=1):
        levels = {n: vals[l - 1] for (n, vals, _), l in zip(FACTORS, lv)}
        rows.append(dict(cond=f"H{r:02d}", **{n: int(l) for (n, _, _), l in zip(FACTORS, lv)},
                         policy=levels["B_policy"], params=json.dumps(to_params(levels))))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "outputs/search/hh_design.csv", index=False, encoding="utf-8")
    for pol, g in df.groupby("policy"):
        d = ROOT / f"outputs/search/hh_{pol}"
        d.mkdir(parents=True, exist_ok=True)
        jobs = [dict(cond=r.cond, params=json.loads(r.params), seed=s) for s in SEEDS for r in g.itertuples()]
        (d / "jobs.jsonl").write_text("\n".join(json.dumps(j) for j in jobs), encoding="utf-8")
        print(pol, len(jobs))
    print(df[["cond", "policy", "params"]].to_string(index=False))


if __name__ == "__main__":
    main()
