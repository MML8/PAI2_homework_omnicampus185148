"""H-F 段階①：タグチメソッド L18 直交表（2水準×1 + 3水準×7）のジョブ表を作る。

制御因子（内側配列）は L18 の8列に割り付け、誤差因子（外側）は初期配置シード（探索用 1000〜1099）とする。
比較用に、方策のみ（base）と P5.5 の回復コントローラ（he）も同じシードで実行する。
出力: outputs/search/l18/jobs.jsonl, outputs/search/l18/design.csv
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "search" / "l18"
SEEDS = list(range(1000, 1100))  # 探索用シード（確認実験には別のシードを使う）

L18 = np.array([
    [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 2, 2, 2, 2, 2, 2], [1, 1, 3, 3, 3, 3, 3, 3],
    [1, 2, 1, 1, 2, 2, 3, 3], [1, 2, 2, 2, 3, 3, 1, 1], [1, 2, 3, 3, 1, 1, 2, 2],
    [1, 3, 1, 2, 1, 3, 2, 3], [1, 3, 2, 3, 2, 1, 3, 1], [1, 3, 3, 1, 3, 2, 1, 2],
    [2, 1, 1, 3, 3, 2, 2, 1], [2, 1, 2, 1, 1, 3, 3, 2], [2, 1, 3, 2, 2, 1, 1, 3],
    [2, 2, 1, 2, 3, 1, 3, 2], [2, 2, 2, 3, 1, 2, 1, 3], [2, 2, 3, 1, 2, 3, 2, 1],
    [2, 3, 1, 3, 2, 3, 1, 2], [2, 3, 2, 1, 3, 1, 2, 3], [2, 3, 3, 2, 1, 2, 3, 1],
])

# 因子名, 水準（1,2,3 の順）, 意味
FACTORS = [
    ("A_retry", [False, True], "やり直し（持ち上げて再推論）"),
    ("B_exec", ["chunk100", "chunk25", "te"], "実行方式"),
    ("C_f_lim", [10.0, 15.0, 25.0], "力制限の上限 [N]"),
    ("D_k_adm", [0.0002, 0.0004, 0.0008], "アドミッタンス制御の係数 [m/N/step]"),
    ("E_h_min", [0.004, 0.008, 0.012], "乗り上げ判定の高さ [m]"),
    ("F_grip_r", [0.0, 0.15, 0.30], "右グリッパ（ペグ）の締め込み量"),
    ("G_grip_l", [0.0, 0.15, 0.30], "左グリッパ（ソケット）の締め込み量"),
    ("H_spiral", [0.0, 0.002, 0.004], "挿入時の螺旋探りの半径 [m]"),
]


def check_orthogonal(a: np.ndarray):
    for i, j in itertools.combinations(range(a.shape[1]), 2):
        cnt = pd.crosstab(a[:, i], a[:, j]).values
        assert (cnt == cnt.flat[0]).all(), f"列 {i},{j} が直交していない"


def to_params(levels: dict) -> dict:
    ex = levels["B_exec"]
    p = dict(adm=True, retry=levels["A_retry"], f_lim=levels["C_f_lim"], k_adm=levels["D_k_adm"],
             h_min=levels["E_h_min"], grip_off_r=levels["F_grip_r"], grip_off_l=levels["G_grip_l"],
             spiral_amp=levels["H_spiral"])
    if ex == "te":
        p["exec"] = "te"
    else:
        p.update(exec="chunk", n_act=int(ex.replace("chunk", "")))
    return p


def main():
    check_orthogonal(L18)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, jobs = [], []
    for r, lv in enumerate(L18, start=1):
        levels = {name: vals[l - 1] for (name, vals, _), l in zip(FACTORS, lv)}
        cond = f"L{r:02d}"
        rows.append(dict(cond=cond, **{n: int(l) for (n, _, _), l in zip(FACTORS, lv)}, params=json.dumps(to_params(levels))))
    refs = {"base": {}, "he": dict(adm=True, retry=True)}
    for s in SEEDS:  # シード順に並べ、途中で止めても条件間の比較が同じシード集合でできるようにする
        for row in rows:
            jobs.append(dict(cond=row["cond"], params=json.loads(row["params"]), seed=s))
        for c, p in refs.items():
            jobs.append(dict(cond=c, params=p, seed=s))
    pd.DataFrame(rows).to_csv(OUT / "design.csv", index=False, encoding="utf-8")
    (OUT / "jobs.jsonl").write_text("\n".join(json.dumps(j) for j in jobs), encoding="utf-8")
    print(f"L18 直交性 OK、ジョブ {len(jobs)} 件 → {OUT}")


if __name__ == "__main__":
    main()
