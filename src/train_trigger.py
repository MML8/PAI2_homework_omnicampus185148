"""H-F 段階③：失敗予測トリガ用の予測器を学習する。

学習データ：トリガを載せる条件そのもの（段階①②の最良条件）で、学習用シード（2000〜）を走らせて保存した時系列。
（P3 の方策のみのデータで学習すると、制御を重ねた条件では信号の分布が変わるため。）
時刻ごとに J+S 特徴量（関節角＋指先接触力）のロジスティック回帰を学習し、エピソード単位5分割の交差検証で
誤報率（成功を失敗と判定する率）≤ fpr_max となるしきい値を決める。
出力: outputs/search/trigger/model.joblib, outputs/tables/p57_trigger_cv.csv

実行例: python src/train_trigger.py --npz outputs/search/trigtrain/npz/best --t 4 5 6
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from predict import PCFG, build_dataset, make_model  # noqa: E402


def load_dir(d: Path) -> list[dict]:
    eps = []
    for f in sorted(d.glob("ep*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        z = np.load(f)
        eps.append(dict(ep=int(z["seed"]), qpos=z["qpos"], action=z["action"], contact=z["contact"],
                        groups=list(z["contact_groups"]), n_steps=int(z["n_steps"]), success=bool(z["success"])))
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--t", type=float, nargs="+", default=[4.0, 5.0, 6.0])
    ap.add_argument("--fpr", type=float, default=PCFG["fpr_max"])
    ap.add_argument("--out", default=str(ROOT / "outputs" / "search" / "trigger" / "model.joblib"))
    args = ap.parse_args()
    eps = load_dir(Path(args.npz))
    print(f"学習エピソード {len(eps)} 件、成功 {sum(e['success'] for e in eps)} 件")
    models, thr, rows, cols = {}, {}, [], None
    for t in args.t:
        X, meta = build_dataset(eps, t)
        X = X["J+S"]
        cols = list(X.columns)
        y = meta["y"].values
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(X, y):
            m = make_model("LR", 0).fit(X.iloc[tr], y[tr])
            oof[te] = m.predict_proba(X.iloc[te])[:, 1]
        fpr, tpr, th = roc_curve(y, oof)
        ok = fpr <= args.fpr
        i = np.where(ok)[0][-1]
        thr[t] = float(th[i])
        models[t] = make_model("LR", 0).fit(X, y)
        rows.append(dict(t_s=t, n=len(y), n_fail=int(y.sum()), auroc=roc_auc_score(y, oof), thr=thr[t],
                         tpr_at_thr=float(tpr[i]), fpr_at_thr=float(fpr[i])))
    df = pd.DataFrame(rows)
    print(df.round(3).to_string(index=False))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(models=models, thr=thr, columns=cols, groups=eps[0]["groups"]), args.out)
    (ROOT / "outputs" / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "outputs" / "tables" / "p57_trigger_cv.csv", index=False, encoding="utf-8")


if __name__ == "__main__":
    main()
