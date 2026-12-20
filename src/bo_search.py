"""H-F 段階②：ベイズ最適化（Optuna TPE）で制御・推論条件を自動探索する。

- 目的関数：探索用シード（1000〜1099、L18 と共通＝共通乱数で条件間の比較のばらつきを抑える）での 8 秒以内成功率。
- L18 の18条件（＋方策のみ・P5.5）の結果を「既に評価済みの試行」として最初に登録し（ウォームスタート）、
  そこから1ラウンドに batch 個の条件を提案→ batch 個のワーカーで並列評価→結果を返す、を繰り返す。
- 途中再開：Optuna の記録（sqlite）と各ラウンドの結果ファイルから続きを実行する。
- 探索後に fANOVA（関数分散分解）で因子の重要度を出す。
出力: outputs/search/bo/study.db, outputs/search/bo/round_XX/, outputs/tables/p57_bo_trials.csv, p57_bo_importance.csv
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import optuna
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from tools import update_status as _us  # noqa: E402

OUT = ROOT / "outputs" / "search" / "bo"
TAB = ROOT / "outputs" / "tables"
SEEDS = list(range(1000, 1100))

# 探索空間（L18 の水準を内側に含むように広げた連続空間）
SPACE = {
    # L18 で chunk25 が大きく劣り te は chunk100 と同等だったため、実行方式は chunk（50〜100 ステップ）に絞る
    "exec": optuna.distributions.CategoricalDistribution(["chunk"]),
    "n_act": optuna.distributions.IntDistribution(50, 100, step=5),
    "adm": optuna.distributions.CategoricalDistribution([True, False]),
    "retry": optuna.distributions.CategoricalDistribution([True, False]),
    "f_lim": optuna.distributions.FloatDistribution(5.0, 40.0),
    "k_adm": optuna.distributions.FloatDistribution(1e-4, 2e-3, log=True),
    "h_min": optuna.distributions.FloatDistribution(0.002, 0.016),
    "grip_off_r": optuna.distributions.FloatDistribution(0.0, 0.5),
    "grip_off_l": optuna.distributions.FloatDistribution(0.0, 0.5),
    "spiral_amp": optuna.distributions.FloatDistribution(0.0, 0.006),
    "spiral_hz": optuna.distributions.FloatDistribution(0.5, 4.0),
}


def suggest(trial: optuna.Trial) -> dict:
    p = {}
    for k, d in SPACE.items():
        if isinstance(d, optuna.distributions.CategoricalDistribution):
            p[k] = trial.suggest_categorical(k, d.choices)
        elif isinstance(d, optuna.distributions.IntDistribution):
            p[k] = trial.suggest_int(k, d.low, d.high, step=d.step)
        else:
            p[k] = trial.suggest_float(k, d.low, d.high, log=d.log)
    return p


def full_params(p: dict) -> dict:
    """探索空間の値を augment.py の params に（L18 の params からも同じキー集合に正規化）。"""
    q = dict(exec="chunk", n_act=100, adm=False, retry=False, f_lim=15.0, k_adm=0.0004, h_min=0.008,
             grip_off_r=0.0, grip_off_l=0.0, spiral_amp=0.0, spiral_hz=2.0)
    q.update({k: v for k, v in p.items() if k in q})
    return q


def results_of(res_dir: Path) -> pd.DataFrame:
    recs = []
    for f in res_dir.glob("w*.jsonl"):
        recs += [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines() if l.strip()]
    return pd.DataFrame(recs)


def warm_start(study: optuna.Study):
    """L18（と base, he）の評価結果を既知の試行として登録する。"""
    if any(t.user_attrs.get("source") == "L18" for t in study.trials):
        return
    l18 = ROOT / "outputs" / "search" / "l18"
    df = results_of(l18)
    df = df[df["seed"].isin(SEEDS)]
    design = pd.read_csv(l18 / "design.csv")
    params = {r.cond: json.loads(r.params) for r in design.itertuples()}
    params.update(base={}, he=dict(adm=True, retry=True))
    for cond, p in params.items():
        d = df[df["cond"] == cond]
        if len(d) < len(SEEDS):
            continue
        fp = full_params(p)
        if fp["exec"] != "chunk" or fp["n_act"] < 50:  # 絞った探索空間の外の条件は登録しない
            continue
        t = optuna.trial.create_trial(params=fp, distributions=SPACE, value=float(d["success"].mean()),
                                      user_attrs=dict(source="L18", cond=cond, n=len(d)))
        study.add_trial(t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    storage = f"sqlite:///{(OUT / 'study.db').as_posix()}"
    sampler = optuna.samplers.TPESampler(seed=args.seed, multivariate=True, group=True, n_startup_trials=0,
                                         constant_liar=True)
    study = optuna.create_study(study_name="hf", storage=storage, direction="maximize", sampler=sampler,
                                load_if_exists=True)
    warm_start(study)
    py = sys.executable
    for rnd in range(args.rounds):
        rdir = OUT / f"round_{rnd:02d}"
        rdir.mkdir(exist_ok=True)
        meta = rdir / "trials.json"
        if meta.exists():
            info = json.loads(meta.read_text(encoding="utf-8"))
            if all(study.trials[i["number"]].state == optuna.trial.TrialState.COMPLETE for i in info):
                continue
        else:
            trial_objs = [study.ask() for _ in range(args.batch)]
            info = [dict(number=t.number, params=full_params(suggest(t))) for t in trial_objs]
            trial_objs = None
            meta.write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
            jobs = [dict(cond=f"T{i['number']:03d}", params=i["params"], seed=s) for s in SEEDS for i in info]
            (rdir / "jobs.jsonl").write_text("\n".join(json.dumps(j) for j in jobs), encoding="utf-8")
        _us.set_current(f"P5.7② ベイズ最適化 ラウンド {rnd + 1}/{args.rounds}（{args.batch}条件×{len(SEEDS)}初期配置）")
        subprocess.run([py, str(ROOT / "src" / "search_launch.py"), "--jobs", str(rdir / "jobs.jsonl"),
                        "--nworkers", str(args.batch), "--label", f"P5.7② BO r{rnd + 1}"], check=False)
        df = results_of(rdir)
        for i in info:
            d = df[df["cond"] == f"T{i['number']:03d}"]
            if len(d) >= len(SEEDS):
                study.tell(i["number"], float(d["success"].mean()))
            else:
                print(f"T{i['number']:03d} の結果が不足（{len(d)}件）。再実行で続きから。")
                return
        best = study.best_trial
        print(f"ラウンド {rnd + 1}: 最良 {best.value:.3f}（trial {best.number}, {best.user_attrs.get('cond', '')}）")

    # まとめ
    rows = [dict(number=t.number, value=t.value, source=t.user_attrs.get("source", "BO"), cond=t.user_attrs.get("cond", f"T{t.number:03d}"),
                 **t.params) for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    TAB.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(TAB / "p57_bo_trials.csv", index=False, encoding="utf-8")
    imp = optuna.importance.get_param_importances(study, evaluator=optuna.importance.FanovaImportanceEvaluator(seed=0))
    pd.Series(imp, name="importance").to_csv(TAB / "p57_bo_importance.csv", encoding="utf-8")
    print(json.dumps(imp, indent=1))
    print("最良:", study.best_trial.value, study.best_trial.params)


if __name__ == "__main__":
    main()
