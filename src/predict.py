"""H-C: 途中時刻 t までの信号から、そのエピソードが最終的に失敗するかを予測する。

予測対象：時刻 t でまだ終わっていない（＝まだ成功していない）エピソード。ラベル y=1 は「最終的に失敗」。
リーク防止：報酬段階・成功フラグ・物体の位置姿勢（obj_pose）は特徴量に使わない。
使う信号は 関節角（qpos）・指令値（action）・接触力（contact）のみ。時刻 t より後のデータは見ない。

特徴量セット（docs/decisions.md 参照）
  J   : 関節角＋指令値のみ（視覚・力なしの「位置情報だけ」）
  S   : 指先の接触力のみ（左指／右指／指–テーブル の3チャネル、法線・接線）＝ロボットに載せられる力センサー相当
  J+S : 関節角＋指先接触力（本命の比較対象）
  J+O : 関節角＋全接触ペア（peg–socket など物体同士の接触も含む）＝実機では測れない「神の視点」の上限
交差検証：1行=1エピソードなので、層化K分割はそのままエピソード単位の分割になる。

実行: .venv\\Scripts\\python.exe src/predict.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from classify import load_classes  # noqa: E402
from tools.update_status import set_current  # noqa: E402

EP_DIR = ROOT / "data" / "episodes"
OUT_T = ROOT / "outputs" / "tables"
FPS = 50
END_S = 8.0  # 400 ステップ＝時間切れ（失敗が確定する時刻）

CFG = yaml.safe_load(open(ROOT / "configs" / "eval.yaml", encoding="utf-8"))
PCFG = CFG["predict"]
CHECKPOINTS = CFG["checkpoints_s"]

SENSOR_CHANNELS = {  # 指先センサーで測れるもの（何に触れたかは区別しない）
    "Lfinger": ["lfinger_socket", "lfinger_peg"],
    "Rfinger": ["rfinger_peg", "rfinger_socket"],
    "finger_table": ["finger_table"],
}
FEATURE_SETS = ["J", "S", "J+S", "J+O"]


# ---------------------------------------------------------------- データ読み込み
def load_episodes(n: int = 300) -> list[dict]:
    eps = []
    for i in range(n):
        z = np.load(EP_DIR / f"ep{i:04d}.npz")
        eps.append(dict(ep=i, qpos=z["qpos"], action=z["action"], contact=z["contact"],
                        groups=list(z["contact_groups"]), n_steps=int(z["n_steps"]), init_pose=z["obj_pose"][0],
                        success=bool(z["success"])))
    return eps


# ---------------------------------------------------------------- 特徴量
def _force_stats(f: np.ndarray, k: int, w: int, clip: float, prefix: str) -> dict:
    """f: (T,) の力 [N]。直近窓と累積の統計（スパイク対策で clip→log1p）。"""
    g = np.log1p(np.clip(f[:k], 0, clip))
    rec = g[max(0, k - w):k]
    return {f"{prefix}_rec_mean": rec.mean(), f"{prefix}_rec_max": rec.max(),
            f"{prefix}_cum_mean": g.mean()}


def features(e: dict, k: int, contact: np.ndarray | None = None) -> dict[str, dict]:
    """時刻ステップ k（= t*FPS）までの情報だけで特徴量を作る。contact を差し替えると H-D の劣化評価に使える。"""
    w = int(PCFG["window_s"] * FPS)
    clip = float(PCFG["force_clip_n"])
    q, a = e["qpos"][:k + 1], e["action"][:k]        # qpos[i+1] は action[i] 適用後
    c = e["contact"][:k] if contact is None else contact[:k]
    groups = e["groups"]

    J = {}
    qr = q[-w - 1:]
    for j in range(14):
        J[f"q{j}_last"] = q[-1, j]
        J[f"q{j}_rec_mean"] = qr[:, j].mean()
        J[f"q{j}_rec_std"] = qr[:, j].std()
        J[f"q{j}_rec_speed"] = np.abs(np.diff(qr[:, j])).mean() * FPS
        J[f"a{j}_last"] = a[-1, j]
        J[f"trk{j}_rec_mae"] = np.abs(a[-w:, j] - q[-w:, j]).mean()  # 指令に対する追従誤差

    S = {}
    for ch, gs in SENSOR_CHANNELS.items():
        idx = [groups.index(g) for g in gs]
        fn, ft = c[:, idx, 0].sum(1), c[:, idx, 1].sum(1)
        S.update(_force_stats(fn, k, w, clip, f"{ch}_fn"))
        S.update(_force_stats(ft, k, w, clip, f"{ch}_ft"))
        on = fn > 0
        S[f"{ch}_rec_frac"] = on[-w:].mean()
        S[f"{ch}_cum_frac"] = on.mean()

    O = {}
    for gi, g in enumerate(groups):
        O.update(_force_stats(c[:, gi, 0], k, w, clip, f"{g}_fn"))
        on = c[:, gi, 2] > 0
        O[f"{g}_rec_frac"] = on[-w:].mean()
        O[f"{g}_cum_frac"] = on.mean()

    return {"J": J, "S": S, "J+S": {**J, **S}, "J+O": {**J, **O}}


def build_dataset(eps: list[dict], t_s: float, contact_fn=None):
    """時刻 t でまだ走っているエピソードについて特徴量表を作る。contact_fn(e)->contact で劣化を注入できる。"""
    k = int(round(t_s * FPS))
    rows, meta = {s: [] for s in FEATURE_SETS}, []
    for e in eps:
        if e["n_steps"] <= k:  # t 以前に成功して終了済み（結果が既に分かっている）→ 対象外
            continue
        f = features(e, k, None if contact_fn is None else contact_fn(e))
        for s in FEATURE_SETS:
            rows[s].append(f[s])
        meta.append(dict(ep=e["ep"], y=int(not e["success"])))
    X = {s: pd.DataFrame(rows[s]) for s in FEATURE_SETS}
    return X, pd.DataFrame(meta)


# ---------------------------------------------------------------- モデルと評価
def make_model(name: str, seed: int):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(alpha=10.0, class_weight="balanced", max_iter=5000))
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample",
                                  n_jobs=-1, random_state=seed)


def cv_eval(X: pd.DataFrame, y: np.ndarray, model: str):
    """繰り返し層化K分割。各分割の AUROC と、繰り返し平均した out-of-fold 予測スコアを返す。"""
    rskf = RepeatedStratifiedKFold(n_splits=PCFG["cv_splits"], n_repeats=PCFG["cv_repeats"],
                                   random_state=PCFG["seed"])
    oof = np.zeros((PCFG["cv_repeats"], len(y)))
    aucs = []
    for i, (tr, te) in enumerate(rskf.split(X, y)):
        m = make_model(model, PCFG["seed"] + i)
        m.fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[te])[:, 1]
        oof[i // PCFG["cv_splits"], te] = p
        aucs.append(roc_auc_score(y[te], p))
    return np.array(aucs), oof.mean(0)


def operating_point(y: np.ndarray, score: np.ndarray, fpr_max: float):
    """誤報率 ≤ fpr_max で検知率（TPR）が最大になるしきい値。"""
    fpr, tpr, thr = roc_curve(y, score)
    ok = np.where(fpr <= fpr_max + 1e-12)[0]
    i = ok[np.argmax(tpr[ok])]
    return float(thr[i]), float(tpr[i]), float(fpr[i])


def fail_visible_time(cls_row) -> float:
    """失敗が『見た目で確定』する時刻。落下系（B1/C1）は最大段階到達後に初めてテーブルへ再接触した時刻、それ以外は時間切れ。"""
    return cls_row["t_drop_s"] if cls_row["cls"] in ("B1", "C1") and not np.isnan(cls_row["t_drop_s"]) else END_S


def drop_times(n: int = 300) -> dict[int, float]:
    out = {}
    for i in range(n):
        z = np.load(EP_DIR / f"ep{i:04d}.npz")
        g = list(z["contact_groups"])
        c = z["contact"]
        on_table = (c[:, g.index("peg_table"), 2] > 0) | (c[:, g.index("socket_table"), 2] > 0)
        mr = int(z["reward"].max())
        t = np.nan
        if 2 <= mr <= 3 and not bool(z["success"]):
            s0 = int(z["first_step_ge"][mr - 1])
            hit = np.where(on_table[s0:])[0]
            if len(hit):
                t = (s0 + hit[0] + 1) / FPS
        out[i] = t
    return out


def run_all(eps, cls, contact_fn=None, sets=FEATURE_SETS, models=("LR", "RF"), tag=""):
    auc_rows, fold_rows, oof_rows = [], [], []
    for t in CHECKPOINTS:
        X, meta = build_dataset(eps, t, contact_fn)
        y = meta.y.values
        for s in sets:
            for m in models:
                set_current(f"P5{tag}: t={t}s 特徴量={s} モデル={m} を交差検証中")
                aucs, score = cv_eval(X[s], y, m)
                fold_rows += [dict(t_s=t, set=s, model=m, fold=i, auroc=v) for i, v in enumerate(aucs)]
                thr, tpr, fpr = operating_point(y, score, PCFG["fpr_max"])
                auc_rows.append(dict(t_s=t, set=s, model=m, n=len(y), n_fail=int(y.sum()), n_succ=int((1 - y).sum()),
                                     auroc_mean=aucs.mean(), auroc_sd=aucs.std(ddof=1),
                                     auroc_oof=roc_auc_score(y, score), tpr_at_fpr=tpr, fpr=fpr, thr=thr))
                det = meta.assign(score=score, alarm=(score >= thr).astype(int), t_s=t, set=s, model=m)
                oof_rows.append(det)
        print(f"t={t}s: n={len(y)} (失敗 {int(y.sum())} / 成功 {int((1 - y).sum())})", flush=True)
    auc = pd.DataFrame(auc_rows)
    oof = pd.concat(oof_rows, ignore_index=True).merge(cls[["ep", "cls", "t_drop_s"]], on="ep", how="left")
    return auc, oof, pd.DataFrame(fold_rows)


def lead_times(oof: pd.DataFrame, cls: pd.DataFrame) -> pd.DataFrame:
    """失敗エピソードごとに、最初に警報が出たチェックポイントと、失敗が見た目で確定する時刻までの余裕。"""
    rows = []
    fails = cls[~cls.success].copy()
    fails["t_visible_s"] = fails.apply(fail_visible_time, axis=1)
    for (s, m), d in oof[oof.y == 1].groupby(["set", "model"]):
        first = d[d.alarm == 1].groupby("ep").t_s.min()
        for _, r in fails.iterrows():
            td = first.get(r.ep, np.nan)
            rows.append(dict(set=s, model=m, ep=r.ep, cls=r.cls, t_detect_s=td, t_visible_s=r.t_visible_s,
                             lead_s=r.t_visible_s - td if not np.isnan(td) else np.nan))
    return pd.DataFrame(rows)


def main():
    OUT_T.mkdir(parents=True, exist_ok=True)
    eps = load_episodes()
    cls = load_classes()
    cls["t_drop_s"] = cls.ep.map(drop_times())
    auc, oof, folds = run_all(eps, cls)
    auc.to_csv(OUT_T / "p5_auroc.csv", index=False)
    folds.to_csv(OUT_T / "p5_auroc_folds.csv", index=False)

    # 対応のある比較：同じ分割（同じ乱数）での AUROC 差。J+S − J と J+O − J
    pv = folds.pivot_table(index=["t_s", "model", "fold"], columns="set", values="auroc")
    diff = []
    for b in ["J+S", "J+O", "S"]:
        d = (pv[b] - pv["J"]).groupby(level=["t_s", "model"])
        diff.append(pd.DataFrame(dict(comparison=f"{b} - J", mean=d.mean(), sd=d.std(ddof=1),
                                      share_folds_positive=d.apply(lambda x: (x > 0).mean()))).reset_index())
    diff = pd.concat(diff, ignore_index=True)
    diff.to_csv(OUT_T / "p5_auroc_paired_diff.csv", index=False)

    # 診断（予測器ではない）：初期配置（物体の初期位置姿勢）だけで失敗がどこまで決まっているか
    Xd = pd.DataFrame([dict(zip([f"init{j}" for j in range(14)], e["init_pose"])) for e in eps])
    yd = np.array([int(not e["success"]) for e in eps])
    diag = []
    for m in ("LR", "RF"):
        a, _ = cv_eval(Xd, yd, m)
        diag.append(dict(diagnostic="初期配置のみ(t=0, 物体位置姿勢)", model=m, auroc_mean=a.mean(), auroc_sd=a.std(ddof=1)))
    diag = pd.DataFrame(diag)
    diag.to_csv(OUT_T / "p5_diag_initial_pose.csv", index=False)
    oof.to_csv(OUT_T / "p5_oof_scores.csv", index=False)
    lt = lead_times(oof, cls)
    lt.to_csv(OUT_T / "p5_leadtime_by_episode.csv", index=False)

    # 失敗の種類ごとの検知率（各チェックポイントで、その時点で走っている失敗のうち警報が出た割合）
    byc = (oof[oof.y == 1].groupby(["t_s", "set", "model", "cls"])
           .agg(n=("alarm", "size"), detected=("alarm", "sum")).reset_index())
    byc["rate"] = byc.detected / byc.n
    byc.to_csv(OUT_T / "p5_detection_by_class.csv", index=False)

    # リードタイムの要約：失敗確定の 1 秒以上前に警報が出た失敗の割合
    lt["early_1s"] = lt.lead_s >= 1.0
    summ = (lt.groupby(["set", "model"])
            .agg(n_fail=("ep", "size"), detected=("t_detect_s", lambda x: x.notna().sum()),
                 early_1s=("early_1s", "sum"), lead_median_s=("lead_s", "median")).reset_index())
    summ["detected_rate"] = summ.detected / summ.n_fail
    summ["early_1s_rate"] = summ.early_1s / summ.n_fail
    # 誤報の累積：成功エピソードのうち、どこかのチェックポイントで一度でも警報が出た割合
    fa = (oof[oof.y == 0].groupby(["set", "model", "ep"]).alarm.max().groupby(["set", "model"])
          .agg(n_succ="size", succ_any_alarm="sum").reset_index())
    fa["cum_false_alarm_rate"] = fa.succ_any_alarm / fa.n_succ
    summ = summ.merge(fa, on=["set", "model"])
    summ.to_csv(OUT_T / "p5_leadtime_summary.csv", index=False)

    pd.set_option("display.width", 200)
    print(auc.pivot_table(index=["set", "model"], columns="t_s", values="auroc_mean").round(3))
    print(auc.pivot_table(index=["set", "model"], columns="t_s", values="tpr_at_fpr").round(3))
    print(summ.round(3).to_string(index=False))
    print(diff.round(3).to_string(index=False))
    print(diag.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
