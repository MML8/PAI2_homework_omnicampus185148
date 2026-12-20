"""H-F 段階③：学習した失敗予測器（P5 の J+S 特徴量＝関節角＋指先接触力）をリアルタイムに動かし、
失敗しそうと判定したら回復動作を発動する（「AIが方策の失敗を監視して立て直す」）。

- 予測器：src/train_trigger.py が作る outputs/search/trigger/model.joblib（時刻ごとのロジスティック回帰としきい値）。
- 判定時刻 t（例 4, 5 s）に、その時点までの信号だけで失敗確率 p を計算し、p > しきい値 なら発動（1エピソード max_fire 回まで）。
- 回復動作はそのときの状態（指令値から分かるフェーズ）で選ぶ:
    右グリッパが開（まだ peg を掴めていない）→ regrasp: 右手を開いたまま 4 cm 持ち上げ、方策に推論し直させる
    左右とも閉（挿入中）                     → reinsert: 右手を左手から 2 cm 引き離し、方策に推論し直させる
    それ以外                                 → replan: 方策の先読み行動列を捨てて推論し直させるだけ
使う信号は関節角・指令値・指先の接触力のみ（報酬段階・物体位置は使わない）。
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from augment import CLOSE_TH, L_GRIP, R_ACT, R_GRIP
from predict import features
from recover import GraspRecovery

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = ROOT / "outputs" / "search" / "trigger" / "model.joblib"
_CACHE: dict = {}


def _load(path):
    path = str(path)
    if path not in _CACHE:
        _CACHE[path] = joblib.load(path)
    return _CACHE[path]


class FailureTrigger:
    def __init__(self, cfg: dict):
        self.cfg = dict(dict(model=str(DEFAULT_MODEL), t_s=[4.0, 5.0], thr_scale=1.0, max_fire=1,
                             move_steps=20, lift_m=0.04, back_m=0.02, mode="auto"), **cfg)
        self.bundle = _load(self.cfg["model"])
        self.check_steps = {int(round(t * 50)): t for t in self.cfg["t_s"] if t in self.bundle["models"]}
        self.helper = None
        self.n_fire = 0
        self.events = []
        self.probs = []
        self.move_left = 0

    def _fire(self, step, a, policy, aug, kind):
        if self.helper is None:
            self.helper = GraspRecovery(aug.physics, enable_adm=False, enable_retry=False)
        d = self.helper.d
        q0 = np.array([d.qpos[i] for i in self.helper.qadr])
        if kind == "regrasp":
            dx = np.array([0.0, 0.0, self.cfg["lift_m"]])
        else:  # reinsert：右手→左手の向きと逆へ引く
            lb = aug.m.body("vx300s_left/gripper_link").id
            rb = aug.m.body("vx300s_right/gripper_link").id
            u = d.xpos[lb] - d.xpos[rb]
            dx = -self.cfg["back_m"] * u / max(np.linalg.norm(u), 1e-6)
        self.q0, self.dq, self.kind = q0, self.helper.jac_pinv() @ dx, kind
        self.move_left = self.cfg["move_steps"]

    def __call__(self, step, a, policy, lg, aug):
        a = a.copy()
        if self.move_left > 0:  # 回復動作中：右腕は補間軌道、終わったら方策に推論し直させる
            k = self.cfg["move_steps"] - self.move_left + 1
            a[R_ACT] = self.q0 + self.dq * min(1.0, k / self.cfg["move_steps"])
            if self.kind == "regrasp":
                a[R_GRIP] = max(a[R_GRIP], 0.8)
            else:
                a[R_GRIP] = min(a[R_GRIP], 0.0)  # 挿入中は peg を離さない
                a[L_GRIP] = min(a[L_GRIP], 0.0)
            self.move_left -= 1
            if self.move_left == 0:
                policy.reset()
                self.events.append((step, "resume"))
            return a
        if step in self.check_steps and self.n_fire < self.cfg["max_fire"] and len(lg.action) >= step:
            t = self.check_steps[step]
            e = dict(qpos=np.array(lg.qpos), action=np.array(lg.action), contact=np.array(lg.contact),
                     groups=self.bundle["groups"])
            k = len(lg.action)
            x = pd.DataFrame([features(e, k)["J+S"]])[self.bundle["columns"]]
            p = float(self.bundle["models"][t].predict_proba(x)[0, 1])
            thr = self.bundle["thr"][t] * self.cfg["thr_scale"]
            self.probs.append(round(p, 3))
            if p > thr:
                if self.cfg["mode"] != "auto":
                    kind = self.cfg["mode"]
                elif a[R_GRIP] > CLOSE_TH:
                    kind = "regrasp"
                elif a[L_GRIP] < CLOSE_TH and a[R_GRIP] < CLOSE_TH:
                    kind = "reinsert"
                else:
                    kind = "replan"
                self.n_fire += 1
                self.events.append((step, kind))
                if kind == "replan":
                    policy.reset()
                else:
                    self._fire(step, a, policy, aug, kind)
        return a

    def summary(self):
        return dict(n_fire=self.n_fire, fire_events=[f"{s}:{k}" for s, k in self.events], p_fail=self.probs)


def make_trigger(cfg: dict):
    return FailureTrigger(cfg)
