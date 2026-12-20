"""H-F: 学習済み ACT の推論・実行に重ねる「制御因子」をまとめたラッパー（条件探索で使う）。

因子（params のキー。省略時はベースライン＝方策そのまま）:
  exec        "chunk" | "te"     行動列の実行方式。chunk = n_act ステップ先読み実行、te = 時間的アンサンブル
  n_act       int                chunk 時に1回の推論で実行するステップ数（既定 100 = 学習時の設定）
  te_coeff    float              te 時の指数重み係数 w_i = exp(-coeff*i)（ACT 論文の既定 0.01）
  adm, retry  bool               H-E の回復コントローラ（力制限／やり直し）を使うか
  f_lim, k_adm, h_min, f_retry   回復コントローラのパラメータ（src/recover.py の DEFAULT を上書き）
  grip_off_r, grip_off_l float   グリッパを閉じる指令（< 0.4）のとき、さらに閉じる側へ足す量（把持力を上げる）
  spiral_amp  float [m]          挿入フェーズ（左右とも閉）で右手（peg）先端に加える螺旋の探り動作の半径
  spiral_hz   float [Hz]         螺旋の回転周波数
  z_bias, split, ins_adm, k_ins, f_dead, dx_ins_max, jam, f_jam, ... （P5.8 / H-G）挿入フェーズの補助制御。
              src/insert_assist.py の DEFAULT を上書き（G1 高さの較正、G2 力ならい、G3 噛み込みの入れ直し）
  spiral_dist float [m]          左右の手先（gripper_link）の距離がこれ未満のときだけ螺旋を加える（挿入直前。
                                 実測：peg–socket 接触時 0.25〜0.28 m、把持直後 0.38〜0.42 m）
使う信号は関節角・指令値・接触力（と関節角からの順運動学）のみ。報酬段階や物体の位置は使わない。
"""
from __future__ import annotations

from collections import deque

import mujoco
import numpy as np
from lerobot.policies.act.modeling_act import ACTTemporalEnsembler

from insert_assist import DEFAULT as INS_DEFAULT
from insert_assist import InsertAssist
from recover import DEFAULT as REC_DEFAULT
from recover import GraspRecovery

BASE = dict(exec="chunk", n_act=100, te_coeff=0.01, adm=False, retry=False,
            grip_off_r=0.0, grip_off_l=0.0, spiral_amp=0.0, spiral_hz=2.0, spiral_dist=0.30)
CLOSE_TH = 0.4  # これより小さいグリッパ指令を「閉じる指令」とみなす（recover.open_th と同じ）
L_GRIP, R_GRIP = 6, 13
R_ACT = slice(7, 13)


def set_exec(policy, params: dict):
    """方策の行動列の実行方式を設定する（policy.reset() の前に呼ぶ）。"""
    params = dict(BASE, **params)
    cfg = policy.config
    if params["exec"] == "te":
        cfg.temporal_ensemble_coeff = float(params["te_coeff"])
        cfg.n_action_steps = 1
        policy.temporal_ensembler = ACTTemporalEnsembler(cfg.temporal_ensemble_coeff, cfg.chunk_size)
    else:
        cfg.temporal_ensemble_coeff = None
        cfg.n_action_steps = int(params["n_act"])
        policy._action_queue = deque([], maxlen=cfg.n_action_steps)


class Augmenter:
    def __init__(self, physics, params: dict, dt: float = 0.02):
        self.p = dict(BASE, **params)
        p = self.p
        self.dt = dt
        self.rec = None
        if p["adm"] or p["retry"]:
            rp = {k: p[k] for k in REC_DEFAULT if k in p}
            self.rec = GraspRecovery(physics, rp, enable_adm=p["adm"], enable_retry=p["retry"])
        self.physics = physics
        self.m, self.d = physics.model.ptr, physics.data.ptr
        if p["spiral_amp"] > 0:
            self.helper = self.rec or GraspRecovery(physics, enable_adm=False, enable_retry=False)
            self.lbody = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "vx300s_left/gripper_link")
            self.rbody = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, "vx300s_right/gripper_link")
        self.ins = InsertAssist(physics, {k: p[k] for k in INS_DEFAULT if k in p}, dt)
        self.t_ins = None  # 挿入フェーズ（左右とも閉）に入ったステップ
        self.n_spiral = 0

    def __call__(self, step: int, a: np.ndarray, policy) -> np.ndarray:
        p = self.p
        a = a.copy()
        both_closed = a[L_GRIP] < CLOSE_TH and a[R_GRIP] < CLOSE_TH
        if self.rec is not None:
            a = self.rec(step, a, policy)
        if p["grip_off_l"] and a[L_GRIP] < CLOSE_TH:
            a[L_GRIP] -= p["grip_off_l"]
        if p["grip_off_r"] and a[R_GRIP] < CLOSE_TH:
            a[R_GRIP] -= p["grip_off_r"]
        if p["spiral_amp"] > 0:
            axis = self.d.xpos[self.lbody] - self.d.xpos[self.rbody]  # 右手→左手（挿入方向の近似）
            n = np.linalg.norm(axis)
            if both_closed and n < p["spiral_dist"]:
                if self.t_ins is None:
                    self.t_ins = step
                t = (step - self.t_ins) * self.dt
                r = p["spiral_amp"] * min(1.0, t / 0.5)  # 0.5 s かけて半径を広げる
                if n > 1e-6 and r > 0:
                    u = axis / n
                    v1 = np.cross(u, [0.0, 0.0, 1.0])
                    if np.linalg.norm(v1) < 1e-6:
                        v1 = np.array([0.0, 1.0, 0.0])
                    v1 /= np.linalg.norm(v1)
                    v2 = np.cross(u, v1)
                    ph = 2 * np.pi * p["spiral_hz"] * t
                    dx = r * (np.cos(ph) * v1 + np.sin(ph) * v2)
                    a[R_ACT] = a[R_ACT] + self.helper.jac_pinv() @ dx
                    self.n_spiral += 1
            else:
                self.t_ins = None
        a = self.ins(step, a)
        return a

    def summary(self) -> dict:
        return dict(n_retry=int(self.rec.n_retry) if self.rec else 0,
                    adm_steps=int(sum(m == 1 for m in self.rec.log_mode)) if self.rec else 0,
                    spiral_steps=int(self.n_spiral), **self.ins.summary())
