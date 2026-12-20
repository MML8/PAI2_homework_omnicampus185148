"""P5.8 / H-G：挿入フェーズの補助制御（ロボット工学の理論にもとづく3つの手段）。

背景（src/analyze_insert.py）：DAgger 後に残る失敗のほぼすべては、空中で棒が筒に当たった瞬間の「上下のずれ」で決まる。
すきまは ±8 mm（棒の断面 ±10 mm、筒の内のり ±18 mm）で、方策には平均 +7 mm 上にずれる癖がある。
摩擦係数 1.0・面取りなしのため、縁に当たると滑り込まずに引っかかる（ペグ・イン・ホールの噛み込み）。

  G1 位置の較正（運動学）：挿入フェーズでは手先の目標を z_bias だけ下げ、y_bias だけ横にずらす（右手＝棒側を split 割、左手＝筒側を残りだけ上げる）。
     手先の変位 Δx は、減衰付き最小二乗のヤコビアン擬似逆行列 J⁺ で関節指令の変位 Δq = J⁺Δx に変換する。
     z_bias は探索用シードの記録（接触時のずれの平均）から求める較正値で、本番では関節角しか使わない。
  G2 力にならう挿入（力制御・コンプライアンス）：右指が受ける力（手首の6軸力センサー相当：指の接触力の合計、ワールド座標）から
     搬送中の基準値（棒の重さなど）を引き、挿入方向に垂直な成分 F⊥ に比例して手先を逃がす（アドミッタンス制御）。
     縁に当たると縁から受ける力の向きに手が動き、穴へ滑り込む（遠隔コンプライアンス中心 RCC の考え方）。
  G3 噛み込みの検知と入れ直し：挿入方向に押し返す力が f_jam を jam_steps 続けて超えたら「噛み込み」と判定し、
     back_m 引き戻し、jam_dz だけ下げてから再び押し込む（8 秒以内に 1 回まで）。

挿入フェーズ（搬送〜挿入）の判定：左右のグリッパ指令がともに「閉」になった時点の手先の高さ（順運動学）を覚え、
両手がそこから lift_min 以上持ち上がっている間を対象とする。DAgger 後の方策は把持の前から両手が近い（0.29 m）ため、
手先の距離では判定できない（プローブで確認）。報酬段階や物体の位置は使わない。
力の基準値（棒の重さ・把持の偏り）は、持ち上げ直後の base_steps ステップ（接触前）の中央値とする。
"""
from __future__ import annotations

import mujoco
import numpy as np

JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
FINGERS = ["10_left_gripper_finger", "10_right_gripper_finger"]
ACT = {"left": slice(0, 6), "right": slice(7, 13)}
GRIP = {"left": 6, "right": 13}
CLOSE_TH = 0.4

DEFAULT = dict(
    lift_min=0.03,      # [m] 把持時から両手がこれ以上持ち上がったら挿入フェーズ
    base_steps=25,      # 持ち上げ直後、力の基準値を平均するステップ数（0.5 s）
    ramp_s=0.3,         # [s] 補正をかけ始めるときの立ち上がり時間
    # G1
    z_bias=0.0,         # [m] 下げる量（右手の棒を下げ、左手の筒を上げる合計）
    y_bias=0.0,         # [m] 棒を筒に対して +y（ワールド。筒の座標系とほぼ一致：実測で軸のずれ < 0.01）へずらす量
    split=1.0,          # 右手に割り当てる割合（1.0 = 右手だけ下げる）
    # G2
    ins_adm=False,
    k_ins=0.0002,       # [m/N/step] F⊥ 1 N あたり 1 ステップで逃がす量
    f_dead=3.0,         # [N] 不感帯
    dx_ins_max=0.012,   # [m] 逃がし量の上限
    leak=0.98,          # 力がないときの戻り（毎ステップこの割合に戻す）
    # G3
    jam=False,
    f_jam=15.0,         # [N] 挿入方向に押し返す力のしきい値
    jam_steps=15,       # この連続ステップ（0.3 s）で噛み込みと判定
    back_m=0.015,       # [m] 引き戻し量
    jam_dz=0.004,       # [m] 入れ直し時に追加で下げる量
    max_jam=1,
    damping=1e-3,
)


class Arm:
    def __init__(self, m, d, side: str, damping: float):
        pre = f"vx300s_{side}/"
        self.m, self.d, self.damping = m, d, damping
        self.dofs = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, pre + j)] for j in JOINTS]
        self.body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, pre + "gripper_link")
        self.fingers = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, pre + g) for g in FINGERS}
        self.own = {i for i in range(m.ngeom) if mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) and
                    mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i).startswith(pre)}

    def pos(self) -> np.ndarray:
        return self.d.xpos[self.body].copy()

    def jac_pinv(self) -> np.ndarray:
        jp = np.zeros((3, self.m.nv))
        mujoco.mj_jacBody(self.m, self.d, jp, None, self.body)
        J = jp[:, self.dofs]
        return J.T @ np.linalg.inv(J @ J.T + self.damping * np.eye(3))

    def finger_force(self) -> np.ndarray:
        """指が自分の腕以外（棒・筒・台）から受ける力の合計（ワールド座標, N）＝手首の力センサー相当。"""
        f6, F = np.zeros(6), np.zeros(3)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            if c.geom1 in self.fingers and c.geom2 not in self.own:
                sign = -1.0
            elif c.geom2 in self.fingers and c.geom1 not in self.own:
                sign = 1.0
            else:
                continue
            mujoco.mj_contactForce(self.m, self.d, i, f6)
            F += sign * (c.frame.reshape(3, 3).T @ f6[:3])
        return F


class InsertAssist:
    def __init__(self, physics, params: dict | None = None, dt: float = 0.02):
        self.p = dict(DEFAULT, **(params or {}))
        m, d = physics.model.ptr, physics.data.ptr
        self.L = Arm(m, d, "left", self.p["damping"])
        self.R = Arm(m, d, "right", self.p["damping"])
        self.dt = dt
        self.active = self.p["z_bias"] != 0 or self.p["y_bias"] != 0 or self.p["ins_adm"] or self.p["jam"]
        self.t_in = None
        self.z0 = None
        self.f_base = np.zeros(3)
        self.dx_adm = np.zeros(3)
        self.jam_cnt = 0
        self.n_jam = 0
        self.jam_phase = 0      # 0=なし, 1=引き戻し中, 2=入れ直し中
        self.jam_t = 0
        self.jam_extra = np.zeros(3)
        self.n_steps = 0
        self.log = []

    def __call__(self, step: int, a: np.ndarray) -> np.ndarray:
        if not self.active:
            return a
        p = self.p
        both_closed = a[GRIP["left"]] < CLOSE_TH and a[GRIP["right"]] < CLOSE_TH
        pl, pr = self.L.pos(), self.R.pos()
        if not both_closed:
            self.z0 = None
            self.t_in = None
            self.dx_adm *= p["leak"]
            return a
        if self.z0 is None:
            self.z0 = (pl[2], pr[2])
        lifted = pl[2] - self.z0[0] > p["lift_min"] and pr[2] - self.z0[1] > p["lift_min"]
        if not lifted:
            self.t_in = None
            return a
        axis = pl - pr
        dist = np.linalg.norm(axis)
        F = self.R.finger_force()
        if self.t_in is None:
            self.t_in = step
            self.f_hist = []
        if step - self.t_in < p["base_steps"]:
            self.f_hist.append(F)
            self.f_base = np.median(np.array(self.f_hist), axis=0)  # 一瞬の大きな力（めり込み）に引っ張られないよう中央値
        self.n_steps += 1
        u = axis / max(dist, 1e-6)  # 右手→左手（挿入方向）
        ramp = min(1.0, (step - self.t_in) * self.dt / max(p["ramp_s"], 1e-6))
        dF = F - self.f_base if step - self.t_in >= p["base_steps"] else np.zeros(3)

        # G1：上下の系統ずれの較正
        dxr = np.array([0.0, p["y_bias"], -p["z_bias"]]) * p["split"] * ramp
        dxl = np.array([0.0, -p["y_bias"], p["z_bias"]]) * (1 - p["split"]) * ramp

        # G2：挿入方向に垂直な力にならう（アドミッタンス）
        if p["ins_adm"]:
            fperp = dF - (dF @ u) * u
            mag = np.linalg.norm(fperp)
            if mag > p["f_dead"]:
                self.dx_adm += p["k_ins"] * (mag - p["f_dead"]) * fperp / mag
                n = np.linalg.norm(self.dx_adm)
                if n > p["dx_ins_max"]:
                    self.dx_adm *= p["dx_ins_max"] / n
            else:
                self.dx_adm *= p["leak"]
            dxr = dxr + self.dx_adm

        # G3：噛み込み検知 → 引き戻して下げ、入れ直す
        if p["jam"]:
            f_push = -(dF @ u)  # 挿入方向に押し返される力
            if self.jam_phase == 0:
                self.jam_cnt = self.jam_cnt + 1 if f_push > p["f_jam"] else 0
                if self.jam_cnt >= p["jam_steps"] and self.n_jam < p["max_jam"]:
                    self.jam_phase, self.jam_t, self.n_jam = 1, 0, self.n_jam + 1
            if self.jam_phase:
                self.jam_t += 1
                k = 10  # 各段 10 ステップ（0.2 s）
                if self.jam_phase == 1:
                    s = min(1.0, self.jam_t / k)
                    self.jam_extra = -p["back_m"] * s * u + np.array([0, 0, -p["jam_dz"] * s])
                    if self.jam_t >= 2 * k:
                        self.jam_phase, self.jam_t = 2, 0
                else:
                    s = max(0.0, 1 - self.jam_t / k)
                    self.jam_extra = -p["back_m"] * s * u + np.array([0, 0, -p["jam_dz"]])
                    if self.jam_t >= k:
                        self.jam_phase = 0
                        self.jam_cnt = 0
            dxr = dxr + self.jam_extra

        a = a.copy()
        a[ACT["right"]] = a[ACT["right"]] + self.R.jac_pinv() @ dxr
        if np.any(dxl):
            a[ACT["left"]] = a[ACT["left"]] + self.L.jac_pinv() @ dxl
        self.log.append((step, float(np.linalg.norm(dF)), float(np.linalg.norm(self.dx_adm)), self.jam_phase))
        return a

    def summary(self) -> dict:
        return dict(ins_steps=int(self.n_steps), n_jam=int(self.n_jam))
