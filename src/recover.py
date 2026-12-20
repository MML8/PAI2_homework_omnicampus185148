"""H-E: 指先の接触力にもとづく把持の回復コントローラ（学習済み方策の指令に重ねる安全層）。

P4/P5 で分かった把持ミスの典型：右手（peg 側）の開いた指が peg の上に乗り、方策がそのまま下降を続けるため
押し付け力が 50→300 N と増え、peg を押さえ付けて掴めない（成功時の接触は 3 N 程度）。

このコントローラは方策の右腕の関節指令に、次の2つを重ねる。
 (1) 力制限（アドミッタンス制御）：指先の接触力ベクトル F が F_lim を超えたら、超過分に比例して
     手先を F の向き（物体から離れる向き）へ逃がす。手先の変位 dx をヤコビアンの減衰付き擬似逆行列で
     関節の変位 dq に変換する（運動学）。
 (2) やり直し：開いた指（把持前）で F_retry を超える力が、指先がテーブル接触の高さより h_min 以上浮いた状態で
     一定時間続いたら「物体の上に乗り上げた」把持失敗とみなし、
     手先を真上へ retreat_m 持ち上げ、方策が先読みしていた行動列を捨てて、現在の画像から推論し直させる。
使う信号は指先の接触力と関節角（＋関節角からの順運動学で求めた指先の高さ）のみ。報酬段階・物体の位置は使わない。
指先の高さを併用する理由：この方策は成功時も指でテーブルを数百 N で押すため、力の大きさだけでは
「テーブルを押している（正常）」と「peg の上に乗り上げた（異常）」を区別できない（docs/notes.md）。
"""
from __future__ import annotations

import mujoco
import numpy as np

R_ARM_JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]
R_PREFIX = "vx300s_right/"
R_FINGER_GEOMS = ["vx300s_right/10_left_gripper_finger", "vx300s_right/10_right_gripper_finger"]
R_ACT = slice(7, 13)  # action 内の右腕6関節
R_GRIP = 13           # action 内の右グリッパ（0=閉, 1=開）

DEFAULT = dict(
    f_lim=15.0,        # [N] これを超えたら逃がす（成功時の接近・把持の接触は 3〜8 N）
    k_adm=0.0004,      # [m/N/step] 超過 1 N あたり 1 ステップで逃がす量
    dx_max=0.04,       # [m] 逃がし量の上限
    decay=0.95,        # 力が下がったら逃がし量を毎ステップこの割合に戻す
    f_retry=30.0,      # [N] やり直し判定の力
    open_th=0.4,       # グリッパ指令がこれより開いているときだけやり直し判定（把持前）
    retry_steps=10,    # この連続ステップ数（0.2 s）超えたらやり直し
    z_table=0.0585,    # [m] 指ジオム中心の高さ：指がテーブルに接しているときの値（再生実験で確認）
    h_min=0.008,       # [m] これ以上浮いた状態での大きな力＝物体への乗り上げ
    retreat_m=0.04,    # [m] やり直し時に持ち上げる高さ
    retreat_steps=20,  # 持ち上げにかけるステップ数（0.4 s）
    max_retry=2,
    damping=1e-3,      # 減衰付き最小二乗の減衰
)


class GraspRecovery:
    def __init__(self, physics, params: dict | None = None, enable_adm=True, enable_retry=True):
        self.p = dict(DEFAULT, **(params or {}))
        self.enable_adm, self.enable_retry = enable_adm, enable_retry
        self.m, self.d = physics.model.ptr, physics.data.ptr
        m = self.m
        self.finger_ids = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g) for g in R_FINGER_GEOMS}
        # 右腕の全ジオム（指どうし・腕のリンクとの接触は除外するため）
        self.rarm_geoms = {i for i in range(m.ngeom)
                           if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "").startswith(R_PREFIX)}
        rbodies = {i for i in range(m.nbody) if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "").startswith(R_PREFIX)}
        self.rarm_geoms |= {i for i in range(m.ngeom) if m.geom_bodyid[i] in rbodies}
        self.dofs = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, R_PREFIX + j)] for j in R_ARM_JOINTS]
        self.qadr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, R_PREFIX + j)] for j in R_ARM_JOINTS]
        self.body = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, R_PREFIX + "gripper_link")
        self.reset()

    def reset(self):
        self.dx = np.zeros(3)
        self.over = 0
        self.n_retry = 0
        self.retreat_left = 0
        self.retreat_q0 = None
        self.retreat_dq = None
        self.events: list[tuple[int, str]] = []
        self.log_f = []    # 毎ステップの |F|
        self.log_dx = []   # 毎ステップの逃がし量 |dx|
        self.log_mode = []  # 0=方策のまま, 1=力制限が効いている, 2=やり直し中

    # ------------------------------------------------------------ 計測
    def finger_force(self) -> np.ndarray:
        """右指が右腕以外（peg・socket・テーブル）から受ける力の合計（ワールド座標, N）。"""
        f6 = np.zeros(6)
        F = np.zeros(3)
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            g1, g2 = c.geom1, c.geom2
            if g1 in self.finger_ids and g2 not in self.rarm_geoms:
                sign = -1.0  # 法線は geom1→geom2 向き。geom1（指）が受ける力は逆向き
            elif g2 in self.finger_ids and g1 not in self.rarm_geoms:
                sign = 1.0
            else:
                continue
            mujoco.mj_contactForce(self.m, self.d, i, f6)
            fw = c.frame.reshape(3, 3).T @ f6[:3]
            F += sign * fw
        return F

    def finger_height(self) -> float:
        """指先の高さ（テーブル接触時を 0 とする, m）。関節角から順運動学で求まる量（MuJoCo の計算結果を使用）。"""
        return min(self.d.geom_xpos[i][2] for i in self.finger_ids) - self.p["z_table"]

    def jac_pinv(self) -> np.ndarray:
        jp = np.zeros((3, self.m.nv))
        mujoco.mj_jacBody(self.m, self.d, jp, None, self.body)
        J = jp[:, self.dofs]  # 3x6
        lam = self.p["damping"]
        return J.T @ np.linalg.inv(J @ J.T + lam * np.eye(3))  # 6x3

    # ------------------------------------------------------------ 制御
    def __call__(self, step: int, a: np.ndarray, policy=None) -> np.ndarray:
        """方策の指令 a(14) を受け取り、修正した指令を返す。やり直し開始時は policy.reset() で行動列を捨てる。"""
        p = self.p
        a = a.copy()
        F = self.finger_force()
        fmag = float(np.linalg.norm(F))
        mode = 0

        if self.retreat_left > 0:  # やり直し中：持ち上げ軌道を出す（方策の右腕指令は使わない）
            k = p["retreat_steps"] - self.retreat_left + 1
            a[R_ACT] = self.retreat_q0 + self.retreat_dq * min(1.0, k / p["retreat_steps"])
            a[R_GRIP] = max(a[R_GRIP], 0.8)  # 開いたまま上げる
            self.retreat_left -= 1
            if self.retreat_left == 0:
                self.dx[:] = 0
                if policy is not None:
                    policy.reset()  # 先読みの行動列を捨て、次のステップで現在の画像から推論し直す
                self.events.append((step, "resume"))
            mode = 2
        else:
            # (2) やり直し判定
            if (self.enable_retry and a[R_GRIP] > p["open_th"] and fmag > p["f_retry"]
                    and self.finger_height() > p["h_min"]):
                self.over += 1
            else:
                self.over = 0
            if self.enable_retry and self.over >= p["retry_steps"] and self.n_retry < p["max_retry"]:
                self.n_retry += 1
                self.over = 0
                q_now = np.array([self.d.qpos[i] for i in self.qadr])
                self.retreat_q0 = q_now
                self.retreat_dq = self.jac_pinv() @ np.array([0.0, 0.0, p["retreat_m"]])
                self.retreat_left = p["retreat_steps"]
                self.events.append((step, f"retry{self.n_retry}"))
                a[R_ACT] = q_now
                mode = 2
            elif self.enable_adm:
                # (1) 力制限（アドミッタンス）：超過分だけ F の向きへ逃がす。下がれば徐々に戻す
                # 把持前（グリッパ指令が開）だけ効かせる。把持後・挿入中の接触力には介入しない
                if a[R_GRIP] > p["open_th"] and fmag > p["f_lim"] and self.finger_height() > p["h_min"]:
                    self.dx += p["k_adm"] * (fmag - p["f_lim"]) * F / fmag
                    n = np.linalg.norm(self.dx)
                    if n > p["dx_max"]:
                        self.dx *= p["dx_max"] / n
                    mode = 1
                else:
                    self.dx *= p["decay"]
                if np.linalg.norm(self.dx) > 1e-5:
                    a[R_ACT] = a[R_ACT] + self.jac_pinv() @ self.dx
                    mode = max(mode, 1)
        self.log_f.append(fmag)
        self.log_dx.append(float(np.linalg.norm(self.dx)))
        self.log_mode.append(mode)
        return a

    def arrays(self) -> dict:
        return dict(ctrl_fmag=np.array(self.log_f, np.float32), ctrl_dx=np.array(self.log_dx, np.float32),
                    ctrl_mode=np.array(self.log_mode, np.int8), ctrl_n_retry=np.int8(self.n_retry),
                    ctrl_events=np.array([f"{s}:{e}" for s, e in self.events] or [""]))
