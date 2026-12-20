"""H-F 段階④'：物体の位置を知っている「先生役」のスクリプト制御（特権的教師）。

1. 手先（エンドエフェクタ）を目標姿勢へ動かすモーションキャプチャ拘束付きの環境（gym_aloha の
   bimanual_viperx_end_effector_insertion.xml、mocap が手先を引っ張る）で、peg と socket の位置から作った
   経由点の軌道を実行し、各時刻の関節角を記録する（逆運動学をシミュレータに解かせる）。
2. 記録した関節角とグリッパ指令を、評価と同じ関節角指令の環境（AlohaInsertion-v0）で再生し、
   成功したものだけを実演データ（画像・関節角・指令）として保存する。ACT の原論文と同じ作り方。
物体の位置を使うのは教師だけ。学習する方策（生徒）は従来どおり画像と関節角しか見ない。

実行例: python src/scripted_expert.py --seeds 4000 4010 --check
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import numpy as np
from dm_control import mujoco
from dm_control.rl import control
from gym_aloha.constants import DT, START_ARM_POSE
from gym_aloha.tasks.sim_end_effector import InsertionEndEffectorTask
from gym_aloha.utils import sample_insertion_pose
from scipy.spatial.transform import Rotation, Slerp

def _R(q_wxyz):
    w, x, y, z = q_wxyz
    return Rotation.from_quat([x, y, z, w])


def _wxyz(r: Rotation):
    x, y, z, w = r.as_quat()
    return np.array([w, x, y, z])


ASSETS = Path(__import__("gym_aloha").__file__).parent / "assets"
ROOT = Path(__file__).resolve().parents[1]

PLAN = dict(  # 経由点の時刻（ステップ, 50 Hz）と位置・角度（指先中心＝ツール点の座標, m）。--check で成否を見ながら調整
    t_above=80, t_down=125, t_hold=140, t_close=160, t_grip=175, t_lift=215, t_meet=275, t_insert=340, t_end=400,
    pitch_deg=90.0,      # 手先を y 軸まわりに傾けて上から掴む角度
    tool=0.135,          # gripper_link 原点から把持点までの距離（指メッシュは 0.064〜0.154 m、先端寄りで掴む）
    z_above=0.10,        # 物体の上で待つ高さ
    dz_peg=0.012, dz_socket=0.012,  # 掴むときの指先中心の高さ（物体中心からの差）
    lift=0.12,           # 持ち上げ後の高さ
    meet=(0.0, 0.5, 0.20), sep_meet=0.24, sep_insert=0.04,  # 左右ツール点の x 方向の間隔（挿入完了は ≤0.10）
    z_off_r=0.0,         # 右手（peg）の高さの補正（把持中のずれを打ち消す）
    align=True, center_sep_insert=0.07,  # 挿入時に peg 中心を socket 軸へ合わせる（中心間隔 ≤0.10 で pin に接触）
)
PEG_Z, SOCKET_Z = 0.01, 0.022  # 机に置かれた状態の中心高さ（形状から：peg 半高 0.01、socket 底板 -0.02±0.002）


class _Task(InsertionEndEffectorTask):
    def __init__(self, seed):
        super().__init__(random=np.random.RandomState(seed))
        self.seed = seed

    def initialize_episode(self, physics):
        self.initialize_robots(physics)
        peg, socket = sample_insertion_pose(self.seed)  # 評価環境と同じ初期配置
        physics.named.data.qpos[-14:-7] = peg
        physics.named.data.qpos[-7:] = socket
        # モーションキャプチャ拘束の相対姿勢を恒等にし（手先リンク＝mocap）、mocap を現在の手先姿勢に合わせる
        physics.model.eq_data[:, 3:6] = 0.0
        physics.model.eq_data[:, 6:10] = [1.0, 0.0, 0.0, 0.0]
        physics.forward()
        for i, side in enumerate(["left", "right"]):
            physics.data.mocap_pos[i] = physics.named.data.xpos[f"vx300s_{side}/gripper_link"]
            physics.data.mocap_quat[i] = physics.named.data.xquat[f"vx300s_{side}/gripper_link"]
        super(InsertionEndEffectorTask, self).initialize_episode(physics)  # 親の乱数配置は使わない


def make_ee_env(seed):
    physics = mujoco.Physics.from_xml_path(str(ASSETS / "bimanual_viperx_end_effector_insertion.xml"))
    return control.Environment(physics, _Task(seed), float("inf"), control_timestep=DT, n_sub_steps=None,
                               flat_observation=False)


def _interp(wps, t):
    for a, b in zip(wps[:-1], wps[1:]):
        if a["t"] <= t <= b["t"]:
            r = (t - a["t"]) / max(b["t"] - a["t"], 1)
            xyz = a["xyz"] + r * (b["xyz"] - a["xyz"])
            q = _wxyz(Slerp([0, 1], Rotation.concatenate([_R(a["quat"]), _R(b["quat"])]))(r))
            g = a["g"] + r * (b["g"] - a["g"])
            return xyz, q, g
    w = wps[-1]
    return w["xyz"], w["quat"], w["g"]


def _arm(init_pose, obj_xyz, dz, meet_tool, p):
    """片腕の経由点（ツール点の目標）を、手先リンクの目標（mocap）に直して返す。"""
    q0 = _R(init_pose[3:])
    qg = q0 * Rotation.from_rotvec([0.0, np.deg2rad(p["pitch_deg"]), 0.0])  # 局所 y 軸まわり＝指先を下へ
    tool0 = init_pose[:3] + q0.apply([p["tool"], 0, 0])
    pts = [(0, tool0, q0, 0.0),
           (p["t_above"], obj_xyz + [0, 0, p["z_above"]], qg, 1.0),
           (p["t_down"], obj_xyz + [0, 0, dz], qg, 1.0),
           (p["t_hold"], obj_xyz + [0, 0, dz], qg, 1.0),  # 手先が目標に追いつくまで待ってから閉じる
           (p["t_close"], obj_xyz + [0, 0, dz], qg, 0.0),
           (p["t_grip"], obj_xyz + [0, 0, dz], qg, 0.0),  # 閉じ切るまで待つ
           (p["t_lift"], obj_xyz + [0, 0, p["lift"]], qg, 0.0),
           (p["t_meet"], meet_tool[0], qg, 0.0),
           (p["t_insert"], meet_tool[1], qg, 0.0),
           (p["t_end"], meet_tool[1], qg, 0.0)]
    return [dict(t=t, xyz=np.asarray(x, float), quat=_wxyz(q), g=g) for t, x, q, g in pts]  # xyz はツール点の目標


def trajectories(init_l, init_r, peg_xyz, socket_xyz, p=PLAN):
    m = np.array(p["meet"])
    peg = np.array([peg_xyz[0], peg_xyz[1], PEG_Z])
    sock = np.array([socket_xyz[0], socket_xyz[1], SOCKET_Z])
    # socket（左手）と peg（右手）の中心を、挿入軸（x）上で sep だけ離して向かい合わせる。掴んだ高さの差も保つ
    L = _arm(init_l, sock, p["dz_socket"], [m + [-p["sep_meet"] / 2, 0, 0], m + [-p["sep_insert"] / 2, 0, 0]], p)
    dz = p["dz_peg"] - p["dz_socket"] + p["z_off_r"]  # 両者の中心高さがそろうツール点の高さの差
    R = _arm(init_r, peg, p["dz_peg"], [m + [p["sep_meet"] / 2, 0, dz], m + [p["sep_insert"] / 2, 0, dz]], p)
    return L, R


def rollout_ee(seed, p=PLAN, trace=False):
    """EE 環境で教師軌道を実行し、関節角指令列 (T,14) と EE 環境での最大報酬を返す。"""
    env = make_ee_env(seed)
    ts = env.reset()
    obs = ts.observation
    peg = env.physics.named.data.qpos[-14:-11].copy()
    sock = env.physics.named.data.qpos[-7:-4].copy()
    L, R = trajectories(obs["mocap_pose_left"], obs["mocap_pose_right"], peg, sock, p)
    joints, rmax, tr = [], 0, []
    ph = env.physics
    for t in range(int(p["t_end"])):
        xl, ql, gl = _interp(L, t)
        xr, qr, gr = _interp(R, t)
        # 手先の姿勢は目標どおりに回りきらないことがあるので、実際の姿勢からツール点が目標に来る手先位置を毎回計算する
        ml = xl - ph.named.data.xmat["vx300s_left/gripper_link"].reshape(3, 3)[:, 0] * p["tool"]
        mr = xr - ph.named.data.xmat["vx300s_right/gripper_link"].reshape(3, 3)[:, 0] * p["tool"]
        ts = env.step(np.concatenate([ml, ql, [gl], mr, qr, [gr]]))
        q = ts.observation["qpos"].copy()
        q[6], q[13] = gl, gr  # グリッパは実測でなく指令値（関節角指令の環境でもそのまま使う）
        joints.append(q)
        r = insertion_reward(env.physics)
        rmax = max(rmax, r)
        if trace:
            tool = lambda sd: (ph.named.data.xpos[f"vx300s_{sd}/gripper_link"]  # noqa: E731
                               + ph.named.data.xmat[f"vx300s_{sd}/gripper_link"].reshape(3, 3)[:, 0] * p["tool"])
            tr.append(dict(t=t, r=r, tgtL=xl, tgtR=xr, linkL=tool("left").copy(), linkR=tool("right").copy(),
                           peg=ph.named.data.qpos[-14:-11].copy(), sock=ph.named.data.qpos[-7:-4].copy()))
    return (np.array(joints), rmax, tr) if trace else (np.array(joints), rmax)


def insertion_reward(physics):
    pairs = set()
    for i in range(physics.data.ncon):
        c = physics.data.contact[i]
        pairs.add((physics.model.id2name(c.geom1, "geom"), physics.model.id2name(c.geom2, "geom")))
    has = lambda a, b: (a, b) in pairs or (b, a) in pairs  # noqa: E731
    touch_l = any(has(f"socket-{k}", "vx300s_left/10_left_gripper_finger") for k in range(1, 5))
    touch_r = has("red_peg", "vx300s_right/10_right_gripper_finger")
    peg_table = has("red_peg", "table")
    sock_table = any(has(f"socket-{k}", "table") for k in range(1, 5))
    peg_sock = any(has("red_peg", f"socket-{k}") for k in range(1, 5))
    pin = has("red_peg", "pin")
    r = 0
    if touch_l and touch_r:
        r = 1
    if touch_l and touch_r and not peg_table and not sock_table:
        r = 2
    if peg_sock and not peg_table and not sock_table:
        r = 3
    if pin:
        r = 4
    return r


ARM_JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]


class JointExpert:
    """評価と同じ関節角指令の環境で、指先（ツール点）の目標軌道を閉ループの逆運動学で追う教師。
    毎ステップ、ツール点の位置誤差と手先の姿勢誤差から、減衰付き最小二乗（ヤコビアン擬似逆行列）で関節の
    変化量を求め、現在の関節角に足して指令する。物体の位置（特権情報）は軌道を作るときだけ使う。"""

    def __init__(self, physics, p=PLAN, k_rot=0.5, lam=1e-4, dq_max=0.08):
        import mujoco as mj
        self.mj, self.ph, self.p = mj, physics, p
        self.m, self.d = physics.model.ptr, physics.data.ptr
        self.k_rot, self.lam, self.dq_max = k_rot, lam, dq_max
        self.arm = {}
        for side in ["left", "right"]:
            jid = [mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_JOINT, f"vx300s_{side}/{j}") for j in ARM_JOINTS]
            self.arm[side] = dict(dof=[self.m.jnt_dofadr[j] for j in jid], qadr=[self.m.jnt_qposadr[j] for j in jid],
                                  body=mj.mj_name2id(self.m, mj.mjtObj.mjOBJ_BODY, f"vx300s_{side}/gripper_link"))
        peg = self.d.qpos[-14:-11].copy()
        sock = self.d.qpos[-7:-4].copy()
        poses = {}
        for side in ["left", "right"]:
            b = self.arm[side]["body"]
            poses[side] = np.concatenate([self.d.xpos[b], self.d.xquat[b]])
        self.L, self.R = trajectories(poses["left"], poses["right"], peg, sock, p)

    def _ik(self, side, tool_des, quat_des):
        mj, m, d, a = self.mj, self.m, self.d, self.arm[side]
        R = d.xmat[a["body"]].reshape(3, 3)
        tool = d.xpos[a["body"]] + R[:, 0] * self.p["tool"]
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        mj.mj_jac(m, d, jp, jr, tool, a["body"])
        J = np.vstack([jp[:, a["dof"]], jr[:, a["dof"]]])
        e_p = tool_des - tool
        e_r = (_R(quat_des) * Rotation.from_matrix(R).inv()).as_rotvec()
        e = np.concatenate([e_p, self.k_rot * e_r])
        dq = J.T @ np.linalg.solve(J @ J.T + self.lam * np.eye(6), e)
        n = np.abs(dq).max()
        if n > self.dq_max:
            dq *= self.dq_max / n
        q = np.array([d.qpos[i] for i in a["qadr"]])
        return q + dq

    def _aligned_right(self, t, xr):
        """挿入フェーズ：peg の実際の中心を socket の実際の軸上へ合わせる右手ツール点の目標（物体位置＝特権情報を使用）。"""
        p = self.p
        if t < p["t_meet"]:
            return xr
        d = self.d
        peg_c, sock_c = d.qpos[-14:-11].copy(), d.qpos[-7:-4].copy()
        sq = d.qpos[-4:]
        Rs = Rotation.from_quat([sq[1], sq[2], sq[3], sq[0]])
        r = min(1.0, (t - p["t_meet"]) / max(p["t_insert"] - p["t_meet"], 1))
        sep = p["sep_meet"] + r * (p["center_sep_insert"] - p["sep_meet"])  # peg 中心と socket 中心の目標間隔
        peg_des = sock_c + Rs.apply([sep, 0.0, 0.0])
        b = self.arm["right"]["body"]
        tool = d.xpos[b] + d.xmat[b].reshape(3, 3)[:, 0] * p["tool"]
        return tool + (peg_des - peg_c)

    def action(self, t):
        xl, ql, gl = _interp(self.L, t)
        xr, qr, gr = _interp(self.R, t)
        if self.p.get("align", True):
            xr = self._aligned_right(t, xr)
        return np.concatenate([self._ik("left", xl, ql), [gl], self._ik("right", xr, qr), [gr]]).astype(np.float32)


def expert_episode(env, seed, record=False, p=PLAN):
    """評価環境で教師を1エピソード動かす。成功・最大報酬・（record なら）画像・関節角・指令を返す。"""
    obs, _ = env.reset(seed=seed)
    ex = JointExpert(env.unwrapped._env.physics, p)
    img, st, act = [], [], []
    rmax, success = 0, False
    for t in range(int(p["t_end"])):
        a = ex.action(t)
        if record:
            img.append(obs["pixels"]["top"]); st.append(obs["agent_pos"].copy()); act.append(a)
        obs, r, term, trunc, info = env.step(a)
        rmax = max(rmax, int(r))
        if term:
            success = bool(info.get("is_success", False))
            break
    return success, rmax, t + 1, (img, st, act)


def main():
    import gymnasium as gym
    import gym_aloha  # noqa: F401
    import imageio

    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs=2, required=True, help="[start, end)")
    ap.add_argument("--check", action="store_true", help="保存せず成否だけ表示")
    ap.add_argument("--out", default=str(ROOT / "outputs" / "search" / "expert" / "demo"))
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.out)
    env = gym.make("gym_aloha/AlohaInsertion-v0", obs_type="pixels_agent_pos", max_episode_steps=PLAN["t_end"])
    n = ok = 0
    for seed in range(*args.seeds):
        if seed % args.nworkers != args.worker:
            continue
        if not args.check and (out / f"ep{seed:05d}.npz").exists():
            continue
        succ, rmax, steps, (img, st, act) = expert_episode(env, seed, record=not args.check)
        n += 1; ok += int(succ)
        print(f"seed={seed} success={succ} rmax={rmax} steps={steps}", flush=True)
        if succ and not args.check:
            out.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(out / f"ep{seed:05d}.mp4", img, fps=50, quality=9, macro_block_size=1)
            np.savez(out / f"ep{seed:05d}.npz", state=np.array(st, np.float32), action=np.array(act, np.float32), seed=np.int64(seed))
    print(f"成功 {ok}/{n}")


if __name__ == "__main__":
    main()
