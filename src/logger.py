"""1エピソード分の時系列ロガー（MuJoCo physics data から毎制御ステップ記録）。

記録する量（T = ステップ数, 50 Hz）:
  t            (T,)        時刻 [s]（そのステップの action 適用後）
  qpos         (T+1, 14)   方策に入る関節角 agent_pos（初期観測を含む）
  action       (T, 14)     方策の指令値
  reward       (T,)        報酬段階 0..4（※予測特徴量には使わない＝リーク防止）
  obj_pose     (T+1, 14)   peg と socket の位置・姿勢（physics qpos[16:]）※失敗分類用。予測特徴量には使わない
  contact      (T, G, 3)   接触グループ G ごとの [法線力の合計 N, 接線力の大きさの合計 N, 接触点数]
  contact_groups (G,)      グループ名
"""
from __future__ import annotations

import mujoco
import numpy as np

CONTACT_GROUPS = [
    "lfinger_socket",  # 左指–socket（左手の把持）
    "rfinger_peg",  # 右指–peg（右手の把持）
    "peg_socket",  # peg–socket（挿入中の接触）
    "peg_pin",  # peg–pin（挿入完了＝成功の接触）
    "peg_table",
    "socket_table",
    "finger_table",  # 左右どちらかの指–テーブル
    "lfinger_peg",  # 想定外：左指が peg に触れる
    "rfinger_socket",  # 想定外：右指が socket に触れる
    "other",  # 上記以外（指同士、アームのリンクと物体など）
]
_GIDX = {g: i for i, g in enumerate(CONTACT_GROUPS)}


def _kind(name: str | None) -> str:
    if not name:
        return "other"
    if name == "red_peg":
        return "peg"
    if name.startswith("socket-"):
        return "socket"
    if name == "pin":
        return "pin"
    if name == "table":
        return "table"
    if "finger" in name:
        if name.startswith("vx300s_left/"):
            return "lfinger"
        if name.startswith("vx300s_right/"):
            return "rfinger"
    return "other"


_PAIR2GROUP = {
    frozenset(["lfinger", "socket"]): "lfinger_socket",
    frozenset(["rfinger", "peg"]): "rfinger_peg",
    frozenset(["peg", "socket"]): "peg_socket",
    frozenset(["peg", "pin"]): "peg_pin",
    frozenset(["peg", "table"]): "peg_table",
    frozenset(["socket", "table"]): "socket_table",
    frozenset(["lfinger", "table"]): "finger_table",
    frozenset(["rfinger", "table"]): "finger_table",
    frozenset(["lfinger", "peg"]): "lfinger_peg",
    frozenset(["rfinger", "socket"]): "rfinger_socket",
}


class EpisodeLogger:
    def __init__(self, physics):
        self.physics = physics
        m = physics.model
        # geom id → グループ判定用の種類（名前の解決は最初に1回だけ）
        self._geom_kind = [_kind(m.id2name(i, "geom")) for i in range(m.ngeom)]
        self._f6 = np.zeros(6)
        self.t, self.qpos, self.action, self.reward, self.obj_pose, self.contact = [], [], [], [], [], []

    def _obj_pose(self):
        return self.physics.data.qpos[16:].copy()

    def _contacts(self) -> np.ndarray:
        out = np.zeros((len(CONTACT_GROUPS), 3))
        m, d = self.physics.model, self.physics.data
        for i in range(d.ncon):
            c = d.contact[i]
            k1, k2 = self._geom_kind[c.geom1], self._geom_kind[c.geom2]
            g = _PAIR2GROUP.get(frozenset([k1, k2]), "other")
            mujoco.mj_contactForce(m.ptr, d.ptr, i, self._f6)  # 接触座標系: [法線, 接線1, 接線2, トルク×3]
            gi = _GIDX[g]
            out[gi, 0] += abs(self._f6[0])
            out[gi, 1] += float(np.hypot(self._f6[1], self._f6[2]))
            out[gi, 2] += 1
        return out

    def reset(self, agent_pos):
        self.qpos.append(np.asarray(agent_pos, dtype=np.float32).copy())
        self.obj_pose.append(self._obj_pose())

    def step(self, t, action, reward, agent_pos):
        self.t.append(t)
        self.action.append(np.asarray(action, dtype=np.float32).copy())
        self.reward.append(reward)
        self.qpos.append(np.asarray(agent_pos, dtype=np.float32).copy())
        self.obj_pose.append(self._obj_pose())
        self.contact.append(self._contacts())

    def arrays(self) -> dict:
        return {
            "t": np.asarray(self.t, dtype=np.float32),
            "qpos": np.stack(self.qpos).astype(np.float32),
            "action": np.stack(self.action).astype(np.float32),
            "reward": np.asarray(self.reward, dtype=np.int8),
            "obj_pose": np.stack(self.obj_pose).astype(np.float32),
            "contact": np.stack(self.contact).astype(np.float32),
            "contact_groups": np.array(CONTACT_GROUPS),
        }
