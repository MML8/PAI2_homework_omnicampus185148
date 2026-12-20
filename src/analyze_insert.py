"""P5.8 診断：DAgger 後に残る失敗（挿入フェーズ）の原因を、接触時の棒と筒の相対位置で調べる。

※ 物体の正確な位置（obj_pose）は「原因の分析」と「較正値の算出」にだけ使う。制御（本番の入力）には使わない。
入力: outputs/search/<dir>/npz/pol/*.npz（--save-npz で保存した時系列）
出力: outputs/tables/p58_insert_bins.csv, p58_insert_diag.csv, p58_insert_episodes.csv, outputs/figures/p58_insert_offset.png
実行: .venv\\Scripts\\python.exe src/analyze_insert.py [--dir confirm_dagger3]
幾何（gym_aloha/assets/bimanual_viperx_insertion.xml）：棒は断面 20×20 mm（中心から ±10 mm）、
筒の内のりは ±18 mm（壁の中心 ±20 mm − 壁厚の半分 2 mm）→ すきまは上下左右それぞれ ±8 mm。摩擦係数 1.0、面取りなし。
"""
from __future__ import annotations

import argparse
import glob
from pathlib import Path

import gymnasium as gym
import gym_aloha  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
CLEAR_MM = 8.0
JOINTS = ["waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"]


def rel_pose(op: np.ndarray):
    """obj_pose 1行 → 筒の座標系での棒中心の位置 [m] と、棒軸と筒軸のなす角 [deg]。四元数は (w,x,y,z)。"""
    Rs = R.from_quat(op[10:14][[1, 2, 3, 0]])
    Rp = R.from_quat(op[3:7][[1, 2, 3, 0]])
    rel = Rs.inv().apply(op[0:3] - op[7:10])
    ang = np.degrees(np.arccos(abs(np.clip(Rp.apply([1, 0, 0]) @ Rs.apply([1, 0, 0]), -1, 1))))
    return rel, ang


class FK:
    """関節角 → 左右の gripper_link の位置（順運動学）。"""

    def __init__(self):
        env = gym.make("gym_aloha/AlohaInsertion-v0", obs_type="pixels_agent_pos")
        env.reset(seed=0)
        self.ph = env.unwrapped._env.physics
        m = self.ph.model
        self.adr = {s: [m.jnt_qposadr[m.name2id(f"vx300s_{s}/{j}", "joint")] for j in JOINTS] for s in ("left", "right")}
        self.body = {s: m.name2id(f"vx300s_{s}/gripper_link", "body") for s in ("left", "right")}

    def __call__(self, q14: np.ndarray):
        for k, s in enumerate(("left", "right")):
            for i, a in enumerate(self.adr[s]):
                self.ph.data.qpos[a] = q14[7 * k + i]
        self.ph.forward()
        return {s: self.ph.data.xpos[self.body[s]].copy() for s in ("left", "right")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="confirm_dagger3")
    args = ap.parse_args()
    fk = FK()
    rows = []
    for f in sorted(glob.glob(str(ROOT / f"outputs/search/{args.dir}/npz/pol/*.npz"))):
        z = np.load(f)
        n, t2, t3 = int(z["n_steps"]), int(z["first_step_ge"][1]), int(z["first_step_ge"][2])
        r = dict(seed=int(z["seed"]), success=bool(z["success"]), max_reward=int(z["max_reward"]), t3_s=t3 / 50)
        g = list(z["contact_groups"])
        last = slice(max(0, n - 50), n)
        r["peg_on_table_end"] = bool((z["contact"][last, g.index("peg_table"), 0] > 0).mean() > 0.5)
        if t3 >= 0:
            rel, ang = rel_pose(z["obj_pose"][t3 + 1])
            r.update(dy_mm=rel[1] * 1000, dz_mm=rel[2] * 1000, ang_deg=ang)
            # G0：動力学（負荷による追従誤差）の確認。指令した関節角と実際の関節角で手先の高さがどれだけ違うか
            q_cmd = z["action"][t3].copy()
            q_act = z["qpos"][t3 + 1]
            pc, pa = fk(q_cmd), fk(q_act)
            r["trk_dz_right_mm"] = (pa["right"][2] - pc["right"][2]) * 1000
            r["trk_dz_left_mm"] = (pa["left"][2] - pc["left"][2]) * 1000
            r["trk_rel_dz_mm"] = r["trk_dz_right_mm"] - r["trk_dz_left_mm"]
            r["grip_rel_dz_mm"] = (pa["right"][2] - pa["left"][2]) * 1000
        rel_end, ang_end = rel_pose(z["obj_pose"][n])
        r.update(end_dx_mm=rel_end[0] * 1000, end_dz_mm=rel_end[2] * 1000, end_ang_deg=ang_end)
        rows.append(r)
    df = pd.DataFrame(rows)
    out_t = ROOT / "outputs/tables"
    df.to_csv(out_t / "p58_insert_episodes.csv", index=False, float_format="%.3f")
    d = df.dropna(subset=["dz_mm"]).copy()
    d["fail"] = ~d.success
    bins = [-99, 0, 4, 8, 12, 16, 99]
    d["bin"] = pd.cut(d.dz_mm, bins, right=False)
    tb = d.groupby("bin", observed=False).agg(n=("fail", "size"), n_fail=("fail", "sum")).reset_index()
    tb["fail_rate"] = tb.n_fail / tb.n
    tb.to_csv(out_t / "p58_insert_bins.csv", index=False, float_format="%.3f")
    diag = []
    for c, lab in [("dz_mm", "接触時の上下ずれ"), ("dy_mm", "接触時の左右ずれ"), ("ang_deg", "接触時の相対角"),
                   ("grip_rel_dz_mm", "両手の高さの差（順運動学）"), ("trk_rel_dz_mm", "追従誤差による高さの差（動力学）")]:
        x = d[c].abs() if c in ("dy_mm",) else d[c]
        diag.append(dict(item=lab, col=c, succ_median=d.loc[~d.fail, c].median(), fail_median=d.loc[d.fail, c].median(),
                         auroc=roc_auc_score(d.fail, x), corr_with_dz=np.corrcoef(d[c], d.dz_mm)[0, 1]))
    diag = pd.DataFrame(diag)
    diag.to_csv(out_t / "p58_insert_diag.csv", index=False, float_format="%.3f")
    fails = df[~df.success]
    pd.set_option("display.width", 200)
    print(tb.to_string(index=False))
    print(diag.round(3).to_string(index=False))
    print(f"失敗 {len(fails)} 件：空中接触まで到達 {int((fails.max_reward >= 3).sum())}、最後に棒が台の上 {int(fails.peg_on_table_end.sum())}")
    print(f"上下ずれ 全体: 平均 {d.dz_mm.mean():.2f} mm, SD {d.dz_mm.std():.2f} mm")
    plot(d, tb, args.dir)


def plot(d: pd.DataFrame, tb: pd.DataFrame, src: str):
    plt.rcParams["font.family"] = ["Yu Gothic", "Meiryo", "sans-serif"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    b = np.arange(-12, 26, 2)
    ax.hist(d.loc[~d.fail, "dz_mm"], bins=b, color="#4C72B0", alpha=0.85, label=f"成功（{int((~d.fail).sum())}）")
    ax.hist(d.loc[d.fail, "dz_mm"], bins=b, color="#DD8452", alpha=0.85, label=f"失敗（{int(d.fail.sum())}）")
    for x in (-CLEAR_MM, CLEAR_MM):
        ax.axvline(x, color="k", ls="--", lw=1)
    ax.text(CLEAR_MM + 0.3, ax.get_ylim()[1] * 0.55, "すきまの限界\n±8 mm", fontsize=9)
    ax.set_xlabel("接触した瞬間の上下のずれ [mm]（ペグ中心 − ソケット中心、ソケットの座標系）")
    ax.set_ylabel("エピソード数")
    ax.set_title("(a) ずれの分布：失敗は上に 8 mm 以上ずれている")
    ax.legend(frameon=False, loc="upper left")
    ax = axes[1]
    lab = ["<0", "0–4", "4–8", "8–12", "12–16", "≥16"]
    ax.bar(lab, tb.fail_rate * 100, color=["#bbb", "#bbb", "#bbb", "#DD8452", "#DD8452", "#DD8452"])
    for i, (r, n) in enumerate(zip(tb.fail_rate, tb.n)):
        ax.text(i, r * 100 + 2, f"{r * 100:.0f}%\n(n={n})", ha="center", fontsize=9)
    ax.set_ylim(0, 115)
    ax.set_xlabel("上下のずれ [mm]")
    ax.set_ylabel("失敗率 [%]")
    ax.set_title("(b) すきま（8 mm）を超えると失敗率が急増")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.text(0.01, 0.01, f"出典: outputs/search/{src}/npz/pol/*.npz → outputs/tables/p58_insert_bins.csv（DAgger第3回・方策のみ、未使用シード5000–5299）",
             fontsize=8, color="gray")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ROOT / "outputs/figures/p58_insert_offset.png", dpi=150)


if __name__ == "__main__":
    main()
