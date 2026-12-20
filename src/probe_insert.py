"""P5.8：挿入補助（G1〜G3）の調整用プローブ。数エピソードを動かし、挿入フェーズの力と相対位置の時系列を表示する。

物体の位置（相対ずれ）は表示（分析）用で、制御には使わない。
実行例: .venv\\Scripts\\python.exe src/probe_insert.py --policy models/dagger3/step_012000 --seeds 1000 1001 --params '{"z_bias":0.007}'
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import truststore

truststore.inject_into_ssl()
import gymnasium as gym  # noqa: E402
import gym_aloha  # noqa: E402,F401
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from lerobot.envs.utils import preprocess_observation  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from augment import Augmenter, set_exec  # noqa: E402
from env_check import load_policy  # noqa: E402


def rel_z(physics) -> float:
    q = physics.data.qpos[16:]
    Rs = R.from_quat(q[10:14][[1, 2, 3, 0]])
    return float(Rs.inv().apply(q[0:3] - q[7:10])[2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="models/dagger3/step_012000")
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--params", default="{}")
    ap.add_argument("--every", type=int, default=5)
    args = ap.parse_args()
    params = json.loads(args.params)
    cfg = yaml.safe_load(open(ROOT / "configs" / "eval.yaml", encoding="utf-8"))
    cfg["policy_repo"] = str(ROOT / args.policy)
    torch.backends.cudnn.deterministic = True
    policy, pre, post = load_policy(cfg)
    env = gym.make(cfg["env_id"], obs_type=cfg["obs_type"], max_episode_steps=400)
    ph = env.unwrapped._env.physics
    for seed in args.seeds:
        obs, _ = env.reset(seed=seed)
        set_exec(policy, params)
        policy.reset(); pre.reset(); post.reset()
        aug = Augmenter(ph, params)
        ins = aug.ins
        t3, res = -1, False
        print(f"=== seed {seed}")
        for step in range(400):
            o = preprocess_observation(obs)
            o["task"] = [""]
            with torch.inference_mode():
                a = post(policy.select_action(pre(o))).squeeze(0).cpu().numpy()
            a = aug(step, a, policy)
            obs, r, term, _, info = env.step(a)
            if r >= 3 and t3 < 0:
                t3 = step
            dist = np.linalg.norm(ins.L.pos() - ins.R.pos())
            if dist < 0.36 and step % args.every == 0:
                F = ins.R.finger_force()
                base = ins.f_base if ins.f_base is not None else np.zeros(3)
                dF = F - base
                u = (ins.L.pos() - ins.R.pos()) / dist
                print(f"t={step * 0.02:4.2f} r={int(r)} dist={dist:.3f} relz={rel_z(ph) * 1000:6.1f}mm "
                      f"dF=({dF[0]:6.1f},{dF[1]:6.1f},{dF[2]:6.1f}) push={-(dF @ u):6.1f} "
                      f"adm={np.linalg.norm(ins.dx_adm) * 1000:4.1f}mm jam={ins.jam_phase}")
            if term:
                res = bool(info.get("is_success", False))
                break
        print(f"seed {seed}: success={res} steps={step + 1} t3={t3 * 0.02:.2f}s", aug.summary())


if __name__ == "__main__":
    main()
