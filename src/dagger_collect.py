"""H-F 段階④'：DAgger（Dataset Aggregation）のデータ収集。

生徒（学習中の ACT）を評価環境で動かし、生徒が実際に訪れた各状態で、教師（scripted_expert.JointExpert：
物体の位置を知っている閉ループ制御）が出す正解の指令をラベルとして記録する。実行するのは生徒の指令
（確率 beta で教師の指令）。こうして集めた「生徒がずれた状態での正解」を教師の実演に足して学習し直すと、
模倣学習の誤差の積み重なり（少しずれると見たことのない状態に入り、さらにずれる）を抑えられる。
成否にかかわらず全エピソードを保存する（ラベルは常に教師の指令）。
出力: <out>/ep<seed>.mp4（上カメラ）, <out>/ep<seed>.npz（state, action=教師ラベル, student, success）

実行例: python src/dagger_collect.py --policy models/ft_expert/step_030000 --seeds 6000 6300 --out outputs/search/dagger1/demo --worker 0 --nworkers 4
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")
import truststore

truststore.inject_into_ssl()

import gymnasium as gym
import gym_aloha  # noqa: F401
import imageio
import numpy as np
import torch
import yaml
from lerobot.envs.utils import preprocess_observation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from env_check import load_policy  # noqa: E402
from scripted_expert import PLAN, JointExpert  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--seeds", type=int, nargs=2, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--beta", type=float, default=0.0, help="各ステップで教師の指令を実行する確率")
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(ROOT / "configs" / "eval.yaml", encoding="utf-8"))
    cfg["policy_repo"] = str(ROOT / args.policy)
    torch.manual_seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    policy, pre, post = load_policy(cfg)
    env = gym.make(cfg["env_id"], obs_type=cfg["obs_type"], max_episode_steps=cfg["max_steps"])
    rng = np.random.default_rng(args.worker)
    n = ok = 0
    for seed in range(*args.seeds):
        if seed % args.nworkers != args.worker or (out / f"ep{seed:05d}.npz").exists():
            continue
        obs, _ = env.reset(seed=seed)
        policy.reset(); pre.reset(); post.reset()
        ex = JointExpert(env.unwrapped._env.physics, PLAN)
        img, st, lab, stu = [], [], [], []
        success = False
        for t in range(cfg["max_steps"]):
            o = preprocess_observation(obs)
            o["task"] = [""]
            with torch.inference_mode():
                a_s = post(policy.select_action(pre(o))).squeeze(0).cpu().numpy()
            a_e = ex.action(min(t, int(PLAN["t_end"]) - 1))  # 生徒が訪れた状態での教師の正解
            img.append(obs["pixels"]["top"]); st.append(obs["agent_pos"].copy())
            lab.append(a_e.astype(np.float32)); stu.append(a_s.astype(np.float32))
            a = a_e if rng.random() < args.beta else a_s
            obs, r, term, trunc, info = env.step(a)
            if term:
                success = bool(info.get("is_success", False))
                break
        n += 1; ok += int(success)
        imageio.mimsave(out / f"ep{seed:05d}.mp4", img, fps=50, quality=9, macro_block_size=1)
        np.savez(out / f"ep{seed:05d}.npz", state=np.array(st, np.float32), action=np.array(lab, np.float32),
                 student=np.array(stu, np.float32), seed=np.int64(seed), success=np.bool_(success))
        print(f"seed={seed} success={success} steps={len(lab)} | {ok}/{n}", flush=True)


if __name__ == "__main__":
    main()
