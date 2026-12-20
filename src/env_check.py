"""P1: 学習済みACTで AlohaInsertion を1エピソード実行し、動画と報酬ログを保存する。

あわせて、接触力ロガー実装のために physics の接触データ（geom名・接触力）が取れるかを確認する。
実行: .venv\\Scripts\\python.exe src/env_check.py [--seed 0]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")  # Windows ではオフスクリーン描画に glfw を使う

import truststore

truststore.inject_into_ssl()  # HTTPS 検証に OS の証明書ストアを使う（この PC の TLS 環境向け）

import gymnasium as gym
import gym_aloha  # noqa: F401  環境登録のため
import imageio
import mujoco
import numpy as np
import torch
import yaml
from lerobot.envs.utils import preprocess_observation
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.update_status import set_current  # noqa: E402


def load_policy(cfg):
    policy = ACTPolicy.from_pretrained(cfg["policy_repo"])
    policy.to(cfg["device"]).eval()
    # 保存済み前処理の device は "cpu" なので、公式評価（lerobot_eval.py）と同様に上書きする
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=cfg["policy_repo"],
        preprocessor_overrides={"device_processor": {"device": cfg["device"]}},
    )
    return policy, pre, post


def contact_summary(physics):
    """その時点の全接触の (geom1名, geom2名, 法線力[N]) を返す。"""
    out = []
    f6 = np.zeros(6)
    for i in range(physics.data.ncon):
        c = physics.data.contact[i]
        n1 = physics.model.id2name(c.geom1, "geom")
        n2 = physics.model.id2name(c.geom2, "geom")
        mujoco.mj_contactForce(physics.model.ptr, physics.data.ptr, i, f6)
        out.append((n1, n2, float(f6[0])))  # f6[0] = 接触座標系の法線方向の力
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs" / "eval.yaml", encoding="utf-8"))
    torch.manual_seed(cfg["torch_seed"])

    set_current(f"P1: 学習済みACTで1エピソード実行中（seed={args.seed}）")
    t0 = time.time()
    policy, pre, post = load_policy(cfg)
    env = gym.make(cfg["env_id"], obs_type=cfg["obs_type"], max_episode_steps=cfg["max_steps"])
    physics = env.unwrapped._env.physics
    print(f"policy load: {time.time()-t0:.1f}s, device={cfg['device']}")

    obs, info = env.reset(seed=args.seed)
    policy.reset(); pre.reset(); post.reset()
    frames, rewards, contact_log = [obs["pixels"]["top"]], [], {}
    t1 = time.time()
    for step in range(cfg["max_steps"]):
        o = preprocess_observation(obs)
        o["task"] = [""]
        o = pre(o)
        with torch.inference_mode():
            action = policy.select_action(o)
        action = post(action)
        a = action.squeeze(0).cpu().numpy()
        obs, r, term, trunc, info = env.step(a)
        rewards.append(float(r))
        frames.append(obs["pixels"]["top"])
        for n1, n2, fn in contact_summary(physics):
            k = f"{n1} | {n2}"
            d = contact_log.setdefault(k, {"first_step": step, "n_steps": 0, "max_fn": 0.0})
            d["n_steps"] += 1
            d["max_fn"] = max(d["max_fn"], fn)
        if term or trunc:
            break
    sim_s = time.time() - t1
    n = len(rewards)
    success = bool(info.get("is_success", False))
    first_step = {k: (rewards.index(k) if k in rewards else None) for k in [1.0, 2.0, 3.0, 4.0]}
    print(f"steps={n} ({n/cfg['fps']:.2f}s sim), success={success}, max_reward={max(rewards)}, wall={sim_s:.1f}s")
    print("first step reaching reward stage:", first_step)

    vdir = ROOT / "outputs" / "videos" / "representative"
    vdir.mkdir(parents=True, exist_ok=True)
    vpath = vdir / f"p1_seed{args.seed:03d}.mp4"
    imageio.mimsave(vpath, frames, fps=cfg["fps"])

    log = {
        "seed": args.seed, "steps": n, "success": success, "max_reward": max(rewards),
        "first_step_reaching_stage": first_step, "wall_s": round(sim_s, 2), "rewards": rewards,
        "contact_pairs": dict(sorted(contact_log.items(), key=lambda kv: -kv[1]["n_steps"])),
        "geom_names": [physics.model.id2name(i, "geom") for i in range(physics.model.ngeom)],
        "video": str(vpath.relative_to(ROOT)).replace("\\", "/"),
    }
    tdir = ROOT / "outputs" / "logs"
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / f"p1_seed{args.seed:03d}.json").write_text(json.dumps(log, ensure_ascii=False, indent=1), encoding="utf-8")
    print("video:", vpath)
    print("contact pairs seen (top 15 by steps):")
    for k, v in list(log["contact_pairs"].items())[:15]:
        print(f"  {k:70s} steps={v['n_steps']:4d} first={v['first_step']:4d} maxFn={v['max_fn']:.2f}N")


if __name__ == "__main__":
    main()
