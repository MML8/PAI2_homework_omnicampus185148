"""P7：元モデルとDAggerモデルを同じ初期配置で動かし、比較用の動画を保存する（方策のみ、8秒）。

使い方: python src/record_compare.py --seeds 5000 5001 5006
出力: outputs/videos/representative/compare_<model>_seed<seed>.mp4 と結果 compare_results.json
シードは確認実験（outputs/search/confirm_*）の結果から、元モデル=失敗・DAgger=成功の例と、DAgger=失敗の例を選んだ。
GPU推論の微小な非決定性で成否が確認実験と変わることがあるため、録画時の実際の結果を json に残す。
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
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from lerobot.envs.utils import preprocess_observation  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from augment import set_exec  # noqa: E402
from env_check import load_policy  # noqa: E402

MODELS = {"orig": None, "dagger1": "models/dagger1/step_012000"}


def rollout(env, policy, pre, post, seed: int):
    obs, _ = env.reset(seed=seed)
    set_exec(policy, {})
    policy.reset(); pre.reset(); post.reset()
    frames, rmax, success = [obs["pixels"]["top"]], 0, False
    for _ in range(400):
        o = preprocess_observation(obs)
        o["task"] = [""]
        o = pre(o)
        with torch.inference_mode():
            a = post(policy.select_action(o)).squeeze(0).cpu().numpy()
        obs, r, term, _, info = env.step(a)
        frames.append(obs["pixels"]["top"])
        rmax = max(rmax, int(r))
        if term:
            success = bool(info.get("is_success", False))
            break
    return frames, dict(success=success, max_reward=rmax, steps=len(frames) - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs" / "eval.yaml", encoding="utf-8"))
    torch.manual_seed(cfg["torch_seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    env = gym.make(cfg["env_id"], obs_type=cfg["obs_type"], max_episode_steps=400)
    out = ROOT / "outputs/videos/representative"
    res_path = out / "compare_results.json"
    res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}
    for name, path in MODELS.items():
        c = dict(cfg)
        if path:
            c["policy_repo"] = str(ROOT / path)
        policy, pre, post = load_policy(c)
        for s in args.seeds:
            frames, r = rollout(env, policy, pre, post, s)
            imageio.mimsave(out / f"compare_{name}_seed{s}.mp4", frames, fps=50, quality=8, macro_block_size=1)
            res[f"{name}_{s}"] = r
            print(name, s, r, flush=True)
        del policy
        torch.cuda.empty_cache()
    res_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
