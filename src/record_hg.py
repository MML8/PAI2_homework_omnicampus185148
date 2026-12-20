"""公開用の代表動画：H-G（位置補正）の有無を同じ初期配置で動かし、動画を保存する。

使い方: python src/record_hg.py --seeds 1007 1008 1003
出力: outputs/videos/representative/hg/<cond>_seed<seed>.mp4 と結果 results.json
  cond = pol（DAgger第3回の方策のみ） / z3（同じ方策＋挿入前の位置補正 下 3mm）
シードは探索の結果（outputs/search/calib_dagger3 と g2_dagger3）から、
補正で失敗→成功に変わった例（1007, 1008）と、成功→失敗に変わった例（1003）を選んだ。
制御は探索と同じ src/search_worker.py の run_job。GPU 推論の微小な非決定性で成否が変わることがあるため、
録画時の実際の結果を json に残す。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")

import truststore

truststore.inject_into_ssl()
import gymnasium as gym  # noqa: E402
import gym_aloha  # noqa: E402,F401
import imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from env_check import load_policy  # noqa: E402
from record_grid import FrameRecorder  # noqa: E402
from search_worker import run_job  # noqa: E402

POLICY = "models/dagger3/step_012000"
CONDS = {"pol": {}, "z3": {"z_bias": 0.003}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[1007, 1008, 1003])
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs" / "eval.yaml", encoding="utf-8"))
    torch.manual_seed(cfg["torch_seed"]); np.random.seed(cfg["torch_seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p = load_policy(dict(cfg, policy_repo=str(ROOT / POLICY)))
    env = FrameRecorder(gym.make(cfg["env_id"], obs_type=cfg["obs_type"], max_episode_steps=400))
    out = ROOT / "outputs/videos/representative/hg"
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for s in args.seeds:
        for c, params in CONDS.items():
            r = run_job(env, *p, params, s, 400)
            imageio.mimsave(out / f"{c}_seed{s}.mp4", env.frames, fps=50, quality=8, macro_block_size=1)
            res[f"{c}_{s}"] = dict(success=r["success"], max_reward=r["max_reward"], steps=r["steps"])
            print(c, s, res[f"{c}_{s}"], flush=True)
    (out / "results.json").write_text(json.dumps(dict(policy=POLICY, conds=CONDS, results=res), ensure_ascii=False,
                                                  indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
