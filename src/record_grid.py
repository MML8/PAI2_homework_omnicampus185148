"""P7：最も成功率の高い条件（2モデル平均）を、未使用の初期配置で連続して動かし、並べて見せるための動画を保存する。

使い方: python src/record_grid.py --seeds 8000 8012
  （8000〜8011 の12回。初期配置は選ばずに連続で使う）
出力: outputs/videos/representative/grid_ens/seed<seed>.mp4 と結果 results.json
制御は確認実験（src/search_worker.py の run_job、条件 conf58_ens の "ens"）と同じ。
GPU 推論の微小な非決定性で成否が確認実験と変わることがあるため、録画時の実際の結果を json に残し、動画にはそれを表示する。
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
from search_worker import run_job  # noqa: E402

POLICY1 = "models/dagger1/step_012000"
POLICY2 = "models/dagger3/step_012000"


class FrameRecorder(gym.Wrapper):
    """上方カメラの画像を毎ステップ記録する（制御には影響しない）。"""

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.frames = [obs["pixels"]["top"]]
        return obs, info

    def step(self, a):
        obs, r, term, trunc, info = self.env.step(a)
        self.frames.append(obs["pixels"]["top"])
        return obs, r, term, trunc, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs=2, default=[8000, 8012], help="開始と終了（終了は含まない）")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(ROOT / "configs" / "eval.yaml", encoding="utf-8"))
    torch.manual_seed(cfg["torch_seed"]); np.random.seed(cfg["torch_seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    p1 = load_policy(dict(cfg, policy_repo=str(ROOT / POLICY1)))
    p2 = load_policy(dict(cfg, policy_repo=str(ROOT / POLICY2)))
    env = FrameRecorder(gym.make(cfg["env_id"], obs_type=cfg["obs_type"], max_episode_steps=400))
    out = ROOT / "outputs/videos/representative/grid_ens"
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for s in range(*args.seeds):
        r = run_job(env, *p1, {}, s, 400, second=p2)
        imageio.mimsave(out / f"seed{s}.mp4", env.frames, fps=50, quality=8, macro_block_size=1)
        res[str(s)] = dict(success=r["success"], max_reward=r["max_reward"], steps=r["steps"])
        print(s, res[str(s)], flush=True)
    (out / "results.json").write_text(json.dumps(dict(policy=POLICY1, policy2=POLICY2, results=res), ensure_ascii=False,
                                                  indent=1), encoding="utf-8")
    print(f"成功 {sum(v['success'] for v in res.values())}/{len(res)}")


if __name__ == "__main__":
    main()
