"""評価ハーネス：学習済みACTで AlohaInsertion を N エピソード試行し、1件ずつ .npz と動画を保存する。

- エピソード i の環境シード = seed_base + i（configs/eval.yaml）。初期配置はシードで決まる。
- 途中再開：data/episodes/ep{i:04d}.npz が既にあるエピソードはスキップする。
- 1件ごとに status.json の run（完了数・成功率・秒/件・ETA）を更新する。

実行例:
  .venv\\Scripts\\python.exe src/run_eval.py --label P2試走 --n 10
  .venv\\Scripts\\python.exe src/run_eval.py --label P3本番 --n 300   （バックグラウンド推奨）
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time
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
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from env_check import load_policy  # noqa: E402
from logger import EpisodeLogger  # noqa: E402
from recover import GraspRecovery  # noqa: E402
from tools import update_status as _us  # noqa: E402


def _safe(fn):
    """進捗表示の失敗で実験を止めない（ログに残して続行）。"""
    def wrap(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # noqa: BLE001
            logging.warning(f"status 更新に失敗（実験は続行）: {e!r}")
    return wrap


set_current, update_run = _safe(_us.set_current), _safe(_us.update_run)

EP_DIR = ROOT / "data" / "episodes"
VID_DIR = ROOT / "outputs" / "videos" / "all"
CTRL_MODES = {  # --controller の選択肢（H-E）
    "none": None,
    "recover": dict(enable_adm=True, enable_retry=True),
    "adm": dict(enable_adm=True, enable_retry=False),
    "retry": dict(enable_adm=False, enable_retry=True),
}


def run_episode(env, policy, pre, post, seed: int, cfg: dict, record_video: bool, controller: str = "none"):
    physics = env.unwrapped._env.physics
    obs, _ = env.reset(seed=seed)
    policy.reset(); pre.reset(); post.reset()
    lg = EpisodeLogger(physics)
    lg.reset(obs["agent_pos"])
    ctrl = GraspRecovery(physics, **CTRL_MODES[controller]) if CTRL_MODES[controller] else None
    frames = [obs["pixels"]["top"]] if record_video else None
    success = False
    dt = 1.0 / cfg["fps"]
    for step in range(cfg["max_steps"]):
        o = preprocess_observation(obs)
        o["task"] = [""]
        o = pre(o)
        with torch.inference_mode():
            action = policy.select_action(o)
        a = post(action).squeeze(0).cpu().numpy()
        if ctrl is not None:
            a = ctrl(step, a, policy)  # 方策の指令に力制限・やり直しを重ねる
        obs, r, term, trunc, info = env.step(a)
        lg.step((step + 1) * dt, a, int(r), obs["agent_pos"])
        if record_video:
            frames.append(obs["pixels"]["top"])
        if term:
            success = bool(info.get("is_success", False))
            break
        if trunc:
            break
    arr = lg.arrays()
    rew = arr["reward"].astype(int)
    # 各報酬段階に「初めて k 以上」に到達したステップ（-1 = 未到達）
    first = np.array([int(np.argmax(rew >= k)) if (rew >= k).any() else -1 for k in range(1, 5)], dtype=np.int16)
    meta = dict(seed=np.int64(seed), success=np.bool_(success), max_reward=np.int8(rew.max()),
                n_steps=np.int16(len(rew)), first_step_ge=first)
    if ctrl is not None:
        meta.update(ctrl.arrays())
    return arr, meta, frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="run")
    ap.add_argument("--n", type=int, required=True, help="エピソード番号 0..n-1 を対象にする")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--controller", default="none", choices=list(CTRL_MODES), help="H-E 回復コントローラ")
    ap.add_argument("--max-steps", type=int, default=None, help="時間上限の上書き（H-E では 600=12 s。8 s 時点の結果も同じデータから分かる）")
    ap.add_argument("--out", default=None, help="保存先の名前（data/<out>, outputs/videos/<out>）。既定は従来の場所")
    args = ap.parse_args()
    global EP_DIR, VID_DIR
    if args.out:
        EP_DIR = ROOT / "data" / args.out
        VID_DIR = ROOT / "outputs" / "videos" / args.out

    cfg = yaml.safe_load(open(ROOT / "configs" / "eval.yaml", encoding="utf-8"))
    if args.max_steps:
        cfg["max_steps"] = args.max_steps
    EP_DIR.mkdir(parents=True, exist_ok=True)
    VID_DIR.mkdir(parents=True, exist_ok=True)
    (ROOT / "outputs" / "logs").mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(message)s", force=True,  # lerobot が先に設定するため上書き
        handlers=[logging.FileHandler(ROOT / "outputs" / "logs" / f"run_eval_{args.label}.log", encoding="utf-8"),
                  logging.StreamHandler(sys.stdout)],
    )
    torch.manual_seed(cfg["torch_seed"])
    if args.controller != "none" or args.out:  # H-E 以降の実行は GPU 推論の非決定性を抑える（P3 本番は未設定）
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    np.random.seed(cfg["torch_seed"])

    idxs = list(range(args.start, args.n))
    todo = [i for i in idxs if not (EP_DIR / f"ep{i:04d}.npz").exists()]
    logging.info(f"[{args.label}] 対象 {len(idxs)} 件、うち完了済み {len(idxs)-len(todo)} 件をスキップ")

    def summarize():
        done = succ = 0
        for i in idxs:
            p = EP_DIR / f"ep{i:04d}.npz"
            if p.exists():
                done += 1
                succ += int(np.load(p)["success"])
        return done, succ

    policy, pre, post = load_policy(cfg)
    env = gym.make(cfg["env_id"], obs_type=cfg["obs_type"], max_episode_steps=cfg["max_steps"])
    durations = []
    for i in todo:
        seed = cfg["seed_base"] + i
        set_current(f"{args.label}: エピソード {i} を実行中（seed={seed}）")
        t0 = time.time()
        arr, meta, frames = run_episode(env, policy, pre, post, seed, cfg, record_video=not args.no_video,
                                        controller=args.controller)
        if frames is not None:
            imageio.mimsave(VID_DIR / f"ep{i:04d}.mp4", frames, fps=cfg["video"]["fps"])
        tmp = EP_DIR / f"ep{i:04d}.tmp.npz"
        np.savez_compressed(tmp, **arr, **meta)
        os.replace(tmp, EP_DIR / f"ep{i:04d}.npz")  # 書き込み完了後に置換（途中で止まっても壊れたファイルを残さない）
        durations.append(time.time() - t0)
        done, succ = summarize()
        sec = float(np.mean(durations[-20:]))
        update_run(done, len(idxs), succ, sec, args.label)
        logging.info(f"ep{i:04d} seed={seed} success={bool(meta['success'])} max_reward={int(meta['max_reward'])} "
                     f"steps={int(meta['n_steps'])} first_ge={meta['first_step_ge'].tolist()} "
                     f"retry={int(meta.get('ctrl_n_retry', 0))} {durations[-1]:.1f}s "
                     f"| {done}/{len(idxs)} 成功率 {succ/done:.1%}")
    done, succ = summarize()
    update_run(done, len(idxs), succ, float(np.mean(durations)) if durations else None, args.label)
    set_current(f"{args.label}: 完了 {done}/{len(idxs)} 件（成功率 {succ/max(done,1):.1%}）")
    logging.info(f"[{args.label}] 完了 {done}/{len(idxs)} 成功 {succ}")


if __name__ == "__main__":
    main()
