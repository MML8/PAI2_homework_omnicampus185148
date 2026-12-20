"""H-F: 条件探索のワーカー。ジョブ表（条件 × 初期配置シード）を複数プロセスで分担して実行する。

ジョブ表 jobs.jsonl の1行 = {"cond": 条件ID, "params": {...augment.py の因子...}, "seed": 環境シード}
結果は <results>/w{worker}.jsonl に1ジョブ1行で追記する。途中再開：結果済みの (cond, seed) はスキップ。
成否は公式評価と同じ 8 秒（400 ステップ）以内に最大報酬へ到達したか。

実行例（2 プロセス）:
  python src/search_worker.py --jobs outputs/search/l18/jobs.jsonl --worker 0 --nworkers 2
"""
from __future__ import annotations

import argparse
import json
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
import numpy as np
import torch
import yaml
from lerobot.envs.utils import preprocess_observation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))
from augment import Augmenter, set_exec  # noqa: E402
from env_check import load_policy  # noqa: E402
from logger import EpisodeLogger  # noqa: E402


def load_done(res_dir: Path) -> set:
    done = set()
    for f in res_dir.glob("w*.jsonl"):
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["cond"], r["seed"]))
    return done


def run_job(env, policy, pre, post, params: dict, seed: int, max_steps: int, trigger=None, save_npz: Path | None = None,
            save_demo: Path | None = None, second=None):
    """second=(policy2, pre2, post2) を渡すと、2つの方策の行動の平均を使う（P5.8 H-H のアンサンブル）。"""
    physics = env.unwrapped._env.physics
    obs, _ = env.reset(seed=seed)
    set_exec(policy, params)
    policy.reset(); pre.reset(); post.reset()
    if second is not None:
        set_exec(second[0], params)
        for x in second:
            x.reset()
    aug = Augmenter(physics, params)
    lg = EpisodeLogger(physics) if (trigger is not None or save_npz is not None) else None
    if lg is not None:
        lg.reset(obs["agent_pos"])
    success, rmax, n = False, 0, 0
    first = [-1, -1, -1, -1]
    demo = dict(img=[], state=[], action=[]) if save_demo is not None else None
    for step in range(max_steps):
        o = preprocess_observation(obs)
        o["task"] = [""]
        o = pre(o)
        with torch.inference_mode():
            action = policy.select_action(o)
        a = post(action).squeeze(0).cpu().numpy()
        if second is not None:
            o2 = preprocess_observation(obs)
            o2["task"] = [""]
            with torch.inference_mode():
                a2 = second[2](second[0].select_action(second[1](o2))).squeeze(0).cpu().numpy()
            a = 0.5 * (a + a2)
        if trigger is not None:
            a = trigger(step, a, policy, lg, aug)
        a = aug(step, a, policy)
        if demo is not None:  # 実際に実行した指令（回復コントローラの修正込み）を教師にする
            demo["img"].append(obs["pixels"]["top"]); demo["state"].append(obs["agent_pos"].copy()); demo["action"].append(a.copy())
        obs, r, term, trunc, info = env.step(a)
        r = int(r)
        n = step + 1
        if lg is not None:
            lg.step(n * 0.02, a, r, obs["agent_pos"])
        for k in range(1, 5):
            if r >= k and first[k - 1] < 0:
                first[k - 1] = step
        rmax = max(rmax, r)
        if term:
            success = bool(info.get("is_success", False))
            break
    out = dict(success=success, max_reward=rmax, steps=n, first_ge=first, **aug.summary())
    if trigger is not None:
        out.update(trigger.summary())
    if demo is not None and success:
        import imageio
        save_demo.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(save_demo / f"ep{seed:05d}.mp4", demo["img"], fps=50, quality=9, macro_block_size=1)
        np.savez(save_demo / f"ep{seed:05d}.npz", state=np.array(demo["state"], np.float32),
                 action=np.array(demo["action"], np.float32), seed=np.int64(seed))
    if save_npz is not None:
        arr = lg.arrays()
        tmp = save_npz.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arr, seed=np.int64(seed), success=np.bool_(success), max_reward=np.int8(rmax),
                            n_steps=np.int16(n), first_step_ge=np.array(first, np.int16))
        os.replace(tmp, save_npz)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--worker", type=int, default=0)
    ap.add_argument("--nworkers", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--save-npz", action="store_true", help="全時系列を <jobsdir>/npz/<cond>/ep<seed>.npz に保存")
    ap.add_argument("--policy", default=None, help="方策の重み（ローカルの追加学習モデルなど）。既定は configs の学習済み ACT")
    ap.add_argument("--policy2", default=None, help="2つ目の方策（指定すると2方策の行動平均＝アンサンブル）")
    ap.add_argument("--save-demo", action="store_true", help="成功エピソードの画像・状態・実行指令を <jobsdir>/demo/ に保存（追加学習用）")
    args = ap.parse_args()
    jobs_path = Path(args.jobs)
    res_dir = jobs_path.parent
    out = res_dir / f"w{args.worker}.jsonl"
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                        handlers=[logging.FileHandler(res_dir / f"w{args.worker}.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    cfg = yaml.safe_load(open(ROOT / "configs" / "eval.yaml", encoding="utf-8"))
    if args.policy:
        cfg["policy_repo"] = str(ROOT / args.policy) if not Path(args.policy).is_absolute() else args.policy
    torch.manual_seed(cfg["torch_seed"]); np.random.seed(cfg["torch_seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    jobs = [json.loads(l) for l in jobs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    mine = [j for i, j in enumerate(jobs) if i % args.nworkers == args.worker]
    done = load_done(res_dir)
    todo = [j for j in mine if (j["cond"], j["seed"]) not in done]
    logging.info(f"worker {args.worker}/{args.nworkers}: 担当 {len(mine)} 件、残り {len(todo)} 件")

    trigger_factory = None
    if any("trigger" in j["params"] for j in todo):
        from trigger import make_trigger  # noqa: E402（段階③で使用）
        trigger_factory = make_trigger

    policy, pre, post = load_policy(cfg)
    second = None
    if args.policy2:
        cfg2 = dict(cfg, policy_repo=str(ROOT / args.policy2))
        second = load_policy(cfg2)
    env = gym.make(cfg["env_id"], obs_type=cfg["obs_type"], max_episode_steps=args.max_steps)
    for j in todo:
        t0 = time.time()
        trig = trigger_factory(j["params"]["trigger"]) if (trigger_factory and "trigger" in j["params"]) else None
        params = {k: v for k, v in j["params"].items() if k != "trigger"}
        npz = None
        if args.save_npz:
            d = res_dir / "npz" / str(j["cond"])
            d.mkdir(parents=True, exist_ok=True)
            npz = d / f"ep{j['seed']:05d}.npz"
        demo_dir = res_dir / "demo" if args.save_demo else None
        r = run_job(env, policy, pre, post, params, j["seed"], args.max_steps, trig, npz, demo_dir, second)
        r.update(cond=j["cond"], seed=j["seed"], sec=round(time.time() - t0, 2))
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        logging.info(f"{j['cond']} seed={j['seed']} success={r['success']} rmax={r['max_reward']} {r['sec']}s")
    logging.info("完了")


if __name__ == "__main__":
    main()
