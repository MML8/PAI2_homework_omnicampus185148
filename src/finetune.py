"""H-F 段階④：成功ロールアウトで学習済み ACT を追加学習する（フィルタ付き模倣学習＝自己改善）。

- 教師データ：search_worker.py --save-demo が保存した成功エピソード（上カメラ画像 mp4、関節角、実際に実行した指令）。
  実行した指令には回復コントローラ（力制限・やり直し）の修正が含まれるので、方策がその修正も真似る
  （力制御の振る舞いを方策へ「蒸留」する）。
- 学習済みモデルの重みと正規化統計量（入力・出力の平均と標準偏差）をそのまま引き継ぎ、ACT の元の損失
  （行動列の L1 誤差 + VAE の KL 項×10）で学習を続ける。学習率は元の設定と同じ 1e-5。
- 画像は JPEG（品質95）でメモリに保持し、ミニバッチごとに展開する。エピソードの1割を検証用に分ける。
出力: models/<name>/（重み・設定・前後処理）, outputs/logs/finetune_<name>.csv

実行例: python src/finetune.py --demo outputs/search/collect1/demo --name ft_r1 --steps 20000
"""
from __future__ import annotations

import argparse
import io
import logging
import os
import queue
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "glfw")
import truststore

truststore.inject_into_ssl()

import imageio.v3 as iio
import numpy as np
import torch
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from env_check import load_policy  # noqa: E402

CHUNK = 100


def load_demos(dirs: list[Path], cache: Path, stride: int = 1) -> list[dict]:
    cache.mkdir(parents=True, exist_ok=True)
    eps = []
    for d in dirs:
        for f in sorted(d.glob("ep*.npz")):
            z = np.load(f)
            c = cache / f"{d.parent.name}_{f.stem}.npy"  # d.parent.name で収集の回を区別
            if c.exists():
                jpgs = list(np.load(c, allow_pickle=True))
            else:
                frames = iio.imread(f.with_suffix(".mp4"))
                jpgs = []
                for fr in frames:
                    b = io.BytesIO()
                    Image.fromarray(fr).save(b, format="JPEG", quality=95)
                    jpgs.append(b.getvalue())
                np.save(c, np.array(jpgs, dtype=object), allow_pickle=True)
            n = min(len(jpgs), len(z["action"]))
            # 画像は stride おきだけ保持（メモリ節約）。行動列のラベルは全ステップを使う
            eps.append(dict(name=f"{d.parent.name}/{f.stem}", jpg={t: jpgs[t] for t in range(0, n, stride)},
                            state=z["state"][:n], action=z["action"][:n]))
            del jpgs
    return eps


def sample(eps, rng, bs):
    img, st, act, pad = [], [], [], []
    for _ in range(bs):
        e = eps[rng.integers(len(eps))]
        n = len(e["action"])
        t = int(rng.choice(list(e["jpg"].keys())))
        im = np.asarray(Image.open(io.BytesIO(e["jpg"][t])).convert("RGB"), dtype=np.uint8)
        img.append(torch.from_numpy(im).permute(2, 0, 1).float() / 255.0)
        st.append(torch.from_numpy(e["state"][t]))
        idx = np.arange(t, t + CHUNK)
        p = idx >= n
        a = e["action"][np.minimum(idx, n - 1)]  # 終端以降は最後の指令で埋め、損失から除外（LeRobot と同じ扱い）
        act.append(torch.from_numpy(a))
        pad.append(torch.from_numpy(p))
    return {"observation.images.top": torch.stack(img), "observation.state": torch.stack(st),
            "action": torch.stack(act), "action_is_pad": torch.stack(pad)}


def prefetch(eps, seed, bs, q: queue.Queue, stop: threading.Event):
    rng = np.random.default_rng(seed)
    while not stop.is_set():
        q.put(sample(eps, rng, bs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", nargs="+", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--init", default=None, help="初期重み（既定は configs の学習済み ACT）")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--val-every", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--frame-stride", type=int, default=1, help="学習に使う画像フレームの間隔（メモリ節約）")
    args = ap.parse_args()
    out = ROOT / "models" / args.name
    out.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", force=True,
                        handlers=[logging.FileHandler(ROOT / "outputs" / "logs" / f"finetune_{args.name}.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    cfg = yaml.safe_load(open(ROOT / "configs" / "eval.yaml", encoding="utf-8"))
    if args.init:
        cfg["policy_repo"] = args.init
    torch.manual_seed(args.seed)
    eps = load_demos([Path(d) for d in args.demo], ROOT / "data" / "demo_cache", args.frame_stride)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(eps))
    n_val = max(1, len(eps) // 10)
    val = [eps[i] for i in perm[:n_val]]
    tr = [eps[i] for i in perm[n_val:]]
    logging.info(f"学習 {len(tr)} エピソード（{sum(len(e['action']) for e in tr)} フレーム）、検証 {len(val)} エピソード")

    policy, pre, post = load_policy(cfg)
    policy.train()
    opt = torch.optim.AdamW(policy.get_optim_params(), lr=args.lr, weight_decay=1e-4)
    vrng = np.random.default_rng(123)
    vbatches = [sample(val, vrng, args.bs) for _ in range(25)]  # 検証は固定したミニバッチで比べる

    def evaluate():
        policy.train()  # ACT の損失（VAE 込み）は train モードの forward で計算する。dropout の影響は固定バッチで比較
        tot = 0.0
        with torch.no_grad():
            for b in vbatches:
                loss, _ = policy.forward(pre(dict(b)))
                tot += float(loss)
        return tot / len(vbatches)

    q: queue.Queue = queue.Queue(maxsize=8)
    stop = threading.Event()
    ths = [threading.Thread(target=prefetch, args=(tr, args.seed + k, args.bs, q, stop), daemon=True) for k in range(3)]
    for th in ths:
        th.start()
    log = open(ROOT / "outputs" / "logs" / f"finetune_{args.name}.csv", "w", encoding="utf-8")
    log.write("step,train_loss,l1,kld,val_loss,sec\n")
    v0 = evaluate()
    log.write(f"0,,,,{v0:.5f},0\n"); log.flush()
    logging.info(f"step 0 val_loss {v0:.4f}")
    t0, run, best = time.time(), [], v0
    for step in range(1, args.steps + 1):
        b = pre(q.get())
        loss, ld = policy.forward(b)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
        opt.step()
        run.append((float(loss), float(ld.get("l1_loss", 0)), float(ld.get("kld_loss", 0))))
        if step % args.val_every == 0 or step == args.steps:
            v = evaluate()
            m = np.mean(run, axis=0)
            run = []
            log.write(f"{step},{m[0]:.5f},{m[1]:.5f},{m[2]:.5f},{v:.5f},{time.time()-t0:.0f}\n"); log.flush()
            logging.info(f"step {step} train {m[0]:.4f} (l1 {m[1]:.4f}, kld {m[2]:.4f}) val {v:.4f} {time.time()-t0:.0f}s")
            policy.save_pretrained(out / f"step_{step:06d}")
            pre.save_pretrained(out / f"step_{step:06d}")
            post.save_pretrained(out / f"step_{step:06d}")
    stop.set()
    logging.info("完了")


if __name__ == "__main__":
    main()
