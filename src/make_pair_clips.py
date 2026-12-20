"""公開用の代表動画：同じ初期配置での「改善前／改善後」を左右に並べた比較動画を作る（2倍速）。

使い方: python src/make_pair_clips.py
出力: outputs/videos/representative/pairs/<名前>.mp4
各対の成否は録画時の記録から読む（H-E は p55_he_by_episode.csv の 8 秒時点、H-F は compare_results.json、
H-G は hg/results.json）。終了した側から緑枠＝成功、赤枠＝失敗を表示する。
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "outputs/videos/representative"
OUT = REP / "pairs"
FONT = "C:/Windows/Fonts/YuGothB.ttc"
W, H, FPS, SPEED, MAX_STEPS = 1280, 560, 25, 2, 400
OK, NG = (46, 160, 67), (211, 47, 47)


def font(s):
    return ImageFont.truetype(FONT, s)


def read(path: Path, max_steps: int = MAX_STEPS):
    fr = [Image.fromarray(f) for f in imageio.mimread(path, memtest=False)]
    return fr[: max_steps + 1][::SPEED]


def pair(name: str, title: str, left: tuple, right: tuple):
    """left/right = (動画パス, ラベル, 成功か, 終了ステップ)"""
    seqs = [read(p) for p, *_ in (left, right)]
    n = max(len(s) for s in seqs) + FPS  # 最後に1秒止める
    tw, th = 620, 465
    frames = []
    for i in range(n):
        im = Image.new("RGB", (W, H), (245, 245, 245))
        d = ImageDraw.Draw(im)
        d.text((20, 12), title, font=font(26), fill=(30, 30, 30))
        d.text((W - 110, 14), "2倍速", font=font(22), fill=(90, 90, 90))
        for k, ((_, label, ok, steps), sq) in enumerate(zip((left, right), seqs)):
            x, y = 13 + k * (tw + 14), 60
            f = sq[min(i, len(sq) - 1)].resize((tw, th), Image.LANCZOS)
            im.paste(f, (x, y))
            d.rectangle((x, y, x + tw, y + 34), fill=(255, 255, 255))
            d.text((x + 10, y + 4), label, font=font(21), fill=(30, 30, 30))
            if i * SPEED >= min(steps, MAX_STEPS):
                c = OK if ok else NG
                d.rectangle((x - 4, y - 4, x + tw + 4, y + th + 4), outline=c, width=7)
                d.rounded_rectangle((x + tw - 110, y + th - 52, x + tw - 12, y + th - 10), 8, fill=c)
                d.text((x + tw - 93, y + th - 48), "成功" if ok else "失敗", font=font(26), fill=(255, 255, 255))
        frames.append(np.asarray(im))
    OUT.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(OUT / f"{name}.mp4", frames, fps=FPS, quality=8, macro_block_size=1)
    print(name, len(frames) / FPS, "s")


def hc_clip(succ_ep: int = 24, fail_ep: int = 113):
    """H-C：成功例と失敗例を並べ、各時刻（2〜7秒）の失敗予測確率と最初の警報を重ねる（ロジスティック回帰）。"""
    sc = {}
    for r in csv.DictReader(open(ROOT / "outputs/tables/p5_oof_scores.csv", encoding="utf-8")):
        if r["model"] == "LR" and r["set"] in ("J", "J+S") and int(r["ep"]) in (succ_ep, fail_ep):
            sc[(int(r["ep"]), r["set"], int(r["t_s"]))] = (float(r["score"]), r["alarm"] == "1")
    eps = [(succ_ep, "成功した回", True), (fail_ep, "失敗した回（挿入詰まり）", False)]
    seqs = [read(ROOT / f"outputs/videos/all/ep{e:04d}.mp4") for e, *_ in eps]
    n = max(len(s) for s in seqs) + FPS
    tw, th = 620, 465
    frames = []
    for i in range(n):
        t = i * SPEED / 50  # 秒
        im = Image.new("RGB", (W, H + 70), (245, 245, 245))
        d = ImageDraw.Draw(im)
        d.text((20, 12), "H-C　接触力による失敗予測（各時刻までの信号で最終的な失敗を予測）", font=font(26), fill=(30, 30, 30))
        d.text((W - 110, 14), "2倍速", font=font(22), fill=(90, 90, 90))
        for k, ((ep, label, ok), sq) in enumerate(zip(eps, seqs)):
            x, y = 13 + k * (tw + 14), 60
            im.paste(sq[min(i, len(sq) - 1)].resize((tw, th), Image.LANCZOS), (x, y))
            d.rectangle((x, y, x + tw, y + 34), fill=(255, 255, 255))
            d.text((x + 10, y + 4), f"{label}（初期配置 {ep}）　経過 {min(t, 8.0):.1f} 秒", font=font(21), fill=(30, 30, 30))
            tk = int(min(t, 7.99))
            lines = []
            for s, name in (("J", "関節角のみ"), ("J+S", "関節角＋接触力")):
                v = sc.get((ep, s, tk)) if tk >= 2 else None
                first = min([tt for tt in range(2, 8) if sc.get((ep, s, tt), (0, False))[1]] or [99])
                txt = f"{name}：失敗の予測確率 " + (f"{v[0]:.2f}" if v else "－（2秒から）")
                txt += f"　⇒ {first}秒で警報" if t >= first else ""
                lines.append((txt, t >= first))
            for j, (txt, al) in enumerate(lines):
                d.text((x + 6, y + th + 10 + j * 30), txt, font=font(21), fill=NG if al else (40, 40, 40))
            if i * SPEED >= MAX_STEPS:
                c = OK if ok else NG
                d.rectangle((x - 4, y - 4, x + tw + 4, y + th + 4), outline=c, width=7)
        frames.append(np.asarray(im))
    OUT.mkdir(parents=True, exist_ok=True)
    imageio.mimsave(OUT / f"HC_prediction_ep{fail_ep:04d}.mp4", frames, fps=FPS, quality=8, macro_block_size=1)
    print("HC", len(frames) / FPS, "s")


def main():
    hc_clip()
    # H-E：通常の制御と把持時の回復制御（元の方策、8秒＝400ステップで判定）
    he = {int(r["ep"]): r for r in csv.DictReader(open(ROOT / "outputs/tables/p55_he_by_episode.csv", encoding="utf-8"))}
    for ep in (7, 162):
        r = he[ep]
        b, c = r["base_8s"] == "True", r["rec_8s"] == "True"
        pair(f"HE_recovery_ep{ep:04d}", f"H-E　把持時のアドミッタンス制御（初期配置 {ep}）",
             (ROOT / f"outputs/videos/he_base600/ep{ep:04d}.mp4", "通常の制御", b, 400 if not b else 400),
             (ROOT / f"outputs/videos/he_recover600/ep{ep:04d}.mp4", "回復制御あり", c, 400))
    # H-F：元の方策と DAgger 第1回
    cr = json.loads((REP / "compare_results.json").read_text(encoding="utf-8"))
    for s in (5000, 5006):
        o, d = cr[f"orig_{s}"], cr[f"dagger1_{s}"]
        pair(f"HF_dagger_seed{s}", f"H-F　元の方策と DAgger 第1回（初期配置 {s}）",
             (REP / f"compare_orig_seed{s}.mp4", "元の方策", o["success"], o["steps"]),
             (REP / f"compare_dagger1_seed{s}.mp4", "DAgger 第1回", d["success"], d["steps"]))
    # H-G：DAgger 第3回の方策のみと、挿入前の位置補正（下 3mm）
    hg = json.loads((REP / "hg/results.json").read_text(encoding="utf-8"))["results"]
    for s in (1007, 1003):
        p, z = hg[f"pol_{s}"], hg[f"z3_{s}"]
        pair(f"HG_position_seed{s}", f"H-G　位置補正の有無（初期配置 {s}）",
             (REP / f"hg/pol_seed{s}.mp4", "方策のみ", p["success"], p["steps"]),
             (REP / f"hg/z3_seed{s}.mp4", "位置補正 下3mm", z["success"], z["steps"]))


if __name__ == "__main__":
    main()
