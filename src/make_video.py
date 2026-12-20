"""P7：提出用の動画（1280x720, 25fps, 字幕付き, 3分以内）を作る。

構成：プロジェクトの振り返りに沿って、各仮説を「① 仮説 → ② 検証 → ③ 結果 → ④ 考察・結論」の順に説明し、
分かったことが次の仮説を生む流れを見せる。初学者向けに平易な言葉と図解を加える。
入力: outputs/videos/representative/*.mp4（シミュレーション録画, 50fps）と outputs/figures/*.png
出力: outputs/videos/final/summary.mp4
数値はすべて outputs/tables と docs/notes.md の集計結果から転記。シミュレーション映像は2倍速（画面に明記）。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "outputs/videos/representative"
FIG = ROOT / "outputs/figures"
W, H, FPS = 1280, 720, 25
FONT = "C:/Windows/Fonts/YuGothB.ttc"
FONT_R = "C:/Windows/Fonts/YuGothM.ttc"
BG = (250, 250, 248)
INK = (30, 30, 30)
GRAY = (110, 110, 110)
NAVY = (36, 64, 112)
LIGHT = (232, 238, 247)
SUB_BG = (20, 20, 20)
ACCENT = (200, 60, 40)
VERDICT = {"支持": (46, 125, 50), "一部支持": (214, 130, 0), "不支持": (176, 58, 46)}
PHASES = ["① 仮説", "② 検証方法", "③ 結果", "④ 考察"]
HEAD_H = 60


def font(size: int, bold: bool = True):
    return ImageFont.truetype(FONT if bold else FONT_R, size)


def wrap(draw: ImageDraw.ImageDraw, text: str, f, width: int) -> list[str]:
    """日本語向けの折り返し。英数字の連なり（19.7% など）は途中で切らず、句読点・閉じ括弧は行頭に置かない。"""
    import re
    lines = []
    for para in text.split("\n"):
        toks = re.findall(r"[A-Za-z0-9.%,/+\-]+|.", para)
        cur = ""
        for tk in toks:
            if draw.textlength(cur + tk, font=f) > width and cur and tk not in "。、）」』％，．？！":
                lines.append(cur)
                cur = tk.lstrip() if tk.strip() else ""
            else:
                cur += tk
        lines.append(cur)
    return lines


def text_block(d: ImageDraw.ImageDraw, xy, text: str, f, width: int, fill=INK, gap: int = 12) -> int:
    """箇条書き（・/1.）は2行目以降を字下げして描く。戻り値は次の y。"""
    x, y = xy
    for para in text.split("\n"):
        ind = 0
        if para.startswith("・") or para.startswith("→"):
            ind = int(d.textlength(para[0], font=f))
        elif para[:1].isdigit() and para[1:3] == ". ":
            ind = int(d.textlength(para[:3], font=f))
        for i, ln in enumerate(wrap(d, para, f, width - ind)):
            d.text((x + (ind if i else 0), y), ln, font=f, fill=fill)
            y += f.size + gap
    return y


def header(img: Image.Image, text: str, phase=None) -> Image.Image:
    """上部の帯。phase（0〜3）を渡すと、右側に ①仮説〜④考察・結論 の進行表示を出す。"""
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, HEAD_H], fill=NAVY)
    d.text((28, 12), text, font=font(28), fill=(255, 255, 255))
    if phase is not None:
        f = font(19)
        x = W - 20
        for i in reversed(range(len(PHASES))):
            tw = d.textlength(PHASES[i], font=f)
            x0 = x - tw - 20
            on = i in phase if isinstance(phase, (tuple, list, set)) else i == phase
            d.rounded_rectangle([x0, 14, x, 46], 16, fill=(255, 255, 255) if on else NAVY,
                                outline=(255, 255, 255) if on else (150, 170, 200), width=1)
            d.text((x0 + 10, 18), PHASES[i], font=f, fill=NAVY if on else (170, 185, 210))
            x = x0 - 8
    return img


def subtitle(img: Image.Image, text: str, size: int = 29) -> Image.Image:
    d = ImageDraw.Draw(img, "RGBA")
    f = font(size)
    lines = wrap(d, text, f, W - 80)
    h = len(lines) * (size + 10) + 24
    d.rectangle([0, H - h, W, H], fill=SUB_BG + (230,))
    y = H - h + 12
    for ln in lines:
        d.text((40, y), ln, font=f, fill=(255, 255, 255))
        y += size + 10
    return img


def chip(d: ImageDraw.ImageDraw, xy, text: str, color, size: int = 26) -> int:
    f = font(size)
    tw = d.textlength(text, font=f)
    x, y = xy
    d.rounded_rectangle([x, y, x + tw + 28, y + size + 18], 10, fill=color)
    d.text((x + 14, y + 7), text, font=f, fill=(255, 255, 255))
    return int(x + tw + 28)


CARD_SCALE = 0.875  # 静止画の表示時間の一律倍率（全体を3分以内に収めるため。映像の場面には掛けない）


def hold(img: Image.Image, sec: float) -> list[np.ndarray]:
    return [np.asarray(img)] * int(round(sec * CARD_SCALE * FPS))


# ---------------------------------------------------------------- 画面の文面（PowerPoint 版 src/make_slides.py と共有）
TITLE = dict(
    head="双腕ロボットの挿入作業における\n成功率向上の検討",
    sub="―現場導入水準の成功率を目指して―",
    note="8つの仮説を立てて検証し、各結果から次の仮説を導いた",
    foot="Physical AI 講座 最終課題　／　シミュレーション映像は2倍速で表示",
)
FLOW_BOXES = {"H-A": (0, 0, "現場導入水準\nとの差"), "H-B": (1, 0, "失敗の\n発生工程"),
              "H-C": (2, 0, "接触力による\n失敗予測"), "H-E": (3, 0, "把持時の\nアドミッタンス制御"),
              "H-D": (2, 1, "力センサーの\n品質"), "H-F": (3, 1, "要因分析と\n追加学習"),
              "H-G": (1, 1, "ロボット工学の\n理論による改善"), "H-H": (0, 1, "有効な要因の\n組み合わせ")}
FLOW_ARROWS = [("H-A", "H-B"), ("H-B", "H-C"), ("H-C", "H-E"), ("H-C", "H-D"), ("H-E", "H-F"), ("H-F", "H-G"), ("H-G", "H-H")]
LOOP = dict(
    head="H-F　仮説と検証方法：DAgger による追加学習",
    steps=[("1. 方策を実行する", "カメラ画像と関節角だけで\n実際に作業する"),
           ("2. 教師が動作を付ける", "方策が到達した各状態に\n教師の正しい動作を記録する"),
           ("3. 方策を学習し直す", "記録を学習データに加えて\n追加で学習する")],
    note="・採用理由：模倣学習では、方策が少しずれると学習データにない状態に入り、失敗が連鎖する（共変量シフト）。"
         "DAgger はずれた状態のデータを集めてこれを解消する手法で、ゲームの自動操作やドローンの自律飛行で有効性が示されている（Ross ら, 2011・2013）\n"
         "・教師：物体の正確な位置を使う逆運動学の制御器（シミュレーションでのみ利用可。300回中300回成功）\n"
         "・教師の情報は学習時だけ使い、評価時の方策の入力は元の方策と同じ（カメラ画像＋関節角）",
)


# ---------------------------------------------------------------- 画面の型
def title_card(sec: float) -> list[np.ndarray]:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 18, H], fill=NAVY)
    y = text_block(d, (90, 130), TITLE["head"], font(50), W - 180, fill=NAVY, gap=16)
    y = text_block(d, (90, y + 30), TITLE["sub"], font(30, False), W - 180)
    y = text_block(d, (90, y + 30), TITLE["note"], font(26, False), W - 180, fill=GRAY)
    d.text((90, H - 70), TITLE["foot"], font=font(20, False), fill=GRAY)
    return hold(img, sec)


def bullet_card(title: str, body: str, sec: float, foot: str = "", phase: int | None = None,
                head: str | None = None, size: int = 31) -> list[np.ndarray]:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    top = 40
    if head:
        header(img, head, phase)
        top = HEAD_H + 30
    y = text_block(d, (80, top + 20), title, font(40), W - 160, fill=NAVY, gap=14)
    text_block(d, (80, y + 26), body, font(size, False), W - 160, gap=14)
    if foot:
        text_block(d, (80, H - 80), foot, font(21, False), W - 160, fill=GRAY, gap=6)
    return hold(img, sec)


def hypo_card(hid: str, theme: str, question: str, method: str, sec: float, note: str = "") -> list[np.ndarray]:
    """① 仮説 と ② 検証方法 を1画面で示す。"""
    img = Image.new("RGB", (W, H), BG)
    header(img, f"{hid}　仮説と検証方法：{theme}", (0, 1))
    d = ImageDraw.Draw(img)
    chip(d, (70, HEAD_H + 34), "仮説", NAVY)
    y = text_block(d, (190, HEAD_H + 30), question, font(34), W - 260, fill=INK, gap=10)
    y = max(y, HEAD_H + 100) + 20
    d.rounded_rectangle([60, y, W - 60, y + 4], 2, fill=(210, 215, 225))
    y += 24
    chip(d, (70, y), "検証方法", (90, 110, 140))
    text_block(d, (230, y + 2), method, font(26, False), W - 300, gap=10)
    if note:
        text_block(d, (80, H - 84), note, font(20, False), W - 160, fill=GRAY, gap=5)
    return hold(img, sec)


def concl_card(hid: str, theme: str, hypo: str, result: str, verdict: str, insight: str, nxt: str,
               sec: float, insight_size: int = 27) -> list[np.ndarray]:
    """④ 考察：仮説と結果の対比（判定）、考察、次の仮説。"""
    img = Image.new("RGB", (W, H), BG)
    header(img, f"{hid}　考察：{theme}", 3)
    d = ImageDraw.Draw(img)
    chip(d, (70, HEAD_H + 28), "仮説", NAVY, 24)
    y = text_block(d, (190, HEAD_H + 28), hypo, font(26, False), W - 260, gap=8)
    y = max(y, HEAD_H + 72) + 10
    chip(d, (70, y), "結果", NAVY, 24)
    x = chip(d, (190, y - 2), verdict, VERDICT[verdict], 26)
    y = text_block(d, (x + 18, y), result, font(28), W - x - 90, gap=8)
    y = max(y, HEAD_H + 140) + 14
    d.rounded_rectangle([60, y, W - 60, y + 4], 2, fill=(210, 215, 225))
    y += 20
    chip(d, (70, y), "考察", (90, 110, 140), 24)
    text_block(d, (190, y + 2), insight, font(insight_size, False), W - 260, gap=8 if insight_size < 27 else 10)
    if nxt:
        y = H - 118
        d.rounded_rectangle([60, y - 10, W - 60, y + 92], 12, fill=(253, 238, 232))
        text_block(d, (84, y), "次の仮説 → " + nxt, font(25), W - 170, fill=ACCENT, gap=6)
    return hold(img, sec)


def figure(path: str, head: str, sub: str, sec: float, phase: int | None = 2, sub_size: int = 29) -> list[np.ndarray]:
    img = Image.new("RGB", (W, H), (255, 255, 255))
    fig = Image.open(FIG / path).convert("RGB")
    d = ImageDraw.Draw(img)
    sub_h = len(wrap(d, sub, font(sub_size), W - 80)) * (sub_size + 10) + 24
    box_w, box_h = W - 40, H - HEAD_H - sub_h - 16
    s = min(box_w / fig.width, box_h / fig.height)
    fig = fig.resize((int(fig.width * s), int(fig.height * s)), Image.LANCZOS)
    img.paste(fig, ((W - fig.width) // 2, HEAD_H + 8 + (box_h - fig.height) // 2))
    header(img, head, phase)
    subtitle(img, sub, sub_size)
    return hold(img, sec)


def read_clip(name: str, speed: int = 2) -> list[Image.Image]:
    step = speed * 50 // FPS
    r = imageio.get_reader(REP / name)
    fr = [Image.fromarray(f) for i, f in enumerate(r) if i % step == 0]
    r.close()
    return fr


def clips(names: list[str], labels: list[str], head: str, sub: str, hold_s: float = 1.0, speed: int = 2,
          phase: int | None = 2) -> list[np.ndarray]:
    seqs = [read_clip(n, speed) for n in names]
    n = max(len(s) for s in seqs)
    k = len(seqs)
    probe = ImageDraw.Draw(Image.new("RGB", (W, H)))
    sub_h = len(wrap(probe, sub, font(29), W - 80)) * 39 + 24
    area_h = H - HEAD_H - sub_h - 44
    cw = W // k
    ch = min(area_h, int(cw * 480 / 640))
    cw2 = int(ch * 640 / 480)
    out = []
    for i in range(n + int(hold_s * FPS)):
        img = Image.new("RGB", (W, H), (0, 0, 0))
        d = ImageDraw.Draw(img)
        for j, s in enumerate(seqs):
            f = s[min(i, len(s) - 1)].resize((cw2, ch), Image.LANCZOS)
            x = j * cw + (cw - cw2) // 2
            img.paste(f, (x, HEAD_H + 40))
            d.text((x + 8, HEAD_H + 6), labels[j], font=font(26), fill=(255, 255, 255))
            t = min(i, len(s) - 1) * speed / FPS
            d.text((x + cw2 - 100, HEAD_H + 8), f"{t:4.1f} 秒", font=font(24, False), fill=(220, 220, 220))
        header(img, head, phase)
        chip(d, (W - 130, HEAD_H + 50), f"{speed}倍速", ACCENT, 22)
        subtitle(img, sub)
        out.append(np.asarray(img))
    return out


GRID_OK, GRID_NG = (46, 160, 67), (211, 47, 47)


GRID_CROP = (90, 130, 550, 360)  # 上方カメラ 640×480 のうち、両手とペグ・ソケットが映る範囲（横2:縦1）


def grid_layout(n: int, cols: int, sub_h: int, aspect: float = 2.0):
    """n 本の映像を cols 列に並べるときの (タイル幅, タイル高さ, 位置のリスト)。aspect＝横/縦。"""
    rows = -(-n // cols)
    gap = 10
    area_w, area_h = W - 80, H - HEAD_H - sub_h - 64
    th = min((area_h - gap * (rows - 1)) // rows, int(((area_w - gap * (cols - 1)) // cols) / aspect))
    tw = int(th * aspect)
    x0 = (W - (cols * tw + (cols - 1) * gap)) // 2
    y0 = HEAD_H + 52 + (area_h - (rows * th + (rows - 1) * gap)) // 2
    return tw, th, [(x0 + (i % cols) * (tw + gap), y0 + (i // cols) * (th + gap)) for i in range(n)]


def grid_clip(folder: str, head: str, sub: str, cols: int = 4, hold_s: float = 1.0, speed: int = 2,
              phase: int | None = 2) -> list[np.ndarray]:
    """同じ条件の複数回の試行を並べて同時に再生し、終わった試行から成否の枠（緑＝成功、赤＝失敗）を付ける。"""
    res = json.loads((REP / folder / "results.json").read_text(encoding="utf-8"))["results"]
    seeds = sorted(res, key=int)
    seqs = [read_clip(f"{folder}/seed{sd}.mp4", speed) for sd in seeds]
    probe = ImageDraw.Draw(Image.new("RGB", (W, H)))
    sh = len(wrap(probe, sub, font(26), W - 80)) * 36 + 24
    tw, th, pos = grid_layout(len(seeds), cols, sh)
    small = [[f.crop(GRID_CROP).resize((tw, th), Image.LANCZOS) for f in sq] for sq in seqs]
    n = max(len(sq) for sq in seqs)
    out = []
    for i in range(n + int(hold_s * FPS)):
        img = Image.new("RGB", (W, H), (0, 0, 0))
        d = ImageDraw.Draw(img)
        for j, sd in enumerate(seeds):
            x, y = pos[j]
            img.paste(small[j][min(i, len(small[j]) - 1)], (x, y))
            d.rounded_rectangle([x + 4, y + 4, x + 118, y + 28], 5, fill=(255, 255, 255))
            d.text((x + 10, y + 6), f"初期配置 {sd}", font=font(16, False), fill=(20, 20, 20))
            if i >= len(small[j]) - 1:  # 試行が終わったら成否を表示
                ok = res[sd]["success"]
                c = GRID_OK if ok else GRID_NG
                d.rectangle([x - 3, y - 3, x + tw + 2, y + th + 2], outline=c, width=6)
                chip(d, (x + tw - 74, y + th - 38), "成功" if ok else "失敗", c, 20)
        header(img, head, phase)
        chip(d, (W - 130, HEAD_H + 6), f"{speed}倍速", ACCENT, 22)
        subtitle(img, sub, 26)
        out.append(np.asarray(img))
    return out


def flow_card(sec: float, head: str, sub: str, verdicts: dict[str, str] | None = None) -> list[np.ndarray]:
    """仮説のつながり（分かったことが次の問いを生む）を図で示す。verdicts を渡すと判定も表示。"""
    img = Image.new("RGB", (W, H), BG)
    header(img, head)
    d = ImageDraw.Draw(img)
    bw, bh = 250, 130
    xs = [50, 365, 680, 995]
    ys = [HEAD_H + 70, HEAD_H + 300]
    boxes = FLOW_BOXES
    pos = {}
    for k, (cx, cy, txt) in boxes.items():
        x, y = xs[cx], ys[cy]
        pos[k] = (x, y)
        d.rounded_rectangle([x, y, x + bw, y + bh], 14, fill=(255, 255, 255), outline=NAVY, width=3)
        d.text((x + 16, y + 10), k, font=font(28), fill=NAVY)
        text_block(d, (x + 16, y + 50), txt, font(23, False), bw - 24, gap=6)
        if verdicts:
            v = verdicts[k]
            f = font(19)
            tw = d.textlength(v, font=f)
            d.rounded_rectangle([x + bw - tw - 26, y + 12, x + bw - 10, y + 42], 8, fill=VERDICT[v])
            d.text((x + bw - tw - 18, y + 15), v, font=f, fill=(255, 255, 255))

    def arrow(p, q):
        d.line([p, q], fill=ACCENT, width=5)
        v = np.array(q, float) - np.array(p, float)
        v /= np.linalg.norm(v)
        nrm = np.array([-v[1], v[0]])
        tip = np.array(q, float)
        a, b = tip - 16 * v + 9 * nrm, tip - 16 * v - 9 * nrm
        d.polygon([tuple(tip), tuple(a), tuple(b)], fill=ACCENT)

    for a, b in [("H-A", "H-B"), ("H-B", "H-C"), ("H-C", "H-E")]:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        arrow((x1 + bw + 4, y1 + bh // 2), (x2 - 6, y2 + bh // 2))
    for a, b in [("H-C", "H-D"), ("H-E", "H-F")]:
        (x1, y1), (x2, y2) = pos[a], pos[b]
        arrow((x1 + bw // 2, y1 + bh + 4), (x2 + bw // 2, y2 - 6))
    # H-F → H-G は H-D の下を回り込む。H-G → H-H は左へ
    (xf, yf), (xg, yg), (xh, yh) = pos["H-F"], pos["H-G"], pos["H-H"]
    yb = yf + bh + 26
    d.line([(xf + bw // 2, yf + bh + 4), (xf + bw // 2, yb), (xg + bw // 2, yb)], fill=ACCENT, width=5)
    arrow((xg + bw // 2, yb), (xg + bw // 2, yg + bh + 6))
    arrow((xg - 4, yg + bh // 2), (xh + bw + 6, yh + bh // 2))
    subtitle(img, sub)
    return hold(img, sec)


def loop_card(sec: float) -> list[np.ndarray]:
    """DAgger（方策を実行し、教師が動作を付け、学習し直す）の繰り返しを図で示す。"""
    img = Image.new("RGB", (W, H), BG)
    header(img, LOOP["head"], 1)
    d = ImageDraw.Draw(img)
    steps = LOOP["steps"]
    bw, bh, y = 340, 170, HEAD_H + 60
    xs = [70, 470, 870]
    for (t, b), x in zip(steps, xs):
        d.rounded_rectangle([x, y, x + bw, y + bh], 16, fill=(255, 255, 255), outline=NAVY, width=3)
        d.text((x + 18, y + 16), t, font=font(27), fill=NAVY)
        text_block(d, (x + 18, y + 70), b, font(23, False), bw - 30, gap=8)
    for x in xs[:2]:
        d.line([(x + bw + 6, y + bh // 2), (x + bw + 52, y + bh // 2)], fill=ACCENT, width=5)
        d.polygon([(x + bw + 60, y + bh // 2), (x + bw + 44, y + bh // 2 - 10), (x + bw + 44, y + bh // 2 + 10)], fill=ACCENT)
    yb = y + bh + 30
    d.line([(xs[2] + bw // 2, y + bh + 4), (xs[2] + bw // 2, yb), (xs[0] + bw // 2, yb), (xs[0] + bw // 2, y + bh + 14)],
           fill=ACCENT, width=5)
    d.polygon([(xs[0] + bw // 2, y + bh + 4), (xs[0] + bw // 2 - 10, y + bh + 20), (xs[0] + bw // 2 + 10, y + bh + 20)], fill=ACCENT)
    d.text((W // 2 - 90, yb + 6), "くり返す", font=font(24), fill=ACCENT)
    text_block(d, (80, yb + 60), LOOP["note"],
               font(25, False), W - 160, gap=10)
    return hold(img, sec)


def table_card(rows: list[tuple[str, str, str, str]], sec: float) -> list[np.ndarray]:
    img = Image.new("RGB", (W, H), BG)
    header(img, f"まとめ：{len(rows)}つの仮説の検証結果")
    d = ImageDraw.Draw(img)
    cols = [(40, 110), (150, 410), (570, 470), (1055, 200)]
    hdr = ["", "仮説", "結果", "判定"]
    y = HEAD_H + 24
    d.rectangle([30, y, W - 30, y + 46], fill=LIGHT)
    for (x, _), t in zip(cols, hdr):
        d.text((x + 6, y + 8), t, font=font(24), fill=NAVY)
    y += 50
    rh = (H - y - 14) // len(rows)
    for i, (hid, q, r, v) in enumerate(rows):
        if i % 2:
            d.rectangle([30, y, W - 30, y + rh], fill=(243, 243, 240))
        d.text((cols[0][0] + 6, y + rh // 2 - 15), hid, font=font(26), fill=NAVY)
        text_block(d, (cols[1][0] + 6, y + 6), q, font(21, False), cols[1][1] - 12, gap=4)
        text_block(d, (cols[2][0] + 6, y + 6), r, font(21, False), cols[2][1] - 12, gap=4)
        f = font(21)
        tw = d.textlength(v, font=f)
        yc = y + rh // 2 - 18
        d.rounded_rectangle([cols[3][0], yc, cols[3][0] + tw + 22, yc + 36], 8, fill=VERDICT[v])
        d.text((cols[3][0] + 11, yc + 5), v, font=f, fill=(255, 255, 255))
        y += rh
    return hold(img, sec)


# ---------------------------------------------------------------- 構成
class Segs(list):
    """場面ごとの区切りを覚えるリスト（--preview で各場面の確認用静止画を保存する）。"""
    def __init__(self):
        super().__init__()
        self.marks = []

    def __iadd__(self, seg):
        self.marks.append((len(self), len(self) + len(seg)))
        self.extend(seg)
        return self


def main():
    out_dir = ROOT / "outputs/videos/final"
    out_dir.mkdir(parents=True, exist_ok=True)
    F = Segs()

    # 導入（用語は docs/glossary.md に統一）
    F += title_card(3.5)
    F += clips(["success_ep0002.mp4"], ["元の方策の成功例"], "研究対象：双腕ロボットによるペグの挿入作業",
               "右手でペグ（棒状の部品）、左手でソケット（穴のある部品）を把持し、空中で差し込む。8秒以内にペグが奥のピンに触れたら成功。",
               hold_s=0.5, phase=None)
    F += flow_card(6.5, "検証方法：8つの仮説の流れ",
                   "現場導入水準との差を測り、失敗の発生工程を特定した。次に改善策（接触力による予測、力制御、品質工学、模倣学習、センサー品質）を検証し、有効な要因を組み合わせて成功率を測った。")

    # H-A
    F += hypo_card("H-A", "現場導入水準との差", "学習済み方策の成功率は、\n現場導入水準（成功率99.9%）に達している",
                   "・シミュレーター：gym-aloha の挿入作業（物理計算は MuJoCo）\n"
                   "・方策：公開されている学習済み ACT。人の遠隔操作によるデモ50回から学習し、カメラ画像と関節角から次の動作指令を出す\n"
                   "・初期配置を変えて300回自動で実行し、成功率と介入回数を測る", 6,
                   note="介入回数＝失敗により人が作業を再設定する回数（100回あたり）。現場導入水準＝成功率99.9%（介入回数0.1回/100回）。"
                        "モデルカード＝モデルの公開説明書（評価結果を含む）")
    F += figure("p4_ha_reliability_gap.png", "H-A　結果：現場導入水準との差",
                "成功率17.3%（300回中52回）はモデルカードの公表値20.6%と同程度。介入回数は82.7回/100回で、現場導入水準と約2.9桁の差。→ 仮説は不支持。", 6.5)

    # H-B
    F += hypo_card("H-B", "失敗の発生工程", "失敗は、ロボットが物体に接触する工程\n（把持・挿入）に集中する",
                   "・失敗した248回を、到達した報酬段階と物体の状態から自動で分類する\n・分類ごとに動画を目視し、分類の妥当性を確認する", 4.5)
    F += clips(["fail_A2_ep0007.mp4", "fail_C2_ep0000.mp4"], ["把持ミス", "挿入詰まり"], "H-B　結果(1)：失敗の発生工程（代表例）",
               "左：把持ミス（指がペグに乗り上げて把持できない）。右：挿入詰まり（ペグがソケットに当たるが奥まで入らず時間切れ）。",
               hold_s=0.5)
    F += figure("p4_hb_failure_classes.png", "H-B　結果(2)：失敗の発生工程（248回の分類）",
                "接触工程の失敗が238回（96%）。最も多いのは把持ミス106回（43%）と挿入詰まり105回（42%）。→ 仮説は支持。", 5.5)
    F += concl_card("H-B", "失敗の発生工程", "失敗は、物体に接触する工程（把持・挿入）に集中する",
                    "失敗の96%が接触工程（把持ミス43%、挿入詰まり42%）", "支持",
                    "・方策は自由空間の移動は安定しているが、物体との接触を伴う工程で失敗する\n・失敗の兆候は、接触時の力に現れる可能性がある",
                    "指先の接触力の時系列から、失敗を事前に予測できる（H-C）", 5)

    # H-C
    F += hypo_card("H-C", "接触力による失敗予測", "指先の接触力の時系列から、\n失敗を事前に予測できる",
                   "・時刻 t までの信号だけで、最終的に失敗するかを予測する（ロジスティック回帰）\n"
                   "・「関節角のみ」と「関節角＋指先の接触力」で予測性能を比べる\n"
                   "・判定基準：AUROC 0.8以上、かつ誤報率10%以下で、失敗の1秒以上前に検知できること\n"
                   "【用語】\n"
                   "・AUROC：失敗1件と成功1件を無作為に選んだとき、失敗側に高い予測値を付ける確率（0.5＝偶然、1.0＝完全）\n"
                   "・検知率：失敗する試行のうち、事前に「失敗する」と判定できた割合\n"
                   "・誤報率：実際は成功する試行のうち、誤って「失敗する」と判定した割合。誤報が多いと、正常な作業まで止めてしまう", 7)
    F += figure("p5_hc_auroc_vs_time.png", "H-C　結果：接触力による失敗予測",
                "(a) 関節角に指先の接触力を加えると、AUROC が 0.75→0.81 に向上（4秒時点。色の帯は交差検証のばらつき）。\n"
                "(b) 誤報率（実際は成功する試行を、誤って「失敗する」と判定する割合）を10%以下に抑えたときの検知率は、把持ミス96%、挿入詰まり42%以下。→ 仮説は一部支持。",
                7.5, sub_size=25)
    F += concl_card("H-C", "接触力による失敗予測", "指先の接触力の時系列から、失敗を事前に予測できる",
                    "把持ミスは予測できたが、挿入詰まりは予測できなかった", "一部支持",
                    "・把持ミスでは、指先に成功時（約5 N）の数倍〜数十倍の力が生じる\n・挿入詰まりでは、指先の接触力が成功時と変わらず区別できない",
                    "指先の接触力に応じた制御で、把持ミスと挿入詰まりを減らせる（H-E）", 5)

    # H-E
    F += hypo_card("H-E", "把持時のアドミッタンス制御", "指先の接触力に応じて手先を逃がす制御で、\n把持ミスと挿入詰まりを減らせる",
                   "・指先の接触力と指先の高さから、ペグへの乗り上げを検知する\n"
                   "・接触力に応じて手先を逃がす制御（アドミッタンス制御）で、方策の動作指令を補正する\n"
                   "・同じ300の初期配置で制御あり・なしを実行し、対応のある比較を行う", 5.5,
                   note="対応のある比較＝同じ初期配置で2条件を実行し、片方だけ成功した回数で比べる方法（McNemar 検定）")
    F += figure("p55_he_success.png", "H-E　結果：把持時のアドミッタンス制御",
                "成功率 18.0%→23.3%（制御ありのみ成功19回、なしのみ3回、p=0.0009）。把持ミスは減ったが、挿入詰まりは減らなかった。→ 仮説は一部支持。", 5.5)
    F += concl_card("H-E", "把持時のアドミッタンス制御", "接触力に応じて手先を逃がす制御で、把持ミスと挿入詰まりを減らせる",
                    "成功率 18.0%→23.3%：把持ミスは減少、挿入詰まりは不変", "一部支持",
                    "・把持ミスだった106回のうち、把持できた回が 11→51回に増えた\n・挿入詰まりは把持後の位置ずれで起き、把持時の制御では防げない",
                    "品質工学と機械学習で成功に影響する要因を分析し、方策を追加学習すれば、成功率を大きく上げられる（H-F）", 5.5)

    # H-F
    F += hypo_card("H-F", "要因分析と追加学習", "実行時の設定の最適化と方策の追加学習で、\n成功率を大きく上げられる",
                   "・直交表実験（L18）：実行時に調整できる8因子の効果を少ない試行で分離する。因子は H-C・H-E で失敗に関わった把持・挿入の工程から選んだ（実行方式、力制限、アドミッタンス制御の係数、グリッパの締め込みなど）\n"
                   "・ベイズ最適化：過去の結果から次の条件を選び、40条件を探索する\n"
                   "・DAgger による追加学習（次頁）", 6.5)
    F += figure("p57_l18_effects.png", "H-F　結果(1)：実行時の設定の最適化",
                "仮説：実行時の設定（実行方式、力制限、グリッパの締め込みなど8因子）を最適化すれば、成功率が上がる。\n"
                "方法：8因子の組み合わせを直交表L18の18条件（各100回）で評価し、さらにベイズ最適化で40条件を探索した。\n"
                "分かったこと：成功率を大きく変えたのは実行方式だけだった（成功率の差の83%を説明。チャンク25では8%に低下）。"
                "他の7因子は、水準を変えても差が±4ポイント（試行回数による誤差）以内だった。ベイズ最適化の最良条件でも21%で、設定の調整では約20%を超えられない。",
                8, sub_size=23)
    F += loop_card(7)
    F += figure("p57_confirm.png", "H-F　結果(2)：未使用の初期配置での確認",
                "成功率 19.7%→73.3%（p＜0.0001）、介入回数 80.3→26.7回/100回。設定の最適化では上がらず、追加学習で上がった。→ 仮説は一部支持。", 6)
    F += concl_card("H-F", "要因分析と追加学習", "実行時の設定の最適化と方策の追加学習で、成功率を大きく上げられる",
                    "設定の最適化は約20%が上限、追加学習で 19.7%→73.3%", "一部支持",
                    "・成功率を決めたのは実行時の設定ではなく、学習データの質だった\n・教師の実演だけの学習では11%：ずれた状態からの戻り方を学んだことが効いた",
                    "力センサーの品質（ハードウェア）が低下すると、失敗予測の性能が低下する（H-D）", 5.5)

    # H-D
    F += hypo_card("H-D", "力センサーの品質", "力センサーの品質（雑音・分解能・応答速度・測定範囲）が\n低下すると、失敗予測の性能が低下する",
                   "・H-C の指先の接触力データに、実際のセンサーで起きる4種類の劣化を加える\n・H-C と同じ方法で予測し直し、AUROC の変化を比べる", 5)
    F += figure("p6_degrade.png", "H-D　結果：力センサーの品質",
                "4つのグラフは劣化の種類ごとの AUROC（横軸は右ほど劣化が大きい）。雑音・分解能・測定範囲ではほぼ不変で、応答遅れでのみ低下した（0.815→0.787）。→ 仮説は一部支持。", 6)
    F += concl_card("H-D", "力センサーの品質", "力センサーの品質が低下すると、失敗予測の性能が低下する",
                    "応答遅れでのみ低下し、雑音・分解能・測定範囲では不変", "一部支持",
                    "・把持ミスは成功時の数倍〜数十倍の力として現れ、粗いセンサーでも検知できる\n・重要なのは力が生じた時刻。異常検知用のセンサーでは応答速度を優先すべき",
                    "ロボット工学の理論（運動学・力制御）を方策に加えると、成功率が向上する（H-G）", 5.5)

    # H-G
    F += hypo_card("H-G", "ロボット工学の理論による改善", "運動学による位置補正と力制御による挿入補助を\n方策に加えると、成功率が向上する",
                   "・失敗の原因を、ペグとソケットが接触した瞬間の位置のずれで診断する\n"
                   "・位置補正（運動学）：手先の目標を一定量ずらし、ヤコビアンで関節角の補正量に変換する\n"
                   "・力制御：挿入時のアドミッタンス制御、再挿入動作を加え、各100回で比べる", 5.5,
                   note="すきま＝ペグ（20 mm角）とソケット（内側36 mm）の間の余裕。上下左右それぞれ±8 mm、面取りなし")
    F += figure("p58_g_sweep.png", "H-G　結果：ロボット工学の理論による改善",
                "ペグはソケットより平均7 mm上にずれて接触していた。位置補正（下に3 mm）で 71%→86%（p=0.008）。挿入時のアドミッタンス制御は逆効果、再挿入動作は変化なし。→ 仮説は一部支持。", 6)
    F += concl_card("H-G", "ロボット工学の理論による改善", "運動学による位置補正と力制御による挿入補助で、成功率が向上する",
                    "位置補正は有効（71%→86%）、力制御は無効", "一部支持",
                    "・ずれの平均（方策の癖）は位置補正で直せる\n・面取りのない縁では横方向の力が生じず、力制御の手がかりにならない",
                    "有効性が確認された要因を組み合わせると、成功率がさらに向上する（H-H）", 5)

    # H-H
    F += hypo_card("H-H", "有効な要因の組み合わせ", "有効性が確認された要因を組み合わせると、\n効果が加算され成功率がさらに向上する",
                   "・直交表実験（L18）で、方策、実行方式、位置補正、再挿入動作など8因子を組み合わせる\n"
                   "・方策の水準に「2モデル平均」を加える：DAgger 第1回と第3回の2つの方策の出力を毎ステップ平均し、誤差のばらつきを減らす（モデルのアンサンブル）\n"
                   "・最良の組み合わせを、未使用の初期配置300回で確かめる", 6)
    F += figure("p58_confirm.png", "H-H　結果(1)：有効な要因の組み合わせ",
                "(a) 2モデル平均で 74.7%→91.7%（p＜0.0001）。2モデル平均に他の要因を加えた最良の組み合わせも 91.7% で上乗せはなく、加算モデルの予測 98.5% に届かなかった。"
                "(b) 2モデル平均で、接触時の位置のずれのばらつきが縮んだ。→ 仮説は一部支持。", 7, sub_size=26)
    F += grid_clip("grid_ens", "H-H　結果(2)：2モデル平均の動作（未使用の初期配置12回）",
                   "未使用の初期配置（8000〜8011）を選ばずに連続で12回実行し、10回成功・2回失敗（緑枠＝成功、赤枠＝失敗）。"
                   "全300回では275回（91.7%）が成功した。")
    F += concl_card("H-H", "有効な要因の組み合わせ", "有効な要因を組み合わせると、効果が加算され成功率がさらに向上する",
                    "91.7%への向上は2モデル平均の単独の効果で、他の要因の上乗せはなかった", "一部支持",
                    "・90%を超えた理由：2モデル平均だけで、接触時の位置のずれのばらつき（標準偏差）が約5→3.5 mm に縮み、すきま（±8 mm）内に入る割合が 80% に増えた\n"
                    "・加算されなかった理由(1) 効果の重なり：位置補正や再挿入動作も、2モデル平均と同じ「挿入時の位置のずれ」による失敗を減らす方法。2モデル平均で減った後は、直す対象がほとんど残らない\n"
                    "・加算されなかった理由(2) 天井効果：探索用の初期配置では2モデル平均だけで 95〜98% と上限に近く、他の要因の差は誤差に埋もれた。加算モデルはこの誤差を効果とみなして足し合わせたため、98.5% と過大に予測した",
                    "", 10, insight_size=26)

    # まとめ
    F += table_card([
        ("H-A", "方策の成功率は現場導入水準に達している", "成功率17.3%、介入回数82.7回/100回（約2.9桁の差）", "不支持"),
        ("H-B", "失敗は接触工程に集中する", "失敗の96%が接触工程（把持ミス43%、挿入詰まり42%）", "支持"),
        ("H-C", "接触力から失敗を予測できる", "AUROC 0.75→0.81。把持ミスは96%検知、挿入詰まりは42%以下", "一部支持"),
        ("H-E", "把持時のアドミッタンス制御で失敗を減らせる", "成功率18.0→23.3%。把持ミスは減少、挿入詰まりは不変", "一部支持"),
        ("H-F", "設定の最適化と追加学習で成功率を大きく上げられる", "設定は約20%が上限。追加学習で19.7→73.3%", "一部支持"),
        ("H-D", "センサー品質が下がると予測性能が下がる", "応答遅れでのみ低下（AUROC 0.815→0.787）", "一部支持"),
        ("H-G", "運動学・力制御で成功率が向上する", "位置補正で71→86%。力制御は無効", "一部支持"),
        ("H-H", "有効な要因の組み合わせで効果が加算される", "2モデル平均で74.7→91.7%。他の要因の上乗せなし", "一部支持"),
    ], 10)
    F += bullet_card("研究の目的と結果の対比",
                     "・目的：現場導入水準（成功率99.9%）を目指し、成功率を向上させる方法を検証する\n"
                     "・結果：成功率 17.3%（元の方策）→ 73.3%（追加学習）→ 91.7%（2モデル平均）。介入回数は 82.7→8.3回/100回に減ったが、現場導入水準とは約2桁の差が残る\n"
                     "・有効だった方法：DAgger による追加学習、2モデル平均、位置補正（運動学）、把持時のアドミッタンス制御（把持ミスに限る）\n"
                     "・有効でなかった方法：実行時の設定の最適化、挿入時のアドミッタンス制御、再挿入動作、要因の単純な組み合わせ",
                     9, head="結論(1)", size=25)
    F += bullet_card("現場導入水準に向けた課題",
                     "・残る失敗は、挿入時のペグとソケットの位置のずれのばらつき（標準偏差3.5 mm、すきま±8 mm）による\n"
                     "・改善の方向：視覚でペグとソケットの相対位置を測る位置合わせ、面取りと手首の力覚センサーによる挿入時の力制御、応答の速い力センサーによる異常検知とやり直し\n"
                     "・教師はシミュレーションでのみ得られる情報を使うため、実機では人の遠隔操作による追加データの収集と、実機での検証が必要",
                     9, head="結論(2)", size=25,
                     foot="数値はすべてリポジトリ内のスクリプトで算出（outputs/tables/*.csv）。シミュレーション映像は2倍速。")

    if "--preview" in sys.argv:
        pdir = out_dir / "preview"
        pdir.mkdir(exist_ok=True)
        for i, (a, b) in enumerate(F.marks):
            Image.fromarray(F[min(b - 1, a + (b - a) * 2 // 3)]).save(pdir / f"s{i:02d}.png")
        print(f"{len(F) / FPS:.1f} 秒（プレビューのみ）")
        return
    w = imageio.get_writer(out_dir / "summary.mp4", fps=FPS, quality=8, macro_block_size=1)
    for f in F:
        w.append_data(f)
    w.close()
    print(f"{len(F) / FPS:.1f} 秒 → {out_dir / 'summary.mp4'}")

if __name__ == "__main__":
    main()
