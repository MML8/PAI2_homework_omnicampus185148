"""提出動画の各場面を、PowerPoint で編集できるスライド（.pptx）に書き出す。

文面は src/make_video.py と共通（make_video の画面関数を「記録係」に差し替えて main() を実行し、
場面の並び・文面・表示秒数をそのまま受け取る）。図は outputs/figures の PNG、映像の場面は代表動画を埋め込む。
各スライドのノートに、動画での表示時間と場面の種類を書く。
出力: outputs/videos/final/slides.pptx
実行: .venv\\Scripts\\python.exe src/make_slides.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import imageio.v2 as imageio
from PIL import Image, ImageDraw
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import make_video as mv  # noqa: E402

OUT = ROOT / "outputs/videos/final/slides.pptx"
ORIG_GRID = None
TMP = ROOT / "outputs/videos/final/preview/posters"
FONT_B, FONT_R = "Yu Gothic", "Yu Gothic"
EMU_PX = int(12192000 / mv.W)  # 1280 px = 13.333 in


def px(v: float) -> Emu:
    return Emu(int(v * EMU_PX))


def pt(size_px: float) -> Pt:
    return Pt(size_px * 0.75)  # 1280 px = 960 pt


_PROBE = ImageDraw.Draw(Image.new("RGB", (8, 8)))


def text_h(text: str, size: float, width: float, bold: bool = False, gap: float = 0.0) -> float:
    """PowerPoint での文章の高さ [px] の見積もり（行間は size×1.3 に固定しているため、動画と同じ折り返しで数える）。"""
    n = 0
    for para in text.split("\n"):
        ind = size if para.startswith("・") else 0
        n += len(mv.wrap(_PROBE, para, mv.font(int(size), bold), width - ind))
    return n * size * 1.3 + len(text.split("\n")) * gap / 0.75


def rgb(c) -> RGBColor:
    return RGBColor(*c)


# ---------------------------------------------------------------- 部品
def textbox(sl, x, y, w, h, text, size, color=mv.INK, bold=False, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
            gap=0.0, name=None):
    tb = sl.shapes.add_textbox(px(x), px(y), px(w), px(h))
    if name:
        tb.name = name
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    for i, para in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(gap)
        p.line_spacing = Pt(size * 0.75 * 1.3)  # 游ゴシックは「1行」だと行間が広すぎるため固定値にする
        if para.startswith("・"):  # 箇条書きは2行目以降を字下げ
            pPr = p._p.get_or_add_pPr()
            ind = int(px(size).emu)
            pPr.set("marL", str(ind))
            pPr.set("indent", str(-ind))
        r = p.add_run()
        r.text = para
        f = r.font
        f.size = pt(size)
        f.bold = bold
        f.color.rgb = rgb(color)
        f.name = FONT_B if bold else FONT_R
        rPr = r._r.get_or_add_rPr()
        ea = rPr.makeelement(qn("a:ea"), {"typeface": f.name})
        rPr.append(ea)
    return tb


def rect(sl, x, y, w, h, fill, line=None, rounded=False, radius=0.12, lw=1.0, name=None):
    shp = sl.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE, px(x), px(y), px(w), px(h))
    if rounded:
        shp.adjustments[0] = radius
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = rgb(fill)
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = rgb(line)
        shp.line.width = Pt(lw)
    shp.shadow.inherit = False
    if name:
        shp.name = name
    return shp


def chip(sl, x, y, text, color, size=26):
    w = len(text) * size + 28
    shp = rect(sl, x, y, w, size + 18, color, rounded=True, radius=0.25)
    tf = shp.text_frame
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run()
    r.text = text
    r.font.size, r.font.bold, r.font.name = pt(size), True, FONT_B
    r.font.color.rgb = RGBColor(255, 255, 255)
    return x + w


def arrow(sl, p, q, color=mv.ACCENT, width=3.5):
    c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(p[0]), px(p[1]), px(q[0]), px(q[1]))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    ln = c.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return c


def line(sl, p, q, color=mv.ACCENT, width=3.5):
    c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(p[0]), px(p[1]), px(q[0]), px(q[1]))
    c.line.color.rgb = rgb(color)
    c.line.width = Pt(width)
    return c


def header(sl, text, phase=None):
    rect(sl, 0, 0, mv.W, mv.HEAD_H, mv.NAVY, name="見出しの帯")
    textbox(sl, 28, 0, 820, mv.HEAD_H, text, 28, (255, 255, 255), True, anchor=MSO_ANCHOR.MIDDLE, name="見出し")
    if phase is None:
        return
    x = mv.W - 20
    for i in reversed(range(len(mv.PHASES))):
        t = mv.PHASES[i]
        w = len(t) * 19 + 16
        x0 = x - w
        on = i in phase if isinstance(phase, (tuple, list, set)) else i == phase
        s = rect(sl, x0, 14, w, 32, (255, 255, 255) if on else mv.NAVY, line=(255, 255, 255) if on else (150, 170, 200),
                 rounded=True, radius=0.5, lw=0.75)
        tf = s.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = t
        r.font.size, r.font.bold, r.font.name = pt(19), True, FONT_B
        r.font.color.rgb = rgb(mv.NAVY if on else (170, 185, 210))
        x = x0 - 8


def sub_h(text: str, size: int = 29) -> float:
    return max(70.0, text_h(text, size, mv.W - 80, True) + 26)


def subtitle(sl, text, size=29):
    h = sub_h(text, size)
    rect(sl, 0, mv.H - h, mv.W, h, mv.SUB_BG, name="字幕の帯")
    textbox(sl, 40, mv.H - h + 8, mv.W - 80, h - 16, text, size, (255, 255, 255), True, anchor=MSO_ANCHOR.MIDDLE,
            name="字幕")


def bg(sl, color=mv.BG):
    f = sl.background.fill
    f.solid()
    f.fore_color.rgb = rgb(color)


def picture_fit(sl, path, x, y, w, h):
    im = Image.open(path)
    s = min(w / im.width, h / im.height)
    pw, ph = im.width * s, im.height * s
    return sl.shapes.add_picture(str(path), px(x + (w - pw) / 2), px(y + (h - ph) / 2), px(pw), px(ph))


def poster(name: str) -> Path:
    TMP.mkdir(parents=True, exist_ok=True)
    out = TMP / (Path(name).stem + ".png")
    if not out.exists():
        r = imageio.get_reader(mv.REP / name)
        n = r.count_frames()
        Image.fromarray(r.get_data(int(n * 0.6))).save(out)
        r.close()
    return out


# ---------------------------------------------------------------- 場面ごとのスライド
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width, self.prs.slide_height = px(mv.W), px(mv.H)
        self.blank = self.prs.slide_layouts[6]
        self.n = 0
        self.total = 0.0

    def new(self, kind: str, sec: float, extra: str = "", scale: bool = True):
        sl = self.prs.slides.add_slide(self.blank)
        self.n += 1
        sec = sec * mv.CARD_SCALE if scale else sec
        self.total += sec
        note = f"場面 {self.n}（{kind}）／ 動画での表示時間 {sec:.1f} 秒"
        if extra:
            note += "\n" + extra
        sl.notes_slide.notes_text_frame.text = note
        return sl

    # 以下、make_video の同名関数と同じ引数を受け取る（戻り値は空リスト＝動画のフレームは作らない）
    def title_card(self, sec):
        sl = self.new("タイトル", sec)
        bg(sl)
        rect(sl, 0, 0, 18, mv.H, mv.NAVY)
        textbox(sl, 90, 130, mv.W - 180, 150, mv.TITLE["head"], 50, mv.NAVY, True, gap=6, name="タイトル")
        textbox(sl, 90, 320, mv.W - 180, 50, mv.TITLE["sub"], 30, name="サブタイトル")
        textbox(sl, 90, 400, mv.W - 180, 80, mv.TITLE["note"], 26, mv.GRAY)
        textbox(sl, 90, mv.H - 70, mv.W - 180, 30, mv.TITLE["foot"], 20, mv.GRAY)
        return []

    def flow_card(self, sec, head, sub, verdicts=None):
        sl = self.new("仮説のつながり", sec)
        bg(sl)
        header(sl, head)
        bw, bh = 250, 130
        xs = [50, 365, 680, 995]
        ys = [mv.HEAD_H + 70, mv.HEAD_H + 300]
        pos = {}
        for k, (cx, cy, txt) in mv.FLOW_BOXES.items():
            x, y = xs[cx], ys[cy]
            pos[k] = (x, y)
            rect(sl, x, y, bw, bh, (255, 255, 255), line=mv.NAVY, rounded=True, radius=0.1, lw=2.25, name=k)
            textbox(sl, x + 16, y + 10, bw - 30, 36, k, 28, mv.NAVY, True)
            textbox(sl, x + 16, y + 50, bw - 20, 72, txt, 23)
        for a, b in [("H-A", "H-B"), ("H-B", "H-C"), ("H-C", "H-E")]:
            (x1, y1), (x2, y2) = pos[a], pos[b]
            arrow(sl, (x1 + bw + 4, y1 + bh / 2), (x2 - 6, y2 + bh / 2))
        for a, b in [("H-C", "H-D"), ("H-E", "H-F")]:
            (x1, y1), (x2, y2) = pos[a], pos[b]
            arrow(sl, (x1 + bw / 2, y1 + bh + 4), (x2 + bw / 2, y2 - 6))
        (xf, yf), (xg, yg), (xh, yh) = pos["H-F"], pos["H-G"], pos["H-H"]
        yb = yf + bh + 26
        line(sl, (xf + bw / 2, yf + bh + 4), (xf + bw / 2, yb))
        line(sl, (xf + bw / 2, yb), (xg + bw / 2, yb))
        arrow(sl, (xg + bw / 2, yb), (xg + bw / 2, yg + bh + 6))
        arrow(sl, (xg - 4, yg + bh / 2), (xh + bw + 6, yh + bh / 2))
        subtitle(sl, sub)
        return []

    def hypo_card(self, hid, theme, question, method, sec, note=""):
        sl = self.new(f"{hid} 仮説と検証方法", sec)
        bg(sl)
        header(sl, f"{hid}　仮説と検証方法：{theme}", (0, 1))
        chip(sl, 70, mv.HEAD_H + 34, "仮説", mv.NAVY)
        qh = text_h(question, 34, mv.W - 260, True, 4)
        textbox(sl, 190, mv.HEAD_H + 30, mv.W - 260, qh, question, 34, bold=True, gap=4, name="仮説")
        y = max(mv.HEAD_H + 30 + qh, mv.HEAD_H + 100) + 20
        rect(sl, 60, y, mv.W - 120, 4, (210, 215, 225))
        y += 24
        chip(sl, 70, y, "検証方法", (90, 110, 140))
        textbox(sl, 230, y + 2, mv.W - 300, mv.H - y - 100, method, 26, gap=4, name="検証方法")
        if note:
            textbox(sl, 80, mv.H - 90, mv.W - 160, 84, note, 20, mv.GRAY, name="補足")
        return []

    def figure(self, path, head, sub, sec, phase=2, sub_size=29):
        sl = self.new("結果の図", sec, f"図の出典: outputs/figures/{path}")
        bg(sl, (255, 255, 255))
        picture_fit(sl, mv.FIG / path, 20, mv.HEAD_H + 8, mv.W - 40, mv.H - mv.HEAD_H - sub_h(sub, sub_size) - 16)
        header(sl, head, phase)
        subtitle(sl, sub, sub_size)
        return []

    def clips(self, names, labels, head, sub, hold_s=1.0, speed=2, phase=2):
        dur = max(imageio.get_reader(mv.REP / n).count_frames() for n in names) / 50 / speed + hold_s
        sl = self.new("映像", dur, "映像: " + ", ".join(f"outputs/videos/representative/{n}" for n in names)
                      + f"\n動画では{speed}倍速で再生。スライドには元の速度の映像を埋め込んでいる（クリックで再生）。", scale=False)
        bg(sl, (0, 0, 0))
        k = len(names)
        area_h = mv.H - mv.HEAD_H - sub_h(sub) - 44
        cw = mv.W // k
        ch = min(area_h, int(cw * 480 / 640))
        cw2 = int(ch * 640 / 480)
        for j, (n, lab) in enumerate(zip(names, labels)):
            x = j * cw + (cw - cw2) // 2
            sl.shapes.add_movie(str(mv.REP / n), px(x), px(mv.HEAD_H + 40), px(cw2), px(ch),
                                poster_frame_image=str(poster(n)), mime_type="video/mp4")
            textbox(sl, x + 8, mv.HEAD_H + 4, cw2 - 16, 34, lab, 26, (255, 255, 255), True)
        header(sl, head, phase)
        chip(sl, mv.W - 130, mv.HEAD_H + 50, f"{speed}倍速", mv.ACCENT, 22)
        subtitle(sl, sub)
        return []

    def grid_clip(self, folder, head, sub, cols=4, hold_s=1.0, speed=2, phase=2):
        """動画と同じ並べた映像（2倍速、成否の枠つき）を1本の mp4 に書き出し、スライド全面に埋め込む。"""
        import imageio.v2 as iio
        patched, mv.imageio = mv.imageio, iio
        try:
            frames = ORIG_GRID(folder, head, sub, cols, hold_s, speed, phase)
        finally:
            mv.imageio = patched
        path = mv.REP / folder / "grid.mp4"
        w = iio.get_writer(path, fps=mv.FPS, quality=8, macro_block_size=1)
        for f in frames:
            w.append_data(f)
        w.close()
        post = TMP / f"{folder}_grid.png"
        TMP.mkdir(parents=True, exist_ok=True)
        Image.fromarray(frames[-1]).save(post)
        sl = self.new("並べた映像", len(frames) / mv.FPS,
                      f"映像: outputs/videos/representative/{folder}/grid.mp4（src/record_grid.py で録画、成否は results.json）\n"
                      f"動画と同じ{speed}倍速の合成映像を埋め込んでいる（クリックで再生）。", scale=False)
        sl.shapes.add_movie(str(path), 0, 0, px(mv.W), px(mv.H), poster_frame_image=str(post), mime_type="video/mp4")
        return []

    def concl_card(self, hid, theme, hypo, result, verdict, insight, nxt, sec, insight_size=27):
        sl = self.new(f"{hid} 考察", sec)
        bg(sl)
        header(sl, f"{hid}　考察：{theme}", 3)
        chip(sl, 70, mv.HEAD_H + 28, "仮説", mv.NAVY, 24)
        hh = text_h(hypo, 26, mv.W - 260)
        textbox(sl, 190, mv.HEAD_H + 28, mv.W - 260, hh, hypo, 26, name="仮説")
        y = max(mv.HEAD_H + 28 + hh, mv.HEAD_H + 72) + 10
        chip(sl, 70, y, "結果", mv.NAVY, 24)
        x = chip(sl, 190, y - 2, verdict, mv.VERDICT[verdict], 26)
        rh = text_h(result, 28, mv.W - x - 90, True)
        textbox(sl, x + 18, y, mv.W - x - 90, rh, result, 28, bold=True, name="結果")
        y = max(y + rh, mv.HEAD_H + 140) + 14
        rect(sl, 60, y, mv.W - 120, 4, (210, 215, 225))
        y += 20
        chip(sl, 70, y, "考察", (90, 110, 140), 24)
        textbox(sl, 190, y + 2, mv.W - 260, mv.H - y - (140 if nxt else 30), insight, insight_size, gap=4, name="考察")
        if nxt:
            rect(sl, 60, mv.H - 128, mv.W - 120, 102, (253, 238, 232), rounded=True, radius=0.15)
            textbox(sl, 84, mv.H - 118, mv.W - 170, 84, "次の仮説 → " + nxt, 25, mv.ACCENT, True,
                    anchor=MSO_ANCHOR.MIDDLE, name="次の仮説")
        return []

    def loop_card(self, sec):
        sl = self.new("DAgger の説明図", sec)
        bg(sl)
        header(sl, mv.LOOP["head"], 1)
        bw, bh, y = 340, 170, mv.HEAD_H + 60
        xs = [70, 470, 870]
        for (t, b), x in zip(mv.LOOP["steps"], xs):
            rect(sl, x, y, bw, bh, (255, 255, 255), line=mv.NAVY, rounded=True, radius=0.1, lw=2.25)
            textbox(sl, x + 18, y + 16, bw - 30, 40, t, 27, mv.NAVY, True)
            textbox(sl, x + 18, y + 70, bw - 30, 90, b, 23)
        for x in xs[:2]:
            arrow(sl, (x + bw + 6, y + bh / 2), (x + bw + 60, y + bh / 2))
        yb = y + bh + 30
        line(sl, (xs[2] + bw / 2, y + bh + 4), (xs[2] + bw / 2, yb))
        line(sl, (xs[2] + bw / 2, yb), (xs[0] + bw / 2, yb))
        arrow(sl, (xs[0] + bw / 2, yb), (xs[0] + bw / 2, y + bh + 6))
        textbox(sl, mv.W / 2 - 90, yb + 6, 200, 34, "くり返す", 24, mv.ACCENT, True)
        textbox(sl, 80, yb + 60, mv.W - 160, 200, mv.LOOP["note"], 25, gap=4)
        return []

    def table_card(self, rows, sec):
        sl = self.new("まとめ表", sec)
        bg(sl)
        header(sl, f"まとめ：{len(rows)}つの仮説の検証結果")
        y0 = mv.HEAD_H + 24
        tbl = sl.shapes.add_table(len(rows) + 1, 4, px(30), px(y0), px(mv.W - 60), px(mv.H - y0 - 14)).table
        widths = [110, 420, 490, mv.W - 60 - 110 - 420 - 490]
        for i, w in enumerate(widths):
            tbl.columns[i].width = px(w)
        for r, vals in enumerate([("", "仮説", "結果", "判定")] + list(rows)):
            for c, v in enumerate(vals):
                cell = tbl.cell(r, c)
                cell.text = ""
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                cell.margin_left = cell.margin_right = px(8)
                cell.fill.solid()
                if r == 0:
                    cell.fill.fore_color.rgb = rgb(mv.LIGHT)
                elif c == 3:
                    cell.fill.fore_color.rgb = rgb(mv.VERDICT[v])
                else:
                    cell.fill.fore_color.rgb = rgb((243, 243, 240) if r % 2 == 0 else (255, 255, 255))
                p = cell.text_frame.paragraphs[0]
                p.alignment = PP_ALIGN.CENTER if c in (0, 3) else PP_ALIGN.LEFT
                run = p.add_run()
                run.text = v
                run.font.name = FONT_B
                run.font.size = pt(24 if r == 0 or c == 0 else 21)
                run.font.bold = r == 0 or c in (0, 3)
                run.font.color.rgb = rgb((255, 255, 255) if (c == 3 and r) else (mv.NAVY if r == 0 or c == 0 else mv.INK))
        return []

    def bullet_card(self, title, body, sec, foot="", phase=None, head=None, size=31):
        sl = self.new("考察・結論", sec)
        bg(sl)
        top = 40
        if head:
            header(sl, head, phase)
            top = mv.HEAD_H + 30
        textbox(sl, 80, top + 20, mv.W - 160, 60, title, 40, mv.NAVY, True)
        textbox(sl, 80, top + 100, mv.W - 160, mv.H - top - 200, body, size, gap=4, name="本文")
        if foot:
            textbox(sl, 80, mv.H - 80, mv.W - 160, 50, foot, 21, mv.GRAY)
        return []


class _NoWriter:
    def append_data(self, _):
        pass

    def close(self):
        pass


def main():
    deck = Deck()
    global ORIG_GRID
    ORIG_GRID = mv.grid_clip
    for name in ["title_card", "flow_card", "hypo_card", "figure", "clips", "grid_clip", "concl_card", "loop_card",
                 "table_card", "bullet_card"]:
        setattr(mv, name, getattr(deck, name))
    mv.imageio = type("io", (), {"get_writer": staticmethod(lambda *a, **k: _NoWriter())})
    argv, sys.argv = sys.argv, [sys.argv[0]]
    try:
        mv.main()
    finally:
        sys.argv = argv
    deck.prs.core_properties.title = "提出動画のスライド（編集用）"
    deck.prs.core_properties.author = ""
    deck.prs.core_properties.last_modified_by = ""
    deck.prs.save(OUT)
    print(f"{deck.n} 枚、合計 {deck.total:.1f} 秒 → {OUT}")


if __name__ == "__main__":
    main()
