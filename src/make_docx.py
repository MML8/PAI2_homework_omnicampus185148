"""レポート原稿（report/draft.md）を、Word で編集できる report/report.docx に変換する。

pandoc で変換し、python-docx で体裁（游明朝／游ゴシック、A4・余白20 mm、表の罫線、図の幅 170 mm 以内）を整える。
実行: .venv\\Scripts\\python.exe src/make_docx.py
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "report"


def set_font(st, size=None, ea="Yu Mincho", latin="Century", bold=None, color=None):
    st.font.name = latin
    rpr = st.element.get_or_add_rPr()
    rf = rpr.find(qn("w:rFonts"))
    if rf is None:
        rf = rpr.makeelement(qn("w:rFonts"), {})
        rpr.append(rf)
    for k in ("w:ascii", "w:hAnsi"):
        rf.set(qn(k), latin)
    rf.set(qn("w:eastAsia"), ea)
    for k in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme"):
        rf.attrib.pop(qn(k), None)
    if size:
        st.font.size = Pt(size)
    if bold is not None:
        st.font.bold = bold
    if color:
        st.font.color.rgb = RGBColor.from_string(color)


def reference_doc(path: Path):
    path.write_bytes(subprocess.run(["pandoc", "--print-default-data-file", "reference.docx"],
                                    capture_output=True, check=True).stdout)
    d = Document(path)
    names = {s.name for s in d.styles}
    for n in ["Normal", "Body Text", "First Paragraph", "Compact", "Caption", "Image Caption", "Block Text"]:
        if n in names:
            set_font(d.styles[n], 10.5)
    for n, sz in [("Title", 18), ("Subtitle", 12), ("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 11)]:
        if n in names:
            set_font(d.styles[n], sz, ea="Yu Gothic", latin="Arial", bold=True, color="24406F")
    sec = d.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Mm(20)
    d.save(path)


def main():
    out = REP / "report.docx"
    with tempfile.TemporaryDirectory() as td:
        ref = Path(td) / "ref.docx"
        reference_doc(ref)
        subprocess.run(["pandoc", "draft.md", "-o", str(out), f"--reference-doc={ref}", "--resource-path=."],
                       cwd=REP, check=True)
    d = Document(out)
    maxw = Mm(170)
    for s in d.inline_shapes:
        if s.width > maxw:
            s.height, s.width = int(s.height * maxw / s.width), maxw
    for t in d.tables:
        b = OxmlElement("w:tblBorders")
        for e in ("top", "left", "bottom", "right", "insideH", "insideV"):
            x = OxmlElement(f"w:{e}")
            x.set(qn("w:val"), "single")
            x.set(qn("w:sz"), "4")
            x.set(qn("w:color"), "999999")
            b.append(x)
        t._tbl.tblPr.append(b)
        for c in t.rows[0].cells:
            for p in c.paragraphs:
                for r in p.runs:
                    r.bold = True
    d.core_properties.author = ""
    d.core_properties.last_modified_by = ""
    d.save(out)
    print(f"段落 {len(d.paragraphs)}、表 {len(d.tables)}、図 {len(d.inline_shapes)} → {out}")


if __name__ == "__main__":
    main()
