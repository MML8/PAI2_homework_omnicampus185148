"""P4: 失敗分類ごとに代表動画をコピーし、目視確認用の一覧を作る。

各分類から最大 K 本（エピソード番号の若い順＝恣意的に選ばない）を outputs/videos/representative/ に置く。
実行: .venv\\Scripts\\python.exe src/cut_videos.py [--k 2]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from classify import CLASSES, load_classes  # noqa: E402

SRC = ROOT / "outputs" / "videos" / "all"
DST = ROOT / "outputs" / "videos" / "representative"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=2)
    a = ap.parse_args()
    cl = load_classes()
    DST.mkdir(parents=True, exist_ok=True)
    lines = ["# 失敗分類の目視確認リスト（自動生成：src/cut_videos.py）", "",
             "代表動画は `outputs/videos/representative/`、全300本は `outputs/videos/all/epXXXX.mp4`（git管理外）。", "",
             "| 分類 | 名前 | フェーズ種別 | 件数 | 代表動画 | その他の該当エピソード（先頭10件） |", "|---|---|---|---|---|---|"]
    for k, (name, ptype) in list(CLASSES.items()) + [("S", ("成功", "—"))]:
        eps = cl[cl.cls == k].ep.tolist()
        picks = eps[: (1 if k == "S" else a.k)]
        files = []
        for e in picks:
            f = f"{'success' if k == 'S' else 'fail_' + k}_ep{e:04d}.mp4"
            shutil.copy2(SRC / f"ep{e:04d}.mp4", DST / f)
            files.append(f"`{f}`")
        lines.append(f"| {k} | {name} | {ptype} | {len(eps)} | {'<br>'.join(files)} | {', '.join(map(str, eps[a.k:a.k+10]))} |")
    out = ROOT / "outputs" / "tables" / "p4_video_checklist.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
