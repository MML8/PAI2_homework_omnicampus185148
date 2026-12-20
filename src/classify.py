"""H-B: 失敗エピソードを「最初に破綻した工程（フェーズ）」で分類する（ルールベース）。

使う情報：物体の高さ（obj_pose）、接触グループ、報酬段階。※分類用であり、予測特徴量ではない。
基準高さ（置いた直後 t=0.5s で全300件一致を確認）：peg z=0.010 m、socket z=0.022 m（docs/notes.md）。

分類（タスクの順に、最初に満たせなかった工程を割り当てる）。工程の到達は環境定義の報酬段階で判定する
（2＝両手で把持して両物体がテーブルから離れた、3＝空中で peg–socket 接触）。高さだけで「持ち上げ」を判定すると、
peg が倒れて縦に立った状態（中心 +5 cm）を誤検出するため使わない。
  X  物理破綻      物体が基準高さより 5 cm 以上沈んだ＝テーブルのすり抜け（1〜2.5 cm の押し込みは成功例にもあり対象外）
  A1 到達ミス      最大報酬≦1 かつ、片方の物体に担当の手の指がほぼ触れていない（接触 < 5 ステップ）… 自由空間
  A2 把持ミス      最大報酬≦1 かつ、指は触れたが両手把持で浮かせられなかった                     … 接触
  B1 搬送中の落下  最大報酬=2、把持後に peg か socket がテーブルに再接触                          … 接触
  B2 位置合わせ未達 最大報酬=2、把持したまま peg–socket 接触に至らず時間切れ                      … 自由空間
  C1 挿入中の外れ  最大報酬=3、peg–socket 接触後に peg か socket がテーブルに再接触（落下・外れ）   … 接触
  C2 挿入詰まり    最大報酬=3、テーブルに戻さず pin に届かないまま時間切れ（ジャミング・位置ずれ）  … 接触

実行: .venv\\Scripts\\python.exe src/classify.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EP_DIR = ROOT / "data" / "episodes"
PEG_REST, SOCK_REST = 0.010, 0.022
MIN_TOUCH = 5

CLASSES = {
    "X": ("物理破綻（すり抜け）", "シミュレーション"),
    "A1": ("到達ミス（空振り）", "自由空間"),
    "A2": ("把持ミス", "接触"),
    "B1": ("搬送中の落下", "接触"),
    "B2": ("位置合わせ未達", "自由空間"),
    "C1": ("挿入中の外れ・落下", "接触"),
    "C2": ("挿入詰まり（時間切れ）", "接触"),
}


def classify_episode(z) -> dict:
    groups = list(z["contact_groups"])
    c = z["contact"]
    touch = lambda g: c[:, groups.index(g), 2] > 0  # noqa: E731
    rew = z["reward"].astype(int)
    op = z["obj_pose"][1:]  # 各ステップの action 適用後
    pz, sz = op[:, 2], op[:, 9]
    on_table = touch("peg_table") | touch("socket_table")
    first = z["first_step_ge"]  # 報酬 1..4 に初めて到達したステップ（-1=未到達）
    info = dict(
        peg_touch_steps=int(touch("rfinger_peg").sum()), sock_touch_steps=int(touch("lfinger_socket").sum()),
        t_ge2_s=(int(first[1]) + 1) / 50 if first[1] >= 0 else np.nan,
        t_ge3_s=(int(first[2]) + 1) / 50 if first[2] >= 0 else np.nan,
        min_z=float(min(pz.min() - PEG_REST, sz.min() - SOCK_REST)),
    )
    if bool(z["success"]):
        return dict(info, cls="S")
    if info["min_z"] < -0.05:  # 基準より 5 cm 以上沈んだ＝すり抜け（1〜2.5 cm の押し込みは成功例にもあるため除外）
        return dict(info, cls="X")
    mr = int(rew.max())
    if mr <= 1:
        if info["peg_touch_steps"] < MIN_TOUCH or info["sock_touch_steps"] < MIN_TOUCH:
            return dict(info, cls="A1")
        return dict(info, cls="A2")
    t = int(first[mr - 1])  # 最大段階に初めて到達したステップ
    dropped = bool(on_table[t:].any())
    if mr == 2:
        return dict(info, cls="B1" if dropped else "B2")
    return dict(info, cls="C1" if dropped else "C2")


def load_classes(n: int = 300) -> pd.DataFrame:
    rows = []
    for i in range(n):
        z = np.load(EP_DIR / f"ep{i:04d}.npz")
        rows.append(dict(ep=i, seed=int(z["seed"]), success=bool(z["success"]), max_reward=int(z["max_reward"]),
                         final_reward=int(z["reward"][-1]), **classify_episode(z)))
    df = pd.DataFrame(rows)
    df["label"] = df.cls.map(lambda k: CLASSES.get(k, ("成功", ""))[0])
    df["phase_type"] = df.cls.map(lambda k: CLASSES.get(k, ("", "成功"))[1])
    return df


def main():
    df = load_classes()
    out = ROOT / "outputs" / "tables"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "p4_failure_classes_by_episode.csv", index=False)
    fail = df[~df.success]
    tab = (fail.groupby(["cls", "label", "phase_type"]).size().rename("n").reset_index())
    tab["share_of_failures"] = (tab.n / len(fail)).round(4)
    tab.to_csv(out / "p4_failure_classes_summary.csv", index=False)
    print(tab.to_string(index=False))
    by_type = fail.groupby("phase_type").size()
    print("\n失敗の内訳（フェーズ種別）:", by_type.to_dict(), f"/ 失敗 {len(fail)} 件")
    print("最大報酬 × 分類:\n", pd.crosstab(df.max_reward, df.cls))


if __name__ == "__main__":
    main()
