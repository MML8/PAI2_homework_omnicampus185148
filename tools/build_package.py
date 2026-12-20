"""GitHub 公開用のパッケージ（フォルダと zip）を組み立てる。

使い方: python tools/build_package.py
出力: dist/insertion-reliability/（そのまま GitHub の新しいリポジトリにできる構成）と dist/insertion-reliability.zip

構成
  README.md                全体の概要・結果・各検証への索引
  experiments/H-*/         検証ごとのフォルダ：README（仮説・方法・結果・コード・実行例）、figures/、tables/、videos/
  src/ tools/ configs/     コード一式（スクリプト同士が import し合うため src/ は1か所にまとめたまま）
  outputs/                 レポート・スクリプトが参照する図・表・探索結果・代表動画（元の配置のまま）
  report/ video/ docs/     レポート（PDF・Word・原稿）、提出動画とスライド、用語集・判断記録
含めないもの: エピソードの時系列データ（data/）、学習したモデルの重み（models/）、実行ログ（outputs/logs/、
  探索の *.log / *.err）、作業手順のメモ（KICKOFF.md, CLAUDE.md）。
最後に、個人情報・秘密情報・絶対パスが含まれていないかを検査し、見つかれば失敗で止める。
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "insertion-reliability"
DIST = ROOT / "dist" / NAME
FIG, TAB, VID = ROOT / "outputs/figures", ROOT / "outputs/tables", ROOT / "outputs/videos/representative"
PY = r".venv\Scripts\python.exe"

# ---------------------------------------------------------------- 検証ごとの内容
EXPS = [
    dict(
        id="H-A", dir="H-A_reliability_gap", phase="P2–P4", verdict="不支持",
        title="学習済み方策の信頼性と現場導入水準との差",
        hypo="学習済み方策の成功率は、現場導入水準（成功率99.9%）に達している。",
        method="公開されている学習済み ACT をそのまま300回（初期配置 seed 0〜299）実行し、成功率・初回成功率・"
               "P95サイクルタイム・100回あたりの介入回数（失敗して人がやり直す回数）を集計した。",
        result="成功率 17.3%（300回）、介入回数 82.7回/100回。現場導入水準（介入 0.1回/100回）と約2.9桁の差があった。",
        code=["src/env_check.py", "src/logger.py", "src/run_eval.py", "src/metrics.py", "src/report_p4.py"],
        cmds=[f"{PY} src\\env_check.py", f"{PY} src\\run_eval.py --label P3本番 --n 300",
              f"{PY} src\\metrics.py --n 300", f"{PY} src\\report_p4.py"],
        figs=["p4_ha_reliability_gap.png", "p4_ha_cycle_time.png", "p4_stage_funnel.png"],
        tabs=["p4_ha_metrics.csv", "p3_main300_episodes.csv"],
        vids=[("success_ep0002.mp4", "成功した回（初期配置 2）"), ("p1_seed000.mp4", "最初の動作確認（初期配置 0）"),
              ("fail_A2_ep0007.mp4", "失敗した回：把持ミス（初期配置 7）"), ("fail_C2_ep0000.mp4", "失敗した回：挿入詰まり（初期配置 0）")],
    ),
    dict(
        id="H-B", dir="H-B_failure_phase", phase="P4", verdict="支持",
        title="失敗の発生工程",
        hypo="失敗は、物体に接触する工程（把持・挿入）に集中する。",
        method="H-A の失敗248回を、到達した報酬段階と物体・指の状態から「最初に破綻した工程」に分類し（ルールベース）、"
               "分類ごとに代表動画を目視で確認した。",
        result="失敗の96%が接触工程（把持ミス43%、挿入詰まり42%）。自由空間の移動での失敗はわずかだった。",
        code=["src/classify.py", "src/report_p4.py", "src/cut_videos.py"],
        cmds=[f"{PY} src\\report_p4.py", f"{PY} src\\cut_videos.py --k 2"],
        figs=["p4_hb_failure_classes.png", "p4_stage_funnel.png"],
        tabs=["p4_failure_classes_summary.csv", "p4_failure_classes_by_episode.csv", "p4_video_checklist.md"],
        vids=[(f.name, None) for f in sorted(VID.glob("fail_*.mp4"))],
        vid_note="ファイル名の記号は失敗の分類：A1＝到達ミス（空振り）、A2＝把持ミス、B1＝搬送中の落下、B2＝位置合わせ未達、"
                 "C1＝挿入中の外れ・落下、C2＝挿入詰まり（時間切れ）、X＝物理破綻（すり抜け）。数字はエピソード番号（初期配置）。"
                 "分類の定義と件数は [`tables/p4_video_checklist.md`](tables/p4_video_checklist.md) と `src/classify.py` を参照。",
    ),
    dict(
        id="H-C", dir="H-C_failure_prediction", phase="P5", verdict="一部支持",
        title="接触力による失敗予測",
        hypo="指先の接触力の時系列から、失敗を事前に予測できる。",
        method="時刻 t（2〜7秒）までの信号だけで最終的な失敗を予測する分類器（ロジスティック回帰・ランダムフォレスト）を作り、"
               "①関節角のみ ②関節角＋指先の接触力 を、エピソード単位の交差検証で比較した。報酬段階・成功フラグは特徴量に使っていない。",
        result="AUROC 0.75（関節角のみ）→ 0.81（＋指先の接触力、4秒時点）。誤報率10%以下で把持ミスは96%を検知できたが、"
               "挿入詰まりは42%以下にとどまった。",
        code=["src/predict.py", "src/report_p5.py"],
        cmds=[f"{PY} src\\predict.py", f"{PY} src\\report_p5.py"],
        figs=["p5_hc_auroc_vs_time.png", "p5_hc_detection_by_class.png", "p5_force_profiles.png"],
        tabs=["p5_auroc.csv", "p5_auroc_paired_diff.csv", "p5_detection_by_class.csv", "p5_leadtime_summary.csv",
              "p5_oof_scores.csv"],
        vids=[("pairs/HC_prediction_ep0113.mp4",
               "成功した回（初期配置 24）と失敗した回（初期配置 113）。各時刻の失敗の予測確率を重ねて表示。"
               "失敗した回では、関節角のみでは警報が出ず、関節角＋接触力では5秒で警報（失敗が見えたのは8秒）")],
    ),
    dict(
        id="H-D", dir="H-D_sensor_degradation", phase="P6", verdict="一部支持",
        title="力センサーの品質と失敗予測",
        hypo="力センサーの品質が低下すると、失敗予測の性能が低下する。",
        method="H-C で記録した指先の接触力に、雑音・分解能（量子化）・測定範囲（飽和）・応答遅れ（ローパス）を段階的に加え、"
               "H-C と同じ方法で予測性能（AUROC）を再評価した。",
        result="応答遅れでのみ低下した（AUROC 0.815 → 0.787）。雑音・分解能・測定範囲では変わらなかった。",
        code=["src/degrade.py", "src/predict.py"],
        cmds=[f"{PY} src\\degrade.py"],
        figs=["p6_degrade.png"],
        tabs=["p6_degrade_auroc.csv", "p6_degrade_folds.csv"],
        vids=[],
        vid_note="H-D は H-A で記録した300回の信号を加工して再解析した検証で、ロボットを新たに動かしていないため、"
                 "固有の動作動画はない。解析対象の動作は [H-C の動画](../H-C_failure_prediction/videos/) と同じ。",
    ),
    dict(
        id="H-E", dir="H-E_grasp_admittance", phase="P5.5", verdict="一部支持",
        title="把持時のアドミッタンス制御",
        hypo="把持時のアドミッタンス制御で、把持ミスと挿入詰まりを減らせる。",
        method="学習済み方策の指令に、指先の接触力にもとづく力制限（アドミッタンス制御）と把持のやり直しを重ね、"
               "同じ初期配置300回で「方策のみ」と対応のある比較を行った。",
        result="成功率 18.0 → 23.3%（p=0.0009）。把持ミスは減ったが、挿入詰まりは変わらなかった。",
        code=["src/recover.py", "src/run_eval.py", "src/compare_he.py", "src/report_p55.py"],
        cmds=[f"{PY} src\\run_eval.py --label H-E基準本番 --n 300 --max-steps 600 --out he_base600",
              f"{PY} src\\run_eval.py --label H-E回復本番 --n 300 --max-steps 600 --controller recover --out he_recover600",
              f"{PY} src\\compare_he.py", f"{PY} src\\report_p55.py"],
        figs=["p55_he_success.png", "p55_he_grasp_funnel.png", "p55_he_force_example.png"],
        tabs=["p55_he_summary.csv", "p55_he_tests.csv", "p55_he_by_class.csv", "p55_he_by_episode.csv"],
        vids=[("pairs/HE_recovery_ep0007.mp4", "通常の制御は把持ミスで失敗、回復制御ありは成功（初期配置 7）"),
              ("pairs/HE_recovery_ep0162.mp4", "同上（初期配置 162）")],
    ),
    dict(
        id="H-F", dir="H-F_tuning_and_dagger", phase="P5.7", verdict="一部支持",
        title="実行時の設定の最適化と方策の追加学習",
        hypo="実行時の設定の最適化と方策の追加学習で、成功率を大きく上げられる。",
        method="①タグチメソッドの L18 直交表とベイズ最適化（Optuna）で、実行時の設定（行動のまとめ方・速度・力制限など）を探索した。"
               "②物体の位置を知るスクリプト制御を教師として、DAgger（方策が動かした状態に教師の正解を付けて追加学習）を行った。"
               "③どちらも、探索に使っていない初期配置（seed 5000〜5299）で確認した。",
        result="①の設定の最適化では約20%が上限だった。②の DAgger による追加学習で 19.7 → 73.3%（未使用の初期配置300回、p＜0.0001）。",
        code=["src/augment.py", "src/make_l18.py", "src/analyze_l18.py", "src/bo_search.py", "src/search_launch.py",
              "src/search_worker.py", "src/trigger.py", "src/train_trigger.py", "src/scripted_expert.py", "src/finetune.py",
              "src/dagger_collect.py", "src/dagger_loop.sh", "src/eval_ckpts.sh", "src/confirm.sh", "src/analyze_confirm.py",
              "src/analyze_pose.py", "src/record_compare.py"],
        cmds=[f"{PY} src\\make_l18.py", f"{PY} src\\analyze_l18.py", f"{PY} src\\bo_search.py --rounds 10 --batch 4",
              "bash src/dagger_loop.sh models/ft_expert/step_030000 1 3 12000", "bash src/confirm.sh",
              f"{PY} src\\analyze_confirm.py"],
        figs=["p57_l18_effects.png", "p57_confirm.png", "p57_pose_map.png"],
        tabs=["p57_l18_effects.csv", "p57_l18_anova.csv", "p57_l18_rows.csv", "p57_bo_trials.csv", "p57_bo_importance.csv",
              "p57_confirm.csv", "p57_confirm_tests.csv", "p57_pose_cv.csv", "p57_pose_region.csv"],
        vids=[("pairs/HF_dagger_seed5000.mp4", "元の方策は失敗、DAgger 第1回は成功（未使用の初期配置 5000）"),
              ("pairs/HF_dagger_seed5006.mp4", "比較の別の例（未使用の初期配置 5006）")],
    ),
    dict(
        id="H-G", dir="H-G_insertion_theory", phase="P5.8", verdict="一部支持",
        title="ロボット工学の理論による挿入の改善",
        hypo="運動学による位置補正と力制御による挿入補助で、成功率が向上する。",
        method="DAgger 後に残った失敗（挿入詰まり）の原因を、接触時の棒と筒の相対位置から診断した。そのうえで、"
               "①ヤコビアンの擬似逆行列による位置補正（Δq = J⁺Δx）②挿入時のアドミッタンス制御 ③再挿入動作 を、"
               "探索用の初期配置（seed 1000〜1099）で比較した。",
        result="位置補正（下 3mm）で 71 → 86%（p=0.008）。挿入時のアドミッタンス制御は逆効果、再挿入動作は効果がなかった。",
        code=["src/analyze_insert.py", "src/insert_assist.py", "src/probe_insert.py", "src/calib_runs.sh", "src/sweep_g1.sh",
              "src/sweep.py", "src/summ_runs.py", "src/report_p58.py", "src/record_hg.py"],
        cmds=["bash src/calib_runs.sh", f"{PY} src\\analyze_insert.py --dir calib_dagger3", "bash src/sweep_g1.sh",
              f"{PY} src\\summ_runs.py g1_dagger3 g2_dagger3 --base calib_dagger3", f"{PY} src\\report_p58.py --part g"],
        figs=["p58_insert_offset.png", "p58_g_sweep.png"],
        tabs=["p58_g_sweep.csv", "p58_insert_diag.csv", "p58_insert_bins.csv", "p58_insert_episodes.csv"],
        vids=[("pairs/HG_position_seed1007.mp4", "方策のみは挿入詰まりで失敗、位置補正ありは成功（初期配置 1007）"),
              ("pairs/HG_position_seed1003.mp4", "逆に、位置補正で失敗した例（初期配置 1003）。補正は平均では有効だが、全ての回で効くわけではない")],
    ),
    dict(
        id="H-H", dir="H-H_factor_combination", phase="P5.8", verdict="一部支持",
        title="有効な要因の組み合わせ",
        hypo="有効な要因を組み合わせると、効果が加算され成功率がさらに向上する。",
        method="個別に有効だった要因（2モデル平均、位置補正、再挿入動作など）を L18 直交表で組み合わせ、"
               "加算モデルで最良の組み合わせの成功率を予測した。そのうえで未使用の初期配置（seed 8000〜8299）の300回で確認した。",
        result="2モデル平均（DAgger 第1回＋第3回の方策の出力の平均）の単独の効果で 74.7 → 91.7%（p＜0.0001）。"
               "他の要因の上乗せはなく、加算モデルの予測 98.5% とは一致しなかった。",
        code=["src/make_l18_hh.py", "src/run_l18_hh.sh", "src/sweep.py", "src/summ_runs.py", "src/report_p58.py",
              "src/record_grid.py"],
        cmds=[f"{PY} src\\make_l18_hh.py", "bash src/run_l18_hh.sh", f"{PY} src\\report_p58.py --part h",
              f"{PY} src\\sweep.py conf58_ens --policy models/dagger1/step_012000 --policy2 models/dagger3/step_012000 "
              "--seeds 8000 8300 --conds '{\\\"ens\\\":{}}'",
              f"{PY} src\\report_p58.py --part c", f"{PY} src\\record_grid.py --seeds 8000 8012"],
        figs=["p58_hh_effects.png", "p58_confirm.png"],
        tabs=["p58_hh_effects.csv", "p58_hh_anova.csv", "p58_hh_rows.csv", "p58_hh_pred.json", "p58_confirm.csv",
              "p58_confirm_mcnemar.csv", "p58_confirm_offsets.csv", "p58_ensz.csv"],
        vids=[("grid_ens/grid.mp4", "2モデル平均を未使用の初期配置 8000〜8011 で連続12回実行（10回成功・2回失敗、緑枠＝成功、赤枠＝失敗）")],
    ),
]

TOP_FILES = ["requirements.txt", ".gitignore", "PROGRESS.md"]
TOP_DIRS = ["configs", "src", "docs", "status"]
SKIP_SUFFIX = {".log", ".err", ".pyc"}


def copy(src: Path, dst: Path):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def tracked(prefix: str) -> list[Path]:
    out = subprocess.run(["git", "ls-files", "-z", prefix], cwd=ROOT, capture_output=True, check=True).stdout
    return [ROOT / p for p in out.decode("utf-8").split("\0") if p]


def exp_readme(e: dict) -> str:
    L = [f"# {e['id']}　{e['title']}", "",
         f"- 工程：{e['phase']}　／　判定：**{e['verdict']}**", "",
         "## 仮説", "", e["hypo"], "",
         "## 方法", "", e["method"], "",
         "## 結果", "", e["result"], ""]
    if e["figs"]:
        L += ["## 図", ""] + [f"![{f}](figures/{f})" + "\n" for f in e["figs"]]
    L += ["## 動画", ""]
    if e.get("vid_note"):
        L += [e["vid_note"], ""]
    for v, cap in e["vids"]:
        n = Path(v).name
        L.append(f"- [`videos/{n}`](videos/{n})" + (f"：{cap}" if cap else ""))
    if e["vids"]:
        L += ["", "シミュレーション映像は上方カメラ（640×480、50 Hz）。比較動画・並列表示は2倍速。", ""]
    L += ["## 表（数値の出典）", ""] + [f"- [`tables/{t}`](tables/{t})" for t in e["tabs"]] + [""]
    L += ["## コード", "", "コードは共通の `src/` にある（スクリプト同士が import し合うため1か所にまとめている）。"
          "各スクリプトの先頭に入力・出力を書いている。", ""]
    L += [f"- [`{c}`](../../{c})" for c in e["code"]] + [""]
    L += ["## 実行例（リポジトリの最上位で実行）", "", "```powershell"] + e["cmds"] + ["```", ""]
    if e["id"] in ("H-F", "H-G", "H-H"):
        L += ["`models/`（追加学習したモデルの重み）は容量が大きいためリポジトリに含めていない。"
              "H-F の手順（`src/finetune.py`, `src/dagger_loop.sh`）で作り直せる。", ""]
    return "\n".join(L)


def top_readme() -> str:
    src = (ROOT / "README.md").read_text(encoding="utf-8")
    head, rest = src.split("## 結果の要点", 1)
    head = head.replace("`outputs/videos/final/summary.mp4`](outputs/videos/final/summary.mp4)（スライド `outputs/videos/final/slides.pptx`",
                        "`video/summary.mp4`](video/summary.mp4)（スライド `video/slides.pptx`")
    head = head.replace("Word 版 `report/report.docx`", "Word 版 [`report/report.docx`](report/report.docx)")
    idx = ["## 検証ごとのフォルダ", "",
           "検証（仮説）ごとに、仮説・方法・結果・図・表・代表動画・コード・実行例を1つのフォルダにまとめた。", "",
           "| | 検証 | 判定 | フォルダ | 代表動画 |", "|---|---|---|---|---|"]
    for e in EXPS:
        nv = len(e["vids"])
        idx.append(f"| {e['id']} | {e['title']} | {e['verdict']} | [`experiments/{e['dir']}`](experiments/{e['dir']}/) | "
                   + (f"{nv}本" if nv else "なし（再解析のみ）") + " |")
    body = "## 結果の要点" + rest
    body = body.replace("PROGRESS.md, status/     進捗（status/status.json から tools/update_status.py で自動生成）",
                        "PROGRESS.md, status/     進捗の記録（status/status.json から tools/update_status.py で自動生成）\n"
                        "experiments/H-*/         検証ごとのまとめ（README・図・表・代表動画）\n"
                        "video/                   提出動画（summary.mp4）とスライド（slides.pptx）")
    body = body.replace("outputs/videos/representative/  代表動画（失敗分類ごと、改善前後の比較）",
                        "outputs/videos/representative/  代表動画の元ファイル（失敗分類ごと、改善前後の比較、並列表示）")
    body = body.replace("（エピソードの時系列 `.npz`、全動画、学習済みモデルの重み）",
                        "（エピソードの時系列 `.npz`、全動画、追加学習したモデルの重み、実行ログ）")
    return head + "\n".join(idx) + "\n\n" + body


# ---------------------------------------------------------------- 検査
# 個人の名前・メールアドレス・所属などは公開物に書けないため、git 管理外の tools/private_words.txt（1行1語）から読む
PRIVATE = ROOT / "tools" / "private_words.txt"
WORDS = [re.escape(w.strip()) for w in PRIVATE.read_text(encoding="utf-8").splitlines() if w.strip()] if PRIVATE.exists() else []
BAD = WORDS + [r"[A-Za-z0-9._%+-]+@(gmail|yahoo|outlook|hotmail|icloud)\.", r"C:[\\/]+Users", r"/c/Users", r"AppData",
               r"hf_[A-Za-z0-9]{20,}", r"ghp_[A-Za-z0-9]{20,}", r"sk-[A-Za-z0-9]{20,}", r"api[_-]?key\s*[:=]"]
TEXT = {".py", ".sh", ".md", ".csv", ".json", ".jsonl", ".yaml", ".txt", ".html", ".css", ".gitignore"}


def scan(root: Path) -> list[str]:
    hits = []
    pat = re.compile("|".join(BAD), re.I)
    for f in root.rglob("*"):
        if not f.is_file() or f.name == "build_package.py":  # 検査パターンの定義そのもの（個人の語は含まない）
            continue
        if f.suffix in TEXT or f.name == ".gitignore":
            for i, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if pat.search(line):
                    hits.append(f"{f.relative_to(root)}:{i}: {line.strip()[:120]}")
        elif f.suffix in {".pptx", ".docx"}:
            with zipfile.ZipFile(f) as z:
                for n in z.namelist():
                    if n.endswith(".xml") and pat.search(z.read(n).decode("utf-8", "ignore")):
                        hits.append(f"{f.relative_to(root)}::{n}")
        elif f.suffix in {".pdf", ".mp4", ".png"}:
            if WORDS and re.search("|".join(WORDS).encode("utf-8"), f.read_bytes(), re.I):
                hits.append(f"{f.relative_to(root)} (binary)")
    return hits


def main():
    if DIST.exists():
        shutil.rmtree(DIST)
    DIST.mkdir(parents=True)
    for f in TOP_FILES:
        copy(ROOT / f, DIST / f)
    for d in TOP_DIRS:
        for f in tracked(d):
            if f.suffix not in SKIP_SUFFIX:
                copy(f, DIST / f.relative_to(ROOT))
    for f in ("tools/__init__.py", "tools/update_status.py", "tools/build_package.py"):
        copy(ROOT / f, DIST / f)
    # outputs：図・表・探索結果（ログ以外）・代表動画
    for f in tracked("outputs"):
        rel = f.relative_to(ROOT)
        if f.suffix in SKIP_SUFFIX or rel.parts[1] == "videos" and rel.parts[2] == "final":
            continue
        copy(f, DIST / rel)
    for f in list((VID / "pairs").glob("*.mp4")) + list((VID / "hg").glob("*")):
        copy(f, DIST / f.relative_to(ROOT))
    # 提出物
    for f in ("report.pdf", "report.docx", "draft.md", "style.css"):
        copy(ROOT / "report" / f, DIST / "report" / f)
    for f in ("summary.mp4", "slides.pptx"):
        copy(ROOT / "outputs/videos/final" / f, DIST / "video" / f)
    # 検証ごとのフォルダ
    for e in EXPS:
        d = DIST / "experiments" / e["dir"]
        for f in e["figs"]:
            copy(FIG / f, d / "figures" / f)
        for t in e["tabs"]:
            copy(TAB / t, d / "tables" / t)
        for v, _ in e["vids"]:
            copy(VID / v, d / "videos" / Path(v).name)
        (d / "README.md").write_text(exp_readme(e), encoding="utf-8")
    (DIST / "README.md").write_text(top_readme(), encoding="utf-8")
    # レポート原稿の動画リンクを新しい配置に合わせる
    md = DIST / "report/draft.md"
    md.write_text(md.read_text(encoding="utf-8").replace("../outputs/videos/final/", "../video/"), encoding="utf-8")

    if not WORDS:
        print("注意：tools/private_words.txt がないため、個人名などの検査は省略した")
    hits = scan(DIST)
    if hits:
        print("個人情報・秘密情報・絶対パスの疑い：", *hits[:50], sep="\n  ")
        sys.exit(1)
    zp = DIST.parent / f"{NAME}.zip"
    zp.unlink(missing_ok=True)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(DIST.rglob("*")):
            if f.is_file():
                z.write(f, Path(NAME) / f.relative_to(DIST))
    files = [f for f in DIST.rglob("*") if f.is_file()]
    big = max(files, key=lambda f: f.stat().st_size)
    print(f"{DIST}\n  {len(files)} files, {sum(f.stat().st_size for f in files)/1e6:.1f} MB"
          f"（最大 {big.relative_to(DIST)} {big.stat().st_size/1e6:.1f} MB）\n{zp}  {zp.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
