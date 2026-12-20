# 双腕ロボットの挿入作業における成功率向上の検討 ―現場導入水準の成功率を目指して―

シミュレーション上の双腕ロボット（[gym-aloha](https://github.com/huggingface/gym-aloha) `AlohaInsertion-v0`、MuJoCo）によるペグの挿入作業を対象に、公開されている学習済みの方策 [ACT](https://huggingface.co/lerobot/act_aloha_sim_insertion_human)（LeRobot）を数百〜数千回自動で実行し、8つの仮説を順に検証した（Physical AI 講座 最終課題）。用語の定義は [`docs/glossary.md`](docs/glossary.md) にまとめ、動画・レポート・図で共通に用いている。

## 提出物

| 提出物 | ファイル |
|---|---|
| レポート | [`report/report.pdf`](report/report.pdf)（原稿 [`report/draft.md`](report/draft.md)、Word 版 [`report/report.docx`](report/report.docx)） |
| 動画（180秒、シミュレーション映像は2倍速） | [`video/summary.mp4`](video/summary.mp4)（スライド `video/slides.pptx`、生成 `src/make_video.py`） |
| コード | `src/`（各スクリプトの先頭に入力・出力・実行例を記載） |

## 検証ごとのフォルダ

検証（仮説）ごとに、仮説・方法・結果・図・表・代表動画・コード・実行例を1つのフォルダにまとめた。

| | 検証 | 判定 | フォルダ | 代表動画 |
|---|---|---|---|---|
| H-A | 学習済み方策の信頼性と現場導入水準との差 | 不支持 | [`experiments/H-A_reliability_gap`](experiments/H-A_reliability_gap/) | 4本 |
| H-B | 失敗の発生工程 | 支持 | [`experiments/H-B_failure_phase`](experiments/H-B_failure_phase/) | 13本 |
| H-C | 接触力による失敗予測 | 一部支持 | [`experiments/H-C_failure_prediction`](experiments/H-C_failure_prediction/) | 1本 |
| H-D | 力センサーの品質と失敗予測 | 一部支持 | [`experiments/H-D_sensor_degradation`](experiments/H-D_sensor_degradation/) | なし（再解析のみ） |
| H-E | 把持時のアドミッタンス制御 | 一部支持 | [`experiments/H-E_grasp_admittance`](experiments/H-E_grasp_admittance/) | 2本 |
| H-F | 実行時の設定の最適化と方策の追加学習 | 一部支持 | [`experiments/H-F_tuning_and_dagger`](experiments/H-F_tuning_and_dagger/) | 2本 |
| H-G | ロボット工学の理論による挿入の改善 | 一部支持 | [`experiments/H-G_insertion_theory`](experiments/H-G_insertion_theory/) | 2本 |
| H-H | 有効な要因の組み合わせ | 一部支持 | [`experiments/H-H_factor_combination`](experiments/H-H_factor_combination/) | 1本 |

## 結果の要点

判定は、結果が仮説と一致した場合を「支持」、一部の条件・対象でのみ一致した場合を「一部支持」、一致しなかった場合を「不支持」とした。

| | 仮説 | 結果 | 判定 | 図 |
|---|---|---|---|---|
| H-A | 学習済み方策の成功率は、現場導入水準（成功率99.9%）に達している | 成功率 17.3%（300回）、介入回数 82.7回/100回。現場導入水準と約2.9桁の差 | 不支持 | `outputs/figures/p4_ha_reliability_gap.png` |
| H-B | 失敗は、物体に接触する工程（把持・挿入）に集中する | 失敗の96%が接触工程（把持ミス43%、挿入詰まり42%） | 支持 | `outputs/figures/p4_hb_failure_classes.png` |
| H-C | 指先の接触力の時系列から、失敗を事前に予測できる | AUROC 0.75（関節角のみ）→ 0.81（＋指先の接触力、4秒時点）。誤報率10%以下で把持ミスは96%検知、挿入詰まりは42%以下 | 一部支持 | `outputs/figures/p5_hc_auroc_vs_time.png` |
| H-E | 把持時のアドミッタンス制御で、把持ミスと挿入詰まりを減らせる | 成功率 18.0 → 23.3%（p=0.0009）。把持ミスは減少、挿入詰まりは不変 | 一部支持 | `outputs/figures/p55_he_success.png` |
| H-F | 実行時の設定の最適化と方策の追加学習で、成功率を大きく上げられる | 直交表実験（L18）・ベイズ最適化では約20%が上限。DAgger による追加学習で 19.7 → 73.3%（未使用の初期配置300回、p＜0.0001） | 一部支持 | `outputs/figures/p57_l18_effects.png`, `outputs/figures/p57_confirm.png` |
| H-D | 力センサーの品質が低下すると、失敗予測の性能が低下する | 応答遅れでのみ低下（AUROC 0.815 → 0.787）。雑音・分解能・測定範囲では不変 | 一部支持 | `outputs/figures/p6_degrade.png` |
| H-G | 運動学による位置補正と力制御による挿入補助で、成功率が向上する | 位置補正（Δq = J⁺Δx）で 71 → 86%（p=0.008）。挿入時のアドミッタンス制御は逆効果、再挿入動作は効果なし | 一部支持 | `outputs/figures/p58_insert_offset.png`, `outputs/figures/p58_g_sweep.png` |
| H-H | 有効な要因を組み合わせると、効果が加算され成功率がさらに向上する | 2モデル平均（DAgger 第1回＋第3回の方策の出力の平均）の単独の効果で 74.7 → 91.7%（p＜0.0001）。他の要因の上乗せはなく、加算モデルの予測 98.5% と一致しなかった | 一部支持 | `outputs/figures/p58_hh_effects.png`, `outputs/figures/p58_confirm.png` |

DAgger の教師はシミュレーションでのみ得られる物体の正確な位置を使うが、使うのは学習時だけである。評価時の方策の入力は元の方策と同じ（カメラ画像＋関節角）。

## 動作環境

- Windows 11 / Python 3.12 / NVIDIA GPU（RTX 3060 Ti 8GB で確認）
- 依存パッケージは `requirements.txt` にバージョンを固定している。

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe -r requirements.txt
.venv\Scripts\python.exe src\env_check.py      # 学習済みACTで1エピソード実行・動画保存
```

設定（シード・試行数・予測時刻など）は `configs/eval.yaml` に集約している。

## 再現手順

| フェーズ | 内容 | 主なスクリプト |
|---|---|---|
| P2–P3 | 評価ハーネス・ロガーで300回試行（途中再開可） | `src/run_eval.py`, `src/logger.py` |
| P4 | 受入試験指標・失敗分類・代表動画 | `src/metrics.py`, `src/classify.py`, `src/report_p4.py`, `src/cut_videos.py` |
| P5 | 失敗予測（時刻別 AUROC・リードタイム） | `src/predict.py`, `src/report_p5.py` |
| P6 | 力センサーの劣化と予測性能 | `src/degrade.py` |
| P5.5 | 把持時のアドミッタンス制御 | `src/recover.py`, `src/compare_he.py`, `src/report_p55.py` |
| P5.7① | L18 直交表・ベイズ最適化・初期配置の分析 | `src/make_l18.py`, `src/analyze_l18.py`, `src/bo_search.py`, `src/analyze_pose.py`（実行は `src/search_launch.py` / `src/search_worker.py` で並列化） |
| P5.7② | 教師・追加学習・DAgger | `src/scripted_expert.py`, `src/finetune.py`, `src/dagger_collect.py`, `src/dagger_loop.sh` |
| P5.7③ | 未使用の初期配置での確認実験 | `src/confirm.sh`, `src/analyze_confirm.py` |
| P5.8 | 挿入の診断・理論に基づく改善（位置補正／挿入時のアドミッタンス制御／再挿入動作）・L18 による組み合わせ・確認実験 | `src/analyze_insert.py`, `src/insert_assist.py`, `src/sweep.py`, `src/summ_runs.py`, `src/make_l18_hh.py`, `src/run_l18_hh.sh`, `src/report_p58.py` |
| P7 | 比較動画・2モデル平均の12回の並列表示・提出動画・スライド・レポート | `src/record_compare.py`, `src/record_grid.py`, `src/make_video.py`, `src/make_slides.py`, `src/make_docx.py` |
| 公開 | 検証ごとの代表動画（改善前後の左右比較、H-G の録画）・公開用パッケージの組み立て | `src/record_hg.py`, `src/make_pair_clips.py`, `tools/build_package.py` |

例：DAgger を3回まわす（教師の実演で学習したモデルから開始）

```powershell
bash src/dagger_loop.sh models/ft_expert/step_030000 1 3 12000
```

例：2モデル平均（DAgger 第1回＋第3回の方策の出力の平均）を未使用の初期配置300回で評価する

```powershell
.venv\Scripts\python.exe src\sweep.py conf58_ens --policy models/dagger1/step_012000 --policy2 models/dagger3/step_012000 --seeds 8000 8300 --conds '{\"ens\":{}}'
.venv\Scripts\python.exe src\summ_runs.py conf58_ens
```

各スクリプトの先頭に、入力・出力・実行例を書いている。

## ディレクトリ

```
configs/eval.yaml        シード・試行数などの設定
src/                     実験・集計・図のスクリプト
outputs/tables/          集計結果（CSV）…レポートの数値の出典
outputs/figures/         図（各図に出典ファイル名を記載）
outputs/search/          L18・ベイズ最適化・DAgger・確認実験の1エピソードごとの結果（jsonl）
outputs/videos/representative/  代表動画の元ファイル（失敗分類ごと、改善前後の比較、並列表示）
docs/notes.md            ソース・実行結果で確認した事実
docs/decisions.md        判断の経緯
PROGRESS.md, status/     進捗の記録（status/status.json から tools/update_status.py で自動生成）
experiments/H-*/         検証ごとのまとめ（README・図・表・代表動画）
video/                   提出動画（summary.mp4）とスライド（slides.pptx）
report/                  レポート（draft.md → report.pdf / report.docx）
docs/glossary.md         用語の定義
```

大きなデータ（エピソードの時系列 `.npz`、全動画、追加学習したモデルの重み、実行ログ）はリポジトリに含めていない（`.gitignore`）。

## 注意

- 結果はシミュレーションでのもの。接触モデルは粗く（物体のめり込み、1万 N 級の力の突出値）、力の値をそのまま実機に当てはめることはできない。
- GPU 推論には微小な非決定性があり、境界のエピソードでは再実行で成否が反転することがある（`docs/notes.md`）。
