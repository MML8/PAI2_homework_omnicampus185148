# H-A　学習済み方策の信頼性と現場導入水準との差

- 工程：P2–P4　／　判定：**不支持**

## 仮説

学習済み方策の成功率は、現場導入水準（成功率99.9%）に達している。

## 方法

公開されている学習済み ACT をそのまま300回（初期配置 seed 0〜299）実行し、成功率・初回成功率・P95サイクルタイム・100回あたりの介入回数（失敗して人がやり直す回数）を集計した。

## 結果

成功率 17.3%（300回）、介入回数 82.7回/100回。現場導入水準（介入 0.1回/100回）と約2.9桁の差があった。

## 図

![p4_ha_reliability_gap.png](figures/p4_ha_reliability_gap.png)

![p4_ha_cycle_time.png](figures/p4_ha_cycle_time.png)

![p4_stage_funnel.png](figures/p4_stage_funnel.png)

## 動画

- [`videos/success_ep0002.mp4`](videos/success_ep0002.mp4)：成功した回（初期配置 2）
- [`videos/p1_seed000.mp4`](videos/p1_seed000.mp4)：最初の動作確認（初期配置 0）
- [`videos/fail_A2_ep0007.mp4`](videos/fail_A2_ep0007.mp4)：失敗した回：把持ミス（初期配置 7）
- [`videos/fail_C2_ep0000.mp4`](videos/fail_C2_ep0000.mp4)：失敗した回：挿入詰まり（初期配置 0）

シミュレーション映像は上方カメラ（640×480、50 Hz）。比較動画・並列表示は2倍速。

## 表（数値の出典）

- [`tables/p4_ha_metrics.csv`](tables/p4_ha_metrics.csv)
- [`tables/p3_main300_episodes.csv`](tables/p3_main300_episodes.csv)

## コード

コードは共通の `src/` にある（スクリプト同士が import し合うため1か所にまとめている）。各スクリプトの先頭に入力・出力を書いている。

- [`src/env_check.py`](../../src/env_check.py)
- [`src/logger.py`](../../src/logger.py)
- [`src/run_eval.py`](../../src/run_eval.py)
- [`src/metrics.py`](../../src/metrics.py)
- [`src/report_p4.py`](../../src/report_p4.py)

## 実行例（リポジトリの最上位で実行）

```powershell
.venv\Scripts\python.exe src\env_check.py
.venv\Scripts\python.exe src\run_eval.py --label P3本番 --n 300
.venv\Scripts\python.exe src\metrics.py --n 300
.venv\Scripts\python.exe src\report_p4.py
```
