# H-C　接触力による失敗予測

- 工程：P5　／　判定：**一部支持**

## 仮説

指先の接触力の時系列から、失敗を事前に予測できる。

## 方法

時刻 t（2〜7秒）までの信号だけで最終的な失敗を予測する分類器（ロジスティック回帰・ランダムフォレスト）を作り、①関節角のみ ②関節角＋指先の接触力 を、エピソード単位の交差検証で比較した。報酬段階・成功フラグは特徴量に使っていない。

## 結果

AUROC 0.75（関節角のみ）→ 0.81（＋指先の接触力、4秒時点）。誤報率10%以下で把持ミスは96%を検知できたが、挿入詰まりは42%以下にとどまった。

## 図

![p5_hc_auroc_vs_time.png](figures/p5_hc_auroc_vs_time.png)

![p5_hc_detection_by_class.png](figures/p5_hc_detection_by_class.png)

![p5_force_profiles.png](figures/p5_force_profiles.png)

## 動画

- [`videos/HC_prediction_ep0113.mp4`](videos/HC_prediction_ep0113.mp4)：成功した回（初期配置 24）と失敗した回（初期配置 113）。各時刻の失敗の予測確率を重ねて表示。失敗した回では、関節角のみでは警報が出ず、関節角＋接触力では5秒で警報（失敗が見えたのは8秒）

シミュレーション映像は上方カメラ（640×480、50 Hz）。比較動画・並列表示は2倍速。

## 表（数値の出典）

- [`tables/p5_auroc.csv`](tables/p5_auroc.csv)
- [`tables/p5_auroc_paired_diff.csv`](tables/p5_auroc_paired_diff.csv)
- [`tables/p5_detection_by_class.csv`](tables/p5_detection_by_class.csv)
- [`tables/p5_leadtime_summary.csv`](tables/p5_leadtime_summary.csv)
- [`tables/p5_oof_scores.csv`](tables/p5_oof_scores.csv)

## コード

コードは共通の `src/` にある（スクリプト同士が import し合うため1か所にまとめている）。各スクリプトの先頭に入力・出力を書いている。

- [`src/predict.py`](../../src/predict.py)
- [`src/report_p5.py`](../../src/report_p5.py)

## 実行例（リポジトリの最上位で実行）

```powershell
.venv\Scripts\python.exe src\predict.py
.venv\Scripts\python.exe src\report_p5.py
```
