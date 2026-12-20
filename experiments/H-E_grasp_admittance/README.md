# H-E　把持時のアドミッタンス制御

- 工程：P5.5　／　判定：**一部支持**

## 仮説

把持時のアドミッタンス制御で、把持ミスと挿入詰まりを減らせる。

## 方法

学習済み方策の指令に、指先の接触力にもとづく力制限（アドミッタンス制御）と把持のやり直しを重ね、同じ初期配置300回で「方策のみ」と対応のある比較を行った。

## 結果

成功率 18.0 → 23.3%（p=0.0009）。把持ミスは減ったが、挿入詰まりは変わらなかった。

## 図

![p55_he_success.png](figures/p55_he_success.png)

![p55_he_grasp_funnel.png](figures/p55_he_grasp_funnel.png)

![p55_he_force_example.png](figures/p55_he_force_example.png)

## 動画

- [`videos/HE_recovery_ep0007.mp4`](videos/HE_recovery_ep0007.mp4)：通常の制御は把持ミスで失敗、回復制御ありは成功（初期配置 7）
- [`videos/HE_recovery_ep0162.mp4`](videos/HE_recovery_ep0162.mp4)：同上（初期配置 162）

シミュレーション映像は上方カメラ（640×480、50 Hz）。比較動画・並列表示は2倍速。

## 表（数値の出典）

- [`tables/p55_he_summary.csv`](tables/p55_he_summary.csv)
- [`tables/p55_he_tests.csv`](tables/p55_he_tests.csv)
- [`tables/p55_he_by_class.csv`](tables/p55_he_by_class.csv)
- [`tables/p55_he_by_episode.csv`](tables/p55_he_by_episode.csv)

## コード

コードは共通の `src/` にある（スクリプト同士が import し合うため1か所にまとめている）。各スクリプトの先頭に入力・出力を書いている。

- [`src/recover.py`](../../src/recover.py)
- [`src/run_eval.py`](../../src/run_eval.py)
- [`src/compare_he.py`](../../src/compare_he.py)
- [`src/report_p55.py`](../../src/report_p55.py)

## 実行例（リポジトリの最上位で実行）

```powershell
.venv\Scripts\python.exe src\run_eval.py --label H-E基準本番 --n 300 --max-steps 600 --out he_base600
.venv\Scripts\python.exe src\run_eval.py --label H-E回復本番 --n 300 --max-steps 600 --controller recover --out he_recover600
.venv\Scripts\python.exe src\compare_he.py
.venv\Scripts\python.exe src\report_p55.py
```
