# H-B　失敗の発生工程

- 工程：P4　／　判定：**支持**

## 仮説

失敗は、物体に接触する工程（把持・挿入）に集中する。

## 方法

H-A の失敗248回を、到達した報酬段階と物体・指の状態から「最初に破綻した工程」に分類し（ルールベース）、分類ごとに代表動画を目視で確認した。

## 結果

失敗の96%が接触工程（把持ミス43%、挿入詰まり42%）。自由空間の移動での失敗はわずかだった。

## 図

![p4_hb_failure_classes.png](figures/p4_hb_failure_classes.png)

![p4_stage_funnel.png](figures/p4_stage_funnel.png)

## 動画

ファイル名の記号は失敗の分類：A1＝到達ミス（空振り）、A2＝把持ミス、B1＝搬送中の落下、B2＝位置合わせ未達、C1＝挿入中の外れ・落下、C2＝挿入詰まり（時間切れ）、X＝物理破綻（すり抜け）。数字はエピソード番号（初期配置）。分類の定義と件数は [`tables/p4_video_checklist.md`](tables/p4_video_checklist.md) と `src/classify.py` を参照。

- [`videos/fail_A1_ep0009.mp4`](videos/fail_A1_ep0009.mp4)
- [`videos/fail_A1_ep0084.mp4`](videos/fail_A1_ep0084.mp4)
- [`videos/fail_A2_ep0007.mp4`](videos/fail_A2_ep0007.mp4)
- [`videos/fail_A2_ep0008.mp4`](videos/fail_A2_ep0008.mp4)
- [`videos/fail_B1_ep0001.mp4`](videos/fail_B1_ep0001.mp4)
- [`videos/fail_B1_ep0034.mp4`](videos/fail_B1_ep0034.mp4)
- [`videos/fail_B2_ep0019.mp4`](videos/fail_B2_ep0019.mp4)
- [`videos/fail_B2_ep0038.mp4`](videos/fail_B2_ep0038.mp4)
- [`videos/fail_C1_ep0021.mp4`](videos/fail_C1_ep0021.mp4)
- [`videos/fail_C1_ep0022.mp4`](videos/fail_C1_ep0022.mp4)
- [`videos/fail_C2_ep0000.mp4`](videos/fail_C2_ep0000.mp4)
- [`videos/fail_C2_ep0003.mp4`](videos/fail_C2_ep0003.mp4)
- [`videos/fail_X_ep0160.mp4`](videos/fail_X_ep0160.mp4)

シミュレーション映像は上方カメラ（640×480、50 Hz）。比較動画・並列表示は2倍速。

## 表（数値の出典）

- [`tables/p4_failure_classes_summary.csv`](tables/p4_failure_classes_summary.csv)
- [`tables/p4_failure_classes_by_episode.csv`](tables/p4_failure_classes_by_episode.csv)
- [`tables/p4_video_checklist.md`](tables/p4_video_checklist.md)

## コード

コードは共通の `src/` にある（スクリプト同士が import し合うため1か所にまとめている）。各スクリプトの先頭に入力・出力を書いている。

- [`src/classify.py`](../../src/classify.py)
- [`src/report_p4.py`](../../src/report_p4.py)
- [`src/cut_videos.py`](../../src/cut_videos.py)

## 実行例（リポジトリの最上位で実行）

```powershell
.venv\Scripts\python.exe src\report_p4.py
.venv\Scripts\python.exe src\cut_videos.py --k 2
```
