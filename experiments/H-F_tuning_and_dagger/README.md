# H-F　実行時の設定の最適化と方策の追加学習

- 工程：P5.7　／　判定：**一部支持**

## 仮説

実行時の設定の最適化と方策の追加学習で、成功率を大きく上げられる。

## 方法

①タグチメソッドの L18 直交表とベイズ最適化（Optuna）で、実行時の設定（行動のまとめ方・速度・力制限など）を探索した。②物体の位置を知るスクリプト制御を教師として、DAgger（方策が動かした状態に教師の正解を付けて追加学習）を行った。③どちらも、探索に使っていない初期配置（seed 5000〜5299）で確認した。

## 結果

①の設定の最適化では約20%が上限だった。②の DAgger による追加学習で 19.7 → 73.3%（未使用の初期配置300回、p＜0.0001）。

## 図

![p57_l18_effects.png](figures/p57_l18_effects.png)

![p57_confirm.png](figures/p57_confirm.png)

![p57_pose_map.png](figures/p57_pose_map.png)

## 動画

- [`videos/HF_dagger_seed5000.mp4`](videos/HF_dagger_seed5000.mp4)：元の方策は失敗、DAgger 第1回は成功（未使用の初期配置 5000）
- [`videos/HF_dagger_seed5006.mp4`](videos/HF_dagger_seed5006.mp4)：比較の別の例（未使用の初期配置 5006）

シミュレーション映像は上方カメラ（640×480、50 Hz）。比較動画・並列表示は2倍速。

## 表（数値の出典）

- [`tables/p57_l18_effects.csv`](tables/p57_l18_effects.csv)
- [`tables/p57_l18_anova.csv`](tables/p57_l18_anova.csv)
- [`tables/p57_l18_rows.csv`](tables/p57_l18_rows.csv)
- [`tables/p57_bo_trials.csv`](tables/p57_bo_trials.csv)
- [`tables/p57_bo_importance.csv`](tables/p57_bo_importance.csv)
- [`tables/p57_confirm.csv`](tables/p57_confirm.csv)
- [`tables/p57_confirm_tests.csv`](tables/p57_confirm_tests.csv)
- [`tables/p57_pose_cv.csv`](tables/p57_pose_cv.csv)
- [`tables/p57_pose_region.csv`](tables/p57_pose_region.csv)

## コード

コードは共通の `src/` にある（スクリプト同士が import し合うため1か所にまとめている）。各スクリプトの先頭に入力・出力を書いている。

- [`src/augment.py`](../../src/augment.py)
- [`src/make_l18.py`](../../src/make_l18.py)
- [`src/analyze_l18.py`](../../src/analyze_l18.py)
- [`src/bo_search.py`](../../src/bo_search.py)
- [`src/search_launch.py`](../../src/search_launch.py)
- [`src/search_worker.py`](../../src/search_worker.py)
- [`src/trigger.py`](../../src/trigger.py)
- [`src/train_trigger.py`](../../src/train_trigger.py)
- [`src/scripted_expert.py`](../../src/scripted_expert.py)
- [`src/finetune.py`](../../src/finetune.py)
- [`src/dagger_collect.py`](../../src/dagger_collect.py)
- [`src/dagger_loop.sh`](../../src/dagger_loop.sh)
- [`src/eval_ckpts.sh`](../../src/eval_ckpts.sh)
- [`src/confirm.sh`](../../src/confirm.sh)
- [`src/analyze_confirm.py`](../../src/analyze_confirm.py)
- [`src/analyze_pose.py`](../../src/analyze_pose.py)
- [`src/record_compare.py`](../../src/record_compare.py)

## 実行例（リポジトリの最上位で実行）

```powershell
.venv\Scripts\python.exe src\make_l18.py
.venv\Scripts\python.exe src\analyze_l18.py
.venv\Scripts\python.exe src\bo_search.py --rounds 10 --batch 4
bash src/dagger_loop.sh models/ft_expert/step_030000 1 3 12000
bash src/confirm.sh
.venv\Scripts\python.exe src\analyze_confirm.py
```

`models/`（追加学習したモデルの重み）は容量が大きいためリポジトリに含めていない。H-F の手順（`src/finetune.py`, `src/dagger_loop.sh`）で作り直せる。
