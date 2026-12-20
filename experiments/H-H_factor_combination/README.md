# H-H　有効な要因の組み合わせ

- 工程：P5.8　／　判定：**一部支持**

## 仮説

有効な要因を組み合わせると、効果が加算され成功率がさらに向上する。

## 方法

個別に有効だった要因（2モデル平均、位置補正、再挿入動作など）を L18 直交表で組み合わせ、加算モデルで最良の組み合わせの成功率を予測した。そのうえで未使用の初期配置（seed 8000〜8299）の300回で確認した。

## 結果

2モデル平均（DAgger 第1回＋第3回の方策の出力の平均）の単独の効果で 74.7 → 91.7%（p＜0.0001）。他の要因の上乗せはなく、加算モデルの予測 98.5% とは一致しなかった。

## 図

![p58_hh_effects.png](figures/p58_hh_effects.png)

![p58_confirm.png](figures/p58_confirm.png)

## 動画

- [`videos/grid.mp4`](videos/grid.mp4)：2モデル平均を未使用の初期配置 8000〜8011 で連続12回実行（10回成功・2回失敗、緑枠＝成功、赤枠＝失敗）

シミュレーション映像は上方カメラ（640×480、50 Hz）。比較動画・並列表示は2倍速。

## 表（数値の出典）

- [`tables/p58_hh_effects.csv`](tables/p58_hh_effects.csv)
- [`tables/p58_hh_anova.csv`](tables/p58_hh_anova.csv)
- [`tables/p58_hh_rows.csv`](tables/p58_hh_rows.csv)
- [`tables/p58_hh_pred.json`](tables/p58_hh_pred.json)
- [`tables/p58_confirm.csv`](tables/p58_confirm.csv)
- [`tables/p58_confirm_mcnemar.csv`](tables/p58_confirm_mcnemar.csv)
- [`tables/p58_confirm_offsets.csv`](tables/p58_confirm_offsets.csv)
- [`tables/p58_ensz.csv`](tables/p58_ensz.csv)

## コード

コードは共通の `src/` にある（スクリプト同士が import し合うため1か所にまとめている）。各スクリプトの先頭に入力・出力を書いている。

- [`src/make_l18_hh.py`](../../src/make_l18_hh.py)
- [`src/run_l18_hh.sh`](../../src/run_l18_hh.sh)
- [`src/sweep.py`](../../src/sweep.py)
- [`src/summ_runs.py`](../../src/summ_runs.py)
- [`src/report_p58.py`](../../src/report_p58.py)
- [`src/record_grid.py`](../../src/record_grid.py)

## 実行例（リポジトリの最上位で実行）

```powershell
.venv\Scripts\python.exe src\make_l18_hh.py
bash src/run_l18_hh.sh
.venv\Scripts\python.exe src\report_p58.py --part h
.venv\Scripts\python.exe src\sweep.py conf58_ens --policy models/dagger1/step_012000 --policy2 models/dagger3/step_012000 --seeds 8000 8300 --conds '{\"ens\":{}}'
.venv\Scripts\python.exe src\report_p58.py --part c
.venv\Scripts\python.exe src\record_grid.py --seeds 8000 8012
```

`models/`（追加学習したモデルの重み）は容量が大きいためリポジトリに含めていない。H-F の手順（`src/finetune.py`, `src/dagger_loop.sh`）で作り直せる。
