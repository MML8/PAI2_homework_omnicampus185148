# H-G　ロボット工学の理論による挿入の改善

- 工程：P5.8　／　判定：**一部支持**

## 仮説

運動学による位置補正と力制御による挿入補助で、成功率が向上する。

## 方法

DAgger 後に残った失敗（挿入詰まり）の原因を、接触時の棒と筒の相対位置から診断した。そのうえで、①ヤコビアンの擬似逆行列による位置補正（Δq = J⁺Δx）②挿入時のアドミッタンス制御 ③再挿入動作 を、探索用の初期配置（seed 1000〜1099）で比較した。

## 結果

位置補正（下 3mm）で 71 → 86%（p=0.008）。挿入時のアドミッタンス制御は逆効果、再挿入動作は効果がなかった。

## 図

![p58_insert_offset.png](figures/p58_insert_offset.png)

![p58_g_sweep.png](figures/p58_g_sweep.png)

## 動画

- [`videos/HG_position_seed1007.mp4`](videos/HG_position_seed1007.mp4)：方策のみは挿入詰まりで失敗、位置補正ありは成功（初期配置 1007）
- [`videos/HG_position_seed1003.mp4`](videos/HG_position_seed1003.mp4)：逆に、位置補正で失敗した例（初期配置 1003）。補正は平均では有効だが、全ての回で効くわけではない

シミュレーション映像は上方カメラ（640×480、50 Hz）。比較動画・並列表示は2倍速。

## 表（数値の出典）

- [`tables/p58_g_sweep.csv`](tables/p58_g_sweep.csv)
- [`tables/p58_insert_diag.csv`](tables/p58_insert_diag.csv)
- [`tables/p58_insert_bins.csv`](tables/p58_insert_bins.csv)
- [`tables/p58_insert_episodes.csv`](tables/p58_insert_episodes.csv)

## コード

コードは共通の `src/` にある（スクリプト同士が import し合うため1か所にまとめている）。各スクリプトの先頭に入力・出力を書いている。

- [`src/analyze_insert.py`](../../src/analyze_insert.py)
- [`src/insert_assist.py`](../../src/insert_assist.py)
- [`src/probe_insert.py`](../../src/probe_insert.py)
- [`src/calib_runs.sh`](../../src/calib_runs.sh)
- [`src/sweep_g1.sh`](../../src/sweep_g1.sh)
- [`src/sweep.py`](../../src/sweep.py)
- [`src/summ_runs.py`](../../src/summ_runs.py)
- [`src/report_p58.py`](../../src/report_p58.py)
- [`src/record_hg.py`](../../src/record_hg.py)

## 実行例（リポジトリの最上位で実行）

```powershell
bash src/calib_runs.sh
.venv\Scripts\python.exe src\analyze_insert.py --dir calib_dagger3
bash src/sweep_g1.sh
.venv\Scripts\python.exe src\summ_runs.py g1_dagger3 g2_dagger3 --base calib_dagger3
.venv\Scripts\python.exe src\report_p58.py --part g
```

`models/`（追加学習したモデルの重み）は容量が大きいためリポジトリに含めていない。H-F の手順（`src/finetune.py`, `src/dagger_loop.sh`）で作り直せる。
