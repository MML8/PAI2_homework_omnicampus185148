# H-D　力センサーの品質と失敗予測

- 工程：P6　／　判定：**一部支持**

## 仮説

力センサーの品質が低下すると、失敗予測の性能が低下する。

## 方法

H-C で記録した指先の接触力に、雑音・分解能（量子化）・測定範囲（飽和）・応答遅れ（ローパス）を段階的に加え、H-C と同じ方法で予測性能（AUROC）を再評価した。

## 結果

応答遅れでのみ低下した（AUROC 0.815 → 0.787）。雑音・分解能・測定範囲では変わらなかった。

## 図

![p6_degrade.png](figures/p6_degrade.png)

## 動画

H-D は H-A で記録した300回の信号を加工して再解析した検証で、ロボットを新たに動かしていないため、固有の動作動画はない。解析対象の動作は [H-C の動画](../H-C_failure_prediction/videos/) と同じ。

## 表（数値の出典）

- [`tables/p6_degrade_auroc.csv`](tables/p6_degrade_auroc.csv)
- [`tables/p6_degrade_folds.csv`](tables/p6_degrade_folds.csv)

## コード

コードは共通の `src/` にある（スクリプト同士が import し合うため1か所にまとめている）。各スクリプトの先頭に入力・出力を書いている。

- [`src/degrade.py`](../../src/degrade.py)
- [`src/predict.py`](../../src/predict.py)

## 実行例（リポジトリの最上位で実行）

```powershell
.venv\Scripts\python.exe src\degrade.py
```
