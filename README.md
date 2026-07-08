# attention-tutorial

Self-Attention / Cross-Attention / Transformer を **PyTorch でスクラッチ実装**しながら学ぶチュートリアルです。数式とコードを対応づけ、各ステップを可視化しながら Transformer Encoder ブロックまで組み上げます。

## 学習の流れ

`notebooks/` を番号順に進めてください。各ノートブックは独立して実行できます。

| # | ノートブック | 内容 |
|---|---|---|
| 01 | `01_scaled_dot_product_attention` | Q/K/V の意味、`softmax(QKᵀ/√dₖ)V` をスクラッチ実装。√dₖ スケーリングの理由を実験で確認、attention 重みを可視化 |
| 02 | `02_self_and_cross_attention` | self / cross の違い、padding mask と causal mask |
| 03 | `03_multi_head_attention` | head 分割・結合、`MultiHeadAttention` を `nn.Module` で実装、計算量 O(L²d) |
| 04 | `04_transformer_block` | positional encoding・残差・LayerNorm・FFN を組み、Transformer Encoder を完成（Pre-LN） |

## ノートブックの形式（jupytext）

**ソースは `.py`（percent 形式）**で管理し、`.ipynb` は生成物として扱います（Git がクリーンになり、diff も読みやすい）。[jupytext.toml](jupytext.toml) で `formats = "ipynb,py:percent"` にペアリング済みです。

```bash
# .py から .ipynb を生成（出力を埋め込みたい場合は下の --execute 版）
jupytext --to notebook notebooks/*.py

# 実行結果（ヒートマップ等）込みで .ipynb を作る
jupytext --to notebook --execute notebooks/*.py
```

`.ipynb` は `.gitignore` 済みなので、各自の環境で生成してください。編集は `.py` 側で行い、`jupytext --sync` で双方向に同期できます。

## セットアップ

依存の唯一の情報源は [pyproject.toml](pyproject.toml) です。uv と conda+pip の両方に対応しています。

### A. conda + pip

conda 層で Python を用意し、Python パッケージは pip 経由で `pyproject.toml` に委譲します（[environment.yml](environment.yml) 参照）。

```bash
conda env create -f environment.yml
conda activate attention-tutorial
```

既存の conda 環境を使う場合は、その環境で次を実行するだけです。

```bash
pip install -e ".[dev]"
```

### B. uv

```bash
uv sync --extra dev
```

### 依存

`torch` / `numpy` / `matplotlib`（開発用に `jupytext` / `jupyter` / `nbconvert`）。CPU で動く軽い構成です。GPU(CUDA)版の torch が必要な場合は、公式のインストール手順に従って torch だけ差し替えてください。

## 動作確認

各ノートブックは `.py` として直接実行してもエラーなく通ります。

```bash
python notebooks/01_scaled_dot_product_attention.py
```
