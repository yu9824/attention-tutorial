# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## 概要

PyTorch で attention / Transformer をスクラッチ実装しながら学ぶ教育用チュートリアル。`notebooks/` の 01→04 を番号順に学ぶ構成で、各ノートブックは独立実行可能。ライブラリではなく教材なので、パッケージ化はしていない（`pyproject.toml` の `py-modules = []`）。

## jupytext ワークフロー（最重要）

ソースは **`.py`（percent 形式）** で管理し、`.ipynb` は生成物。`.ipynb` は `.gitignore` 済みで追跡しない（[jupytext.toml](jupytext.toml) で `formats = "ipynb,py:percent"` にペアリング）。

- **編集は必ず `.py` 側で行う。** `.ipynb` を直接編集しない（生成物であり、Git 管理外）。
- `.py` の `# %%` はコードセル、`# %% [markdown]` は Markdown セルの区切り。ファイル冒頭のコメントブロック（`# ---` で囲まれた jupytext ヘッダー）は消さない。
- 双方向同期は `jupytext --sync notebooks/*.py`。VSCode では `.ipynb` 保存時に `jupytext --sync` が自動実行される設定（[.vscode/settings.json](.vscode/settings.json)）。
- `.py` から `.ipynb` 生成: `jupytext --to notebook notebooks/*.py`（出力込みは `--execute` を付ける）。

各ノートブックは冒頭で前ノートブックの関数（`scaled_dot_product_attention` など）を再掲して自己完結させている。共通実装を import で共有せず、各ファイルにコピーして独立性を保つ方針。実装を変更する際は、後続ノートブックの再掲コピーとの整合に注意する。

## コマンド

```bash
# セットアップ（依存の唯一の情報源は pyproject.toml）
uv sync --extra dev              # uv
pip install -e ".[dev]"          # conda + pip（environment.yml でも可）

# 動作確認: .py を直接実行してエラーなく通ることを確認
python notebooks/01_scaled_dot_product_attention.py

# Lint / 型チェック
ruff check .
ruff format .
mypy notebooks/
```

- ruff: line-length 79、`F401`（未使用 import）は自動修正しない設定（[ruff.toml](ruff.toml)）。
- mypy: `ignore_missing_imports = True`（[mypy.ini](mypy.ini)）。
- テストフレームワークは無い。検証は「`.py` が実行時エラーなく通ること」が基準。

## 内容の対応

| # | ファイル | 主な実装 |
|---|---|---|
| 01 | `01_scaled_dot_product_attention.py` | `scaled_dot_product_attention`、√dₖ スケーリングの理由、重みの可視化 |
| 02 | `02_self_and_cross_attention.py` | `QKVProjection`、self/cross、padding/causal mask |
| 03 | `03_multi_head_attention.py` | `MultiHeadAttention`、head 分割・結合 |
| 04 | `04_transformer_block.py` | `PositionalEncoding` / `FeedForward` / `EncoderBlock` / `TransformerEncoder`（Pre-LN） |

## 方針

- CPU で動く軽い構成を保つ（torch / numpy / matplotlib のみ）。重い依存やデータセットを増やさない。
- 教材なので、数式（Markdown セルの LaTeX）とコードの対応を崩さない。コード変更時は対応する説明セルも更新する。
