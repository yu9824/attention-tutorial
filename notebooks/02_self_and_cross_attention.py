# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: fairchem312
#     language: python
#     name: fairchem312
# ---

# %% [markdown]
# # 02. Self-Attention と Cross-Attention、そして Mask
#
# 01 では `scaled_dot_product_attention` を作りました。本章では
# **Q, K, V をどこから作るか**で attention の役割が変わることを学びます。
#
# - **self-attention**: Q, K, V を **同じ系列** から作る
#   → 系列内の要素どうしが情報をやり取りする
# - **cross-attention**: Q は系列 A、K, V は **別の系列 B** から作る
#   → 系列 A が系列 B を参照する（翻訳の「原文を見ながら訳す」など）
#
# さらに、注目を制限する 2 種類の **mask** を実装します。
#
# 1. **padding mask**: 長さ揃えのための `<pad>` を無視する
# 2. **causal mask**: 未来のトークンを見せない（言語モデルの自己回帰）

# %% [markdown]
# ## 0. 準備: 01 の関数を再掲
#
# 各ノートブックが独立に動くよう、`scaled_dot_product_attention` を
# ここでも定義します（内容は 01 と同一）。

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,  # True=遮断
) -> tuple[torch.Tensor, torch.Tensor]:
    d_k = query.size(-1)
    scores = query @ key.transpose(-2, -1) / d_k ** 0.5
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    return attn @ value, attn


# %% [markdown]
# ## 1. 埋め込みから Q, K, V を作る
#
# 01 では Q, K, V を最初から別々に与えましたが、実際の入力はトークンの
# 埋め込み $X$ ただ 1 つです。そこから**学習可能な線形変換**
# $W_Q, W_K, W_V$ を掛けて 3 つを作り分けます:
#
# $$
# Q = X W_Q, \quad K = X W_K, \quad V = X W_V
# $$
#
# 同じ $X$ から作るのに 3 つの射影へ分けるのは、01 で触れた
# 「問い合わせ (Q)・照合の目印 (K)・持ち帰る中身 (V)」という異なる
# 役割を、それぞれ独立に学習させるためです。同じ語でも「探すときの
# 表現」と「探されるときの表現」と「中身の表現」を別々に最適化できます。
#
# ここが重要な分岐点です:
#
# - **self-attention**: $Q, K, V$ すべて同じ $X$ から作る
# - **cross-attention**: $Q$ は $X_{\text{query}}$、$K, V$ は
#   $X_{\text{context}}$ から作る
#
# まず線形変換をまとめた小さなモジュールを定義します。

# %%
d_model = 16  # 埋め込み次元


class QKVProjection(nn.Module):
    """埋め込みから Q, K, V を線形変換で作る。

    self-attention なら x_q と x_kv に同じテンソルを渡し、
    cross-attention なら別々のテンソルを渡す。
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.w_q = nn.Linear(d_model, d_model, bias=False)
        self.w_k = nn.Linear(d_model, d_model, bias=False)
        self.w_v = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self, x_q: torch.Tensor, x_kv: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.w_q(x_q), self.w_k(x_kv), self.w_v(x_kv)


proj = QKVProjection(d_model)

# %% [markdown]
# ## 2. Self-Attention
#
# 系列 $X$（長さ 5）を 1 つ用意し、`x_q = x_kv = X` として渡します。
# 出力は入力と同じ長さ 5 で、各位置が「系列内の他の位置」を見て
# 更新されたベクトルになります。

# %%
seq_len = 5
X = torch.randn(seq_len, d_model)

q, k, v = proj(X, X)  # self: 同じ X から
self_out, self_attn = scaled_dot_product_attention(q, k, v)

print("入力 X:", tuple(X.shape))
print("self-attention 出力:", tuple(self_out.shape))   # (5, 16)
print("attention 重み:", tuple(self_attn.shape))        # (5, 5) 正方行列
print("各行の和:", self_attn.sum(-1))

# %% [markdown]
# self-attention の重みは **正方行列 (5×5)** になります。行 $i$・列 $j$ は
# 「位置 $i$ が位置 $j$ をどれだけ見たか」。対角も含め、自分自身にも
# 注目できる点に注意してください。

# %% [markdown]
# ## 3. Cross-Attention
#
# query 側の系列（長さ 3）が、別の context 系列（長さ 6）を参照します。
# これは翻訳のデコーダが「出力を作りながら原文（context）を見る」構図です。
#
# 出力の長さは **query 側の長さ 3** になり、attention 重みは
# **3×6 の長方形** になります（正方形ではない）。

# %%
x_query = torch.randn(3, d_model)    # 例: 生成中の訳文（3 トークン）
x_context = torch.randn(6, d_model)  # 例: 原文（6 トークン）

q, k, v = proj(x_query, x_context)   # cross: Q は query 側, K/V は context 側
cross_out, cross_attn = scaled_dot_product_attention(q, k, v)

print("cross-attention 出力:", tuple(cross_out.shape))  # (3, 16)
print("attention 重み:", tuple(cross_attn.shape))        # (3, 6) 長方形

# %% [markdown]
# ## 4. Padding Mask
#
# ミニバッチでは系列長を揃えるため短い系列に `<pad>` を足します。
# `<pad>` は意味を持たないので **key 側から除外** します。
# 「遮断したい位置を True」とするブール mask を作り、01 の関数に渡します。
#
# 例: 長さ 5 のうち末尾 2 つが `<pad>`。全 query がこの 2 列を見ないよう、
# mask を `(seq_len, seq_len)` にブロードキャストします。

# %%
# True = pad（遮断したい）。key 位置 3,4 が pad とする
key_padding = torch.tensor([False, False, False, True, True])  # (5,)
# (1, 5) にして全 query 行に同じ列マスクを適用（broadcast で 5x5）
pad_mask = key_padding.unsqueeze(0)  # (1, 5)

q, k, v = proj(X, X)
_, masked_attn = scaled_dot_product_attention(q, k, v, mask=pad_mask)

print("pad 列 (3,4) の重みが 0 になっているか:")
print(masked_attn.round(decimals=3))
print("pad 列の合計:", masked_attn[:, 3:].sum().item())  # ≈ 0

# %% [markdown]
# ## 5. Causal Mask（未来を見せない）
#
# GPT のような自己回帰モデルでは、位置 $i$ は **自分より後ろ（未来）の
# 位置を見てはいけません**。これを実現するのが causal mask です。
#
# 「上三角（対角より上）を遮断」する mask を作ります。`torch.triu` の
# `diagonal=1` で対角を含めず上三角だけ True にできます。

# %%
causal = torch.triu(
    torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1
)
print("causal mask (True=遮断):")
print(causal)

q, k, v = proj(X, X)
_, causal_attn = scaled_dot_product_attention(q, k, v, mask=causal)
print("\ncausal attention 重み（右上が 0 = 未来を見ていない）:")
print(causal_attn.round(decimals=3))

# %% [markdown]
# 重み行列が **下三角** になっていれば成功です。位置 0 は自分だけ、
# 位置 4 は 0〜4 すべてを見られます。

# %% [markdown]
# ## 6. 可視化: self / cross / causal の重みを並べる

# %%
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(11, 3.2))
panels = [
    ("self (5x5)", self_attn),
    ("cross (3x6)", cross_attn),
    ("causal (5x5)", causal_attn),
]
for ax, (title, W) in zip(axes, panels):
    im = ax.imshow(W.detach(), cmap="viridis", vmin=0, vmax=1)
    ax.set_title(title)
    ax.set_xlabel("key index")
    ax.set_ylabel("query index")
    fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## まとめ
#
# | | Q の出所 | K, V の出所 | 重みの形 |
# |---|---|---|---|
# | self-attention | 系列 X | 系列 X（同じ） | n×n（正方） |
# | cross-attention | 系列 A | 系列 B（別） | n×m（長方） |
#
# - **self**: 系列内の相互作用。Encoder の各層や Decoder の第 1 attention
# - **cross**: 別系列の参照。Decoder が Encoder 出力を見る箇所
# - **padding mask**: `<pad>` の key 列を遮断（バッチ処理のため）
# - **causal mask**: 上三角を遮断し、未来を隠す（自己回帰生成のため）
# - mask はどれも「遮断位置を $-\infty$ にして softmax で 0 にする」だけ
#
# → 次: `03_multi_head_attention`
