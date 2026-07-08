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
# # 03. Multi-Head Attention
#
# 単一の attention は「1 種類の注目の仕方」しかできません。**multi-head
# attention** は、埋め込みを複数の **head**（部分空間）に分け、各 head で
# 別々に attention を計算してから結合します。これにより「文法的な依存」
# 「共参照」など**異なる関係を同時に捉える**ことができます。
#
# ゴール:
#
# 1. head 分割・結合のテンソル操作を理解する
# 2. `nn.Module` として `MultiHeadAttention` を実装する
# 3. バッチ次元込みの形状 `(B, H, L, d)` を追えるようになる
# 4. head ごとに異なる attention パターンを可視化する

# %% [markdown]
# ## 1. アイデアと数式
#
# 埋め込み次元 $d_{\text{model}}$ を $h$ 個の head に分けます
# （各 head の次元 $d_k = d_{\text{model}} / h$）。head $i$ は
#
# $$
# \mathrm{head}_i = \mathrm{Attention}(QW_i^Q,\, KW_i^K,\, VW_i^V)
# $$
#
# を計算し、すべての head を連結して出力射影 $W^O$ を掛けます:
#
# $$
# \mathrm{MHA}(Q,K,V)
# = \mathrm{Concat}(\mathrm{head}_1, \dots, \mathrm{head}_h)\, W^O
# $$
#
# 実装上は、head ごとに小さな $W_i$ を持つ代わりに、**大きな
# $W^Q, W^K, W^V \in \mathbb{R}^{d_{\text{model}} \times d_{\text{model}}}$
# を 1 回掛けてから $h$ 個に reshape** します（等価かつ高速）。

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
# ## 2. head 分割・結合のテンソル操作
#
# バッチを含めた形状の流れが要です。$B$=バッチ, $L$=系列長,
# $h$=head 数, $d_k$=head 次元:
#
# ```
# (B, L, d_model)
#   --Linear-->        (B, L, d_model)
#   --view-->          (B, L, h, d_k)
#   --transpose-->     (B, h, L, d_k)   # head を batch の隣に出す
#   --attention-->     (B, h, L, d_k)
#   --transpose+view-->(B, L, d_model)  # 元に戻して結合
# ```
#
# `(B, h, L, d_k)` の形にすると、01 で作った関数がそのまま**最後の 2 軸**
# に対して働き、head 次元はバッチのように一括処理されます。

# %%
B, L, d_model, h = 2, 5, 16, 4
d_k = d_model // h
x = torch.randn(B, L, d_model)

# (B, L, d_model) -> (B, L, h, d_k) -> (B, h, L, d_k)
split = x.view(B, L, h, d_k).transpose(1, 2)
print("分割後:", tuple(split.shape))  # (2, 4, 5, 4)

# 結合は逆操作: (B, h, L, d_k) -> (B, L, h, d_k) -> (B, L, d_model)
merged = split.transpose(1, 2).contiguous().view(B, L, d_model)
print("結合後:", tuple(merged.shape))  # (2, 5, 16)
print("往復で復元できるか:", torch.allclose(merged, x))

# %% [markdown]
# ## 3. `MultiHeadAttention` を実装
#
# self / cross の両方に使えるよう、`query` と `key_value` を別々に受け取り
# ます（同じテンソルを渡せば self-attention）。`mask` は 01 と同じ規約
# （True=遮断）で、`(L_q, L_k)` を渡せば head・batch にブロードキャスト
# されます。

# %%
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model は num_heads で割り切れる必要があります")
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (B, L, d_model) -> (B, h, L, d_k)
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.d_k).transpose(1, 2)

    def _merge_heads(self, x: torch.Tensor) -> torch.Tensor:
        # (B, h, L, d_k) -> (B, L, d_model)
        B, _, L, _ = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, self.d_model)

    def forward(
        self,
        query: torch.Tensor,      # (B, L_q, d_model)
        key_value: torch.Tensor,  # (B, L_k, d_model)
        mask: torch.Tensor | None = None,  # (L_q, L_k) など, True=遮断
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self._split_heads(self.w_q(query))      # (B, h, L_q, d_k)
        k = self._split_heads(self.w_k(key_value))  # (B, h, L_k, d_k)
        v = self._split_heads(self.w_v(key_value))  # (B, h, L_k, d_k)

        out, attn = scaled_dot_product_attention(q, k, v, mask=mask)
        out = self._merge_heads(out)                # (B, L_q, d_model)
        return self.w_o(out), attn                  # attn: (B, h, L_q, L_k)


# %% [markdown]
# ## 4. 動作確認（self-attention として使う）

# %%
mha = MultiHeadAttention(d_model=16, num_heads=4)
x = torch.randn(B, L, d_model)

out, attn = mha(x, x)  # query と key_value に同じ x -> self-attention
print("出力:", tuple(out.shape))       # (2, 5, 16) 入力と同形
print("attention 重み:", tuple(attn.shape))  # (2, 4, 5, 5) = (B, h, L, L)
print("各 head・各行の和:", attn.sum(-1)[0, 0])  # すべて 1

# パラメータ数も確認（4 つの Linear: Q,K,V,O）
n_params = sum(p.numel() for p in mha.parameters())
print("パラメータ数:", n_params)  # 4 * (16*16 + 16)

# %% [markdown]
# ## 5. causal mask との併用
#
# 01・02 と同じ `(L, L)` の causal mask をそのまま渡せます。ブロード
# キャストで `(B, h, L, L)` に自動拡張され、全 head に同じ制約がかかります。

# %%
causal = torch.triu(torch.ones(L, L, dtype=torch.bool), diagonal=1)
_, causal_attn = mha(x, x, mask=causal)
print("head 0 の causal 重み（下三角になるはず）:")
print(causal_attn[0, 0].round(decimals=2))

# %% [markdown]
# ## 6. head ごとの注目パターンを可視化
#
# 学習前（ランダム初期化）なのでパターンに意味はありませんが、**head
# ごとに重み行列が異なる**ことは確認できます。学習後はこれらが
# 「近傍」「特定トークン」などに分化していきます。

# %%
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, mha.num_heads, figsize=(12, 3))
for head_idx, ax in enumerate(axes):
    W = causal_attn[0, head_idx].detach()
    im = ax.imshow(W, cmap="viridis", vmin=0, vmax=1)
    ax.set_title(f"head {head_idx}")
    ax.set_xlabel("key index")
    if head_idx == 0:
        ax.set_ylabel("query index")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 7. 計算量の注意
#
# スコア行列 $QK^\top$ は $(L \times L)$ なので、**系列長 $L$ に対して
# 計算量・メモリともに $O(L^2 d)$** です。head 数を増やしても $d_k$ が
# 減るので総計算量は変わりません（$h \cdot d_k = d_{\text{model}}$）。
# 長い系列で $L^2$ が効いてくるのが Transformer の主なボトルネックで、
# FlashAttention や各種の効率化手法はここを狙っています。

# %% [markdown]
# ## まとめ
#
# - multi-head = 埋め込みを $h$ 個の部分空間に分け、**並列に別々の
#   attention** を行って結合する
# - 実装は「大きな Linear を 1 回 → `(B, h, L, d_k)` に reshape →
#   01 の関数 → 戻して $W^O$」
# - self / cross は `query` と `key_value` に何を渡すかで切り替わる
# - 計算量は系列長について $O(L^2 d)$
#
# → 次: `04_transformer_block`（位置符号・残差・LayerNorm・FFN を組む）
