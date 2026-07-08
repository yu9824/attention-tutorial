# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: fairchem312
#     language: python
#     name: fairchem312
# ---

# %% [markdown]
# # 01. Scaled Dot-Product Attention（注意機構の心臓部）
#
# このノートブックでは、Transformer の最小単位である
# **scaled dot-product attention** を PyTorch でスクラッチ実装します。
#
# ゴール:
#
# 1. Query / Key / Value（Q, K, V）が何を表すのかを理解する
# 2. 「内積 → スケーリング → softmax → 加重和」という 4 ステップを
#    数式とコードの両方で対応づける
# 3. なぜ $\sqrt{d_k}$ で割るのか（scaling の理由）を実験で確かめる
# 4. attention 重みをヒートマップで可視化する

# %% [markdown]
# ## 0. 直感: attention は「柔らかい検索」である
#
# attention は「**クエリを投げて、関連する情報を辞書から引く**」操作だと
# 考えると分かりやすいです。
#
# - **Query (Q)**: 「いま何を知りたいか」を表すベクトル
# - **Key (K)**: 各要素の「見出し・インデックス」を表すベクトル
# - **Value (V)**: 各要素が実際に持っている「中身・情報」
#
# Python の辞書 `d[key] == value` は完全一致で 1 つだけ引きますが、
# attention は **すべての key との類似度で重みづけした value の平均**
# を返す「柔らかい（soft）検索」です。
#
# 類似度には**内積 (dot product)** を使います。ベクトルの向きが近いほど
# 内積は大きくなり、「その key に強く注目する」ことになります。

# %% [markdown]
# ## 1. 数式
#
# 入力を行列で表します（query が $n$ 個、key/value が $m$ 個、
# 次元 $d_k, d_v$）:
#
# - $Q \in \mathbb{R}^{n \times d_k}$
# - $K \in \mathbb{R}^{m \times d_k}$
# - $V \in \mathbb{R}^{m \times d_v}$
#
# scaled dot-product attention は次式で定義されます:
#
# $$
# \mathrm{Attention}(Q, K, V)
# = \underbrace{\mathrm{softmax}\!\left(
#   \frac{Q K^\top}{\sqrt{d_k}}
# \right)}_{\text{attention 重み } A \in \mathbb{R}^{n \times m}} V
# $$
#
# 分解すると 4 ステップです:
#
# 1. **スコア**: $S = Q K^\top \in \mathbb{R}^{n \times m}$
#    （各 query と各 key の内積）
# 2. **スケーリング**: $S / \sqrt{d_k}$
# 3. **正規化**: 行方向に $\mathrm{softmax}$ をかけて重み $A$ を得る
#    （各行の和が 1）
# 4. **加重和**: $A V$ で value を混ぜ合わせる

# %%
import torch
import torch.nn.functional as F

torch.manual_seed(0)

# トイ例: n=3 個の query, m=4 個の key/value, 次元 d_k=d_v=8
n, m, d_k, d_v = 3, 4, 8, 8

Q = torch.randn(n, d_k)
K = torch.randn(m, d_k)
V = torch.randn(m, d_v)

print("Q:", tuple(Q.shape))  # (n, d_k)
print("K:", tuple(K.shape))  # (m, d_k)
print("V:", tuple(V.shape))  # (m, d_v)

# %% [markdown]
# ### ステップ 1: スコア $S = QK^\top$
#
# `Q @ K.T` で全 query × 全 key の内積を一度に計算します。
# 結果 `S[i, j]` は「query $i$ と key $j$ の類似度」です。

# %%
S = Q @ K.T  # (n, d_k) @ (d_k, m) -> (n, m)
print("S:", tuple(S.shape))
print(S)

# %% [markdown]
# ### ステップ 2: なぜ $\sqrt{d_k}$ で割るのか
#
# $Q, K$ の各成分が独立に平均 0・分散 1 とすると、内積
# $S_{ij} = \sum_{l=1}^{d_k} Q_{il} K_{jl}$ は $d_k$ 個の積の和なので、
# その**分散は $d_k$ に比例して大きくなります**（標準偏差 $\approx \sqrt{d_k}$）。
#
# スコアが大きくなりすぎると softmax がほぼ 0/1 の**尖った分布**になり、
# 勾配が消えて学習が進みにくくなります。そこで $\sqrt{d_k}$ で割って
# **分散を約 1 に戻す**のがスケーリングの狙いです。実際に測って確かめます。

# %%
big_d = 512
q = torch.randn(2000, big_d)
k = torch.randn(2000, big_d)
raw = (q * k).sum(dim=1)             # 各行で内積
scaled = raw / big_d ** 0.5          # sqrt(d_k) で割る

print(f"スケーリング前の分散: {raw.var().item():7.1f}  (≈ d_k={big_d})")
print(f"スケーリング後の分散: {scaled.var().item():7.3f}  (≈ 1)")

# %%
S_scaled = S / d_k ** 0.5
print(S_scaled)

# %% [markdown]
# ### ステップ 3: softmax で重みへ
#
# 各 **行** に softmax をかけます（`dim=-1`）。行 $i$ は「query $i$ が
# 各 key にどれだけ注目するか」の確率分布になり、**和は 1** です。
#
# $$
# A_{ij} = \frac{\exp(S_{ij}/\sqrt{d_k})}
#              {\sum_{j'} \exp(S_{ij'}/\sqrt{d_k})}
# $$

# %%
A = F.softmax(S_scaled, dim=-1)  # (n, m)
print("attention 重み A:")
print(A)
print("各行の和:", A.sum(dim=-1))  # すべて 1.0

# %% [markdown]
# ### ステップ 4: value の加重和
#
# 重み $A$ で value を混ぜます。出力 `out[i]` は「query $i$ が注目した
# 分だけ value を集めた」ベクトルです。

# %%
out = A @ V  # (n, m) @ (m, d_v) -> (n, d_v)
print("出力:", tuple(out.shape))  # (n, d_v)

# %% [markdown]
# ## 2. 関数にまとめる
#
# 以降のノートブックで再利用できるよう、1 つの関数にします。
# `mask` は後の causal / padding mask（02 で解説）のために用意します。
# `attn`（重み）も返すと可視化やデバッグに使えます。

# %%
def scaled_dot_product_attention(
    query: torch.Tensor,   # (..., n, d_k)
    key: torch.Tensor,     # (..., m, d_k)
    value: torch.Tensor,   # (..., m, d_v)
    mask: torch.Tensor | None = None,  # (..., n, m) True=遮断
) -> tuple[torch.Tensor, torch.Tensor]:
    """scaled dot-product attention を計算する。

    Returns
    -------
    output : (..., n, d_v)   value の加重和
    attn   : (..., n, m)     attention 重み（各行の和は 1）
    """
    d_k = query.size(-1)
    scores = query @ key.transpose(-2, -1) / d_k ** 0.5
    if mask is not None:
        # マスク位置（True）を -inf にすると softmax 後に 0 になる
        scores = scores.masked_fill(mask, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    output = attn @ value
    return output, attn


out2, attn2 = scaled_dot_product_attention(Q, K, V)
print("手計算との一致:", torch.allclose(out2, out))

# %% [markdown]
# ## 3. attention 重みの可視化
#
# 重み行列 $A$ をヒートマップで見ると、「どの query がどの key に
# 注目したか」が一目で分かります。各行の色の合計（= 確率）が 1 に
# なっている点に注目してください。

# %%
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(4, 3))
im = ax.imshow(attn2.detach(), cmap="viridis", vmin=0, vmax=1)
ax.set_xlabel("key index (attended to)")
ax.set_ylabel("query index (attending)")
ax.set_xticks(range(m))
ax.set_yticks(range(n))
ax.set_title("attention weights A")
fig.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## まとめ
#
# - attention =「query で key を柔らかく検索し、value を加重和する」操作
# - 4 ステップ: **内積 → $\sqrt{d_k}$ スケーリング → softmax → 加重和**
# - $\sqrt{d_k}$ で割るのは、内積の分散が $d_k$ に比例して膨らむのを抑え、
#   softmax を尖らせすぎないため
# - 実装はわずか数行。次章ではこの関数を使って **self-attention** と
#   **cross-attention** の違い、そして **mask** を扱います。
#
# → 次: `02_self_and_cross_attention`
