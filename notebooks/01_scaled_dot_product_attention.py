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
# ## 0. なぜ attention が必要か
#
# 実装の前に、attention が**どんな入力を受け取り**、**何のために
# 生まれたか**を押さえます。ここが腑に落ちると、後半の Q/K/V が
# 自然に見えてきます。
#
# ### 入力: 「要素の並び」を受け取る
#
# attention（および Transformer）が扱う入力は、**$N$ 個の要素が
# 並んだもの**です。各要素は長さ $d$ の数値ベクトルで表され、入力
# 全体は $(N, d)$ の行列 $X$ になります（1 行が 1 要素）。
#
# - 例: 文章なら「単語 $N$ 個の並び」。各単語を意味を捉えた $d$ 次元
#   ベクトルにしたものが 1 行に対応します（これを**埋め込み**と呼ぶ）。
# - 単語に限らず、時系列の各時刻や、順序を問わない要素の集まりでも、
#   「ベクトルの集合」として表せれば入力にできます。
#
# attention がやることを一言でいうと、**各要素が他の要素を見て、自分の
# ベクトルをより情報の豊かな表現へ更新する**ことです（この代表的な
# 使い方を self-attention と呼び、02 で扱います）。要素どうしが情報を
# やり取りする仕組み、と考えてください。

# %% [markdown]
# ### なぜ「他の要素を見る」のか、以前はどうしていたか
#
# ある要素の意味は単独では決まらず、**周囲の要素との関係**で決まります。
# 同じ単語でも文脈で意味が変わるように、各要素は周りを見て自分の表現を
# 調整したいわけです。
#
# attention 以前、系列を扱う定番は **RNN / LSTM** でした。要素を先頭から
# **1 つずつ順番に**読み、それまでの内容を**1 本の状態ベクトル**に
# 畳み込みながら持ち回る方式です。最後まで読んだ状態を「全体の要約」と
# みなして使います。
#
# この方式には 3 つの弱点がありました。
#
# 1. **情報ボトルネック**: どんなに長い系列でも固定長の 1 ベクトルに
#    詰め込むため、長いほど情報が潰れる。
# 2. **長距離依存が薄れる**: 遠く離れた要素どうしの関係は、多くの
#    ステップを経て状態を伝わるうちに薄れる。
# 3. **逐次処理で遅い**: 前の要素を処理し終えないと次に進めないため、
#    計算を並列化できない。

# %% [markdown]
# ### attention のアイデア: 圧縮せず、全要素を直接参照する
#
# attention の発想はシンプルです。「全体を 1 本のベクトルに要約する」の
# をやめ、**各要素が入力の全要素を直接見に行き、関連するものだけに
# 注目して情報を取り出す**ようにします。
#
# これで先ほどの 3 つの弱点がそのまま解消します。
#
# 1. **ボトルネック解消**: 全要素へ直接アクセスできるので、情報を
#    1 本のベクトルに絞り込む必要がない。
# 2. **距離に依存しない**: どれだけ離れた要素どうしでも、間のステップを
#    経ずに 1 回の参照で直接つながる。
# 3. **並列化できる**: 「どこに注目するか」は全要素ペアの類似度を
#    行列積で一度に計算できる。逐次処理が要らず高速で、Transformer が
#    大規模学習できる土台になった。

# %% [markdown]
# ### Q, K, V:「柔らかい検索」で情報を引く
#
# 「関連する要素に注目して取り出す」操作は、**辞書引き**に例えると
# 分かりやすいです。attention では各要素の役割を 3 つのベクトルに
# 分けて表します。
#
# - **Query (Q)**: いま「何を知りたいか」を表す（検索クエリ）
# - **Key (K)**: 各要素の「見出し・目印」（照合に使う表現）
# - **Value (V)**: 各要素が実際に持つ「中身・情報」（取り出す表現）
#
# Python の辞書 `d[key]` は key が**完全一致**した 1 件だけを返します。
# 一方 attention は、Q と全要素の K の**類似度で重みづけ**し、対応する
# V を**加重平均**して返す「柔らかい（soft）検索」です。
#
# 照合用の K と中身の V を**あえて分ける**のがポイントです。「何を目印に
# 探すか」と「見つけたら何を持ち帰るか」を切り離せるので、同じ中身でも
# 探され方を柔軟に変えられます。
#
# 類似度には**内積 (dot product)** を使います。2 つのベクトルの向きが
# 近いほど内積は大きくなり、「その要素に強く注目する」ことを意味します。

# %% [markdown]
# ## 1. 数式
#
# ここでは最も一般的な形として、**問い合わせる側（query）と参照される
# 側（key/value）を別の集合**として書きます。query が $n$ 個、
# key/value が $m$ 個で、個数が違ってもかまいません（両者が同じ系列
# から来る場合が self-attention で、02 で扱います）。次元は
# $d_k, d_v$:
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
# その**分散は $d_k$ に比例して大きくなります**
# （標準偏差 $\approx \sqrt{d_k}$）。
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
