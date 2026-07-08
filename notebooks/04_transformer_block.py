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
# # 04. Transformer Encoder ブロックを組み立てる
#
# 03 までで multi-head attention が完成しました。本章では、その周りに
# 必要な部品を足して **Transformer Encoder ブロック**を完成させます。
#
# 追加する部品:
#
# 1. **Positional Encoding**: attention は順序を知らないので位置情報を注入
# 2. **残差接続 (residual)** と **Layer Normalization**
# 3. **Position-wise Feed-Forward Network (FFN)**
#
# 最後にこれらを積んだ Encoder にダミー入力を通し、形状と勾配が
# 流れることを確認します。

# %%
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)

# 03 の MultiHeadAttention を再掲（独立実行のため）
def scaled_dot_product_attention(query, key, value, mask=None):
    d_k = query.size(-1)
    scores = query @ key.transpose(-2, -1) / d_k ** 0.5
    if mask is not None:
        scores = scores.masked_fill(mask, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    return attn @ value, attn


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.d_model = d_model
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

    def _split(self, x):
        B, L, _ = x.shape
        return x.view(B, L, self.num_heads, self.d_k).transpose(1, 2)

    def _merge(self, x):
        B, _, L, _ = x.shape
        return x.transpose(1, 2).contiguous().view(B, L, self.d_model)

    def forward(self, query, key_value, mask=None):
        q = self._split(self.w_q(query))
        k = self._split(self.w_k(key_value))
        v = self._split(self.w_v(key_value))
        out, attn = scaled_dot_product_attention(q, k, v, mask=mask)
        return self.w_o(self._merge(out)), attn


# %% [markdown]
# ## 1. Positional Encoding（位置符号）
#
# self-attention は集合演算で、トークンの**順序を区別できません**
# （入力を並べ替えても各トークンの出力は並べ替わるだけ）。そこで各位置
# $pos$・各次元 $i$ に固定の波を足して位置情報を与えます:
#
# $$
# PE_{(pos, 2i)} = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \quad
# PE_{(pos, 2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)
# $$
#
# 波長を次元ごとに変えることで、モデルが相対位置を線形演算で扱えるように
# なります。学習不要（固定）で任意長に外挿できるのが利点です。

# %%
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)          # (max_len, 1)
        i = torch.arange(0, d_model, 2)                   # 偶数インデックス
        div = torch.exp(i * (-torch.log(torch.tensor(10000.0)) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        # 学習しないバッファとして登録（state_dict には入るが勾配なし）
        self.register_buffer("pe", pe.unsqueeze(0))       # (1, max_len, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, d) に先頭 L 個の位置符号を足す
        return x + self.pe[:, : x.size(1)]


# 位置符号そのものを可視化（縦=位置, 横=次元）
import matplotlib.pyplot as plt

pe_demo = PositionalEncoding(d_model=32, max_len=100)
fig, ax = plt.subplots(figsize=(6, 3))
im = ax.imshow(pe_demo.pe[0].numpy(), aspect="auto", cmap="RdBu")
ax.set_xlabel("embedding dimension")
ax.set_ylabel("position")
ax.set_title("sinusoidal positional encoding")
fig.colorbar(im, ax=ax, fraction=0.025)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Feed-Forward Network（FFN）
#
# 各位置に**独立に**適用される 2 層 MLP です（位置間で混ざらない）。
# 中間次元 $d_{\text{ff}}$ は通常 $4 \times d_{\text{model}}$。attention が
# 「位置間の情報混合」、FFN が「各位置での非線形変換」を担います。
#
# $$
# \mathrm{FFN}(x) = \max(0,\, x W_1 + b_1) W_2 + b_2
# $$

# %%
class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# %% [markdown]
# ## 3. 残差接続 + LayerNorm、Pre-LN と Post-LN
#
# 各サブ層（attention / FFN）は**残差接続**で包みます。勾配が深い層でも
# 流れやすくなり、学習が安定します。正規化の位置に 2 流派あります:
#
# - **Post-LN**（原論文）: $\mathrm{LayerNorm}(x + \mathrm{Sublayer}(x))$
# - **Pre-LN**（現代の主流）: $x + \mathrm{Sublayer}(\mathrm{LayerNorm}(x))$
#
# Pre-LN は勾配が素直に流れ、warmup なしでも安定しやすいので、ここでは
# Pre-LN を採用します。

# %%
class EncoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_ff: int,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attn = MultiHeadAttention(d_model, num_heads)
        self.ffn = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # Pre-LN: 正規化してからサブ層に入れ、残差で足し戻す
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, mask=mask)  # self-attention
        x = x + self.dropout(attn_out)

        h = self.norm2(x)
        x = x + self.dropout(self.ffn(h))
        return x


# %% [markdown]
# ## 4. Encoder（ブロックを積む）
#
# 埋め込み → 位置符号 → EncoderBlock を $N$ 段、という構成にまとめます。
# 語彙からの埋め込みも含め、トークン ID 列 `(B, L)` を受け取れる形にします。

# %%
class TransformerEncoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 32,
        num_heads: int = 4,
        d_ff: int = 128,
        num_layers: int = 2,
        max_len: int = 512,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = PositionalEncoding(d_model, max_len)
        self.blocks = nn.ModuleList(
            [
                EncoderBlock(d_model, num_heads, d_ff, dropout)
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(d_model)  # Pre-LN の最終正規化
        self.d_model = d_model

    def forward(
        self, tokens: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        # 埋め込みを sqrt(d_model) 倍するのは原論文の慣習
        x = self.embed(tokens) * self.d_model ** 0.5
        x = self.pos(x)
        for block in self.blocks:
            x = block(x, mask=mask)
        return self.norm(x)


# %% [markdown]
# ## 5. ダミー入力で動作確認
#
# 語彙 50、系列長 7、バッチ 2 のトークン列を通します。出力は
# `(B, L, d_model)` で入力の形状情報を保ちます。

# %%
torch.manual_seed(0)
vocab_size, B, L = 50, 2, 7
tokens = torch.randint(0, vocab_size, (B, L))

encoder = TransformerEncoder(vocab_size, num_layers=2)
y = encoder(tokens)

print("入力トークン:", tuple(tokens.shape))   # (2, 7)
print("エンコード出力:", tuple(y.shape))       # (2, 7, 32)
n_params = sum(p.numel() for p in encoder.parameters())
print(f"総パラメータ数: {n_params:,}")

# %% [markdown]
# ## 6. 勾配が最後まで流れることを確認
#
# 適当な損失を作って `backward` し、埋め込み層まで勾配が届いていれば、
# ブロックが正しく繋がっている証拠です。
#
# 注意: 最終 LayerNorm は各位置の出力を**平均 0・単位分散**に正規化する
# ため、`y.mean()` や `(y**2).mean()` は入力にほぼ依存せず（前者は約 0、
# 後者は約 1）、埋め込みへの勾配が消えてしまいます。LayerNorm は出力の
# **向き**には依存するので、ランダムな目標への MSE を損失にすると、
# 向きの違いを通じて勾配が埋め込みまで流れます。

# %%
target = torch.randn_like(y)
loss = F.mse_loss(y, target)
loss.backward()

grad_norm = encoder.embed.weight.grad.norm().item()
print(f"損失: {loss.item():.4f}")
print(f"埋め込み層の勾配ノルム: {grad_norm:.4f}  (>0 なら接続 OK)")

# %% [markdown]
# ## 7. padding mask を渡す場合
#
# 実運用ではバッチ内の `<pad>` を無視する必要があります。02 と同じ規約で
# `(B, 1, 1, L)` 形の mask を作れば、`(B, h, L, L)` にブロードキャストされ
# ます（ここでは形状が通ることだけ確認）。

# %%
# 各系列の末尾 2 つを pad とみなす例
pad = torch.zeros(B, L, dtype=torch.bool)
pad[:, -2:] = True                       # True = 遮断
mask = pad[:, None, None, :]             # (B, 1, 1, L)
y_masked = encoder(tokens, mask=mask)
print("mask 付き出力:", tuple(y_masked.shape))  # (2, 7, 32)

# %% [markdown]
# ## まとめ
#
# Transformer Encoder ブロック =
#
# ```
# x ─┬─ LayerNorm ─ MultiHeadSelfAttention ─┐(+)─┬─ LayerNorm ─ FFN ─┐(+)→
#    └───────────── 残差 ──────────────────┘    └──── 残差 ─────────┘
# ```
#
# - **positional encoding**: 順序情報を注入（sin/cos の固定波）
# - **残差 + LayerNorm**: 深い層でも学習を安定させる（Pre-LN 採用）
# - **FFN**: 各位置ごとの非線形変換（attention は位置間混合を担当）
# - これを $N$ 段積めば Encoder。**Decoder** は各ブロックに
#   「causal self-attention」＋「Encoder 出力への cross-attention」を
#   足したもので、02・03 の部品でそのまま作れます。
#
# ここまでで attention の心臓部から Transformer ブロックまで一通り
# スクラッチ実装できました。お疲れさまでした！
