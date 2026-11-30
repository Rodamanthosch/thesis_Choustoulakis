"""
src/register_attention.py
=========================
Register <-> patch cross-attention, a reusable module that knows nothing about
the Spatial-Mamba mixer (used by src/models/spatial_mamba.py, register_ca_mode).

Directions (the query stream is the one that is updated):

    READ   patches read registers:  Q = X, K = V = R;  X <- ca_read(X, R)
    WRITE  registers read patches:  Q = R, K = V = X;  R <- ca_write(R, X)

One module is ONE direction in ONE block: read and write, and every block,
have their own parameters (nothing is tied or shared).

    q_in = RMSNorm_q(query)            s_in = RMSNorm_s(source)       (dim D)
    q, k, v = W_q q_in, W_k s_in, W_v s_in                            (width A)
    split into H heads of head_dim = A / H
    q, k = RMSNorm(q), RMSNorm(k)      over head_dim (QK-norm, per head)
    o = softmax(q k^T * head_dim^-0.5) v                               (full, unmasked)
    out = query + W_o concat_heads(o)                                  (A -> D)

The additive residual on the query stream is INSIDE forward(): a caller writes
X = ca_read(X, R), never X = X + ca_read(X, R). There is no gate, LayerScale or
adaLN on this branch; it starts as the identity because W_o (weight and bias)
is zero-initialised by the model (zero_output_), after its model-wide init.

The attention core is F.scaled_dot_product_attention: under bf16 autocast its
kernels accumulate the softmax in fp32, and QK-norm bounds the logits
(|q.k| <= head_dim * g_q * g_k with the RMSNorm gains g), so no fp32 upcast of
the logits is needed. Its aten op is the one src/flops_counter.py counts
(generalised to unequal query / key lengths). No attention RoPE: patches keep
their sin-cos position embedding and registers their learned slots.
"""

import torch.nn as nn
import torch.nn.functional as F

from src.primitives import RMSNorm


def validate_ca_shape(width, heads):
    """head_dim for a positive width split evenly over a positive head count."""
    if isinstance(width, bool) or isinstance(heads, bool):
        raise ValueError("register_ca_width / register_ca_heads must be integers")
    if int(width) != width or int(heads) != heads:
        raise ValueError("register_ca_width=%r / register_ca_heads=%r must be integers"
                         % (width, heads))
    width, heads = int(width), int(heads)
    if width <= 0:
        raise ValueError("register_ca_width must be positive, got %d" % width)
    if heads <= 0:
        raise ValueError("register_ca_heads must be positive, got %d" % heads)
    if width % heads:
        raise ValueError("register_ca_width=%d is not divisible by register_ca_heads=%d"
                         % (width, heads))
    return width // heads


def ca_macs(n_query, n_source, dim, width):
    """Analytic MACs of one cross-attention call per sample: Q/K/V/O
    projections 2 (Nq + Ns) D A plus the two attention matmuls 2 Nq Ns A.
    Norms, biases, softmax and other elementwise work excluded."""
    return ca_proj_macs(n_query, n_source, dim, width) + ca_attn_macs(n_query, n_source, width)


def ca_proj_macs(n_query, n_source, dim, width):
    """Q (Nq D A) + K, V (2 Ns D A) + O (Nq A D) = 2 (Nq + Ns) D A."""
    return 2 * (n_query + n_source) * dim * width


def ca_attn_macs(n_query, n_source, width):
    """q k^T (Nq Ns A) + attn v (Nq Ns A), summed over the heads."""
    return 2 * n_query * n_source * width


def ca_norm_elementwise(n_query, n_source, dim, width, heads):
    """Rough elementwise-op estimate of the four RMSNorms and the softmax
    (NOT MACs, not counted by fvcore): ~4 ops per normalised element
    (square, mean, rsqrt-scale, gain) and ~3 per softmax logit."""
    norms = 4 * (n_query * dim + n_source * dim + n_query * width + n_source * width)
    softmax = 3 * heads * n_query * n_source
    return norms + softmax


class RegisterCrossAttention(nn.Module):
    """Pre-norm multi-head cross-attention with QK-norm and an additive
    residual on the query stream. forward(query, source) -> updated query.

    query: (B, Nq, dim), source: (B, Ns, dim); Nq != Ns is fine.
    """
    def __init__(self, dim, width=256, heads=4, qkv_bias=True, eps=1e-6):
        super().__init__()
        self.head_dim = validate_ca_shape(width, heads)
        self.dim, self.width, self.heads = int(dim), int(width), int(heads)
        self.query_norm = RMSNorm(dim, eps=eps)
        self.source_norm = RMSNorm(dim, eps=eps)
        self.q_proj = nn.Linear(dim, self.width, bias=qkv_bias)
        self.k_proj = nn.Linear(dim, self.width, bias=qkv_bias)
        self.v_proj = nn.Linear(dim, self.width, bias=qkv_bias)
        self.q_norm = RMSNorm(self.head_dim, eps=eps)
        self.k_norm = RMSNorm(self.head_dim, eps=eps)
        self.out_proj = nn.Linear(self.width, dim, bias=True)

    def linears(self):
        return (self.q_proj, self.k_proj, self.v_proj, self.out_proj)

    def reset_parameters_(self):
        """The repository's Linear init (xavier_uniform weight, zero bias) on
        Q/K/V/O, then the zero output projection. Norm gains stay 1."""
        for lin in self.linears():
            nn.init.xavier_uniform_(lin.weight)
            if lin.bias is not None:
                nn.init.zeros_(lin.bias)
        self.zero_output_()

    def zero_output_(self):
        nn.init.zeros_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    def _heads(self, t):
        B, L, _ = t.shape
        return t.view(B, L, self.heads, self.head_dim).transpose(1, 2)   # (B, H, L, hd)

    def forward(self, query, source):
        q = self._heads(self.q_proj(self.query_norm(query)))
        s = self.source_norm(source)
        k = self._heads(self.k_proj(s))
        v = self._heads(self.v_proj(s))
        q, k = self.q_norm(q), self.k_norm(k)                            # QK-norm per head
        o = F.scaled_dot_product_attention(q, k, v, scale=self.head_dim ** -0.5)
        o = o.transpose(1, 2).reshape(query.shape[0], query.shape[1], self.width)
        return query + self.out_proj(o)

    def extra_repr(self):
        return "dim=%d, width=%d, heads=%d, head_dim=%d" % (
            self.dim, self.width, self.heads, self.head_dim)
