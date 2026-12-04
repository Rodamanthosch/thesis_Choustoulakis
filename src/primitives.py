"""
src/primitives.py
=================
Shared building blocks used by all three JiT model variants.
Each piece is taken verbatim from the corresponding notebook cell.

Key differences between models are preserved here via separate helpers:
  - RMSNorm:
      attention/vmamba use  x.float() * rsqrt(...)  then  (norm * weight).to(x.dtype)
      vim uses              x.float() * rsqrt(...)  then  (norm * weight).to(x.dtype)
      → identical result, both versions kept as one class (they are the same)

  - get_2d_sincos_pos_embed:
      attention notebook  → helper named _get_1d_sincos, public fn get_2d_sincos_pos_embed
      vmamba notebook     → helper named _get_1d_sincos_pos_embed_from_grid (same math)
      vim notebook        → helpers get_1d_sincos_pos_embed_from_grid / get_2d_sincos_pos_embed_from_grid
      We expose ALL names so each model file can use the exact same call as its notebook.

  - BottleneckPatchEmbed:
      attention notebook  → 3rd arg named pca_dim
      vim/vmamba notebooks → 3rd arg named bottleneck_dim
      → same class, same code; arg name doesn't affect behaviour.
"""

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ── RMSNorm ───────────────────────────────────────────────────────────────────
# Taken from jit-cifar10 notebook (Cell 7). Identical in all three notebooks.

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        x32 = x.float()
        norm = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight * norm).type_as(x)


# ── Derf (Chen et al., "Stronger Normalization-Free Transformers", CVPR 2026) ──
# Dynamic erf, a point-wise stand-in for a norm layer (paper Eq. 10):
#   Derf(x) = weight * erf(alpha * x + shift) + bias
# alpha, shift: learnable scalars (init 0.5, 0); weight, bias: per channel
# (init 1, 0) — the official Dynamic_erf. Computed in fp32 and cast back, as
# RMSNorm above does (the paper's DiT runs are fp32 throughout).

NORMS = ("rmsnorm", "derf")


class Derf(nn.Module):
    def __init__(self, dim, alpha_init=0.5, shift_init=0.0):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init)
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.shift = nn.Parameter(torch.ones(1) * shift_init)

    def forward(self, x):
        y = torch.erf(self.alpha * x.float() + self.shift)
        return (y * self.weight + self.bias).type_as(x)


def convert_rmsnorm_to_derf(model, alpha_init=0.5):
    """Swap every block's norm1 / norm2 and the head's norm_final for Derf.

    These are the paper's pre-attention (here pre-mixer), pre-FFN and final
    norms; nothing else is touched (SS2D's post-scan LayerNorm, attention q/k
    norms). Like the official convert_rmsnorm_to_derf it runs on the built
    model, and Derf's init draws no random numbers, so every other weight is
    exactly the RMSNorm model's for the same seed. Returns the swap count.
    """
    n = 0
    for module in list(model.modules()):
        for name in ("norm1", "norm2", "norm_final"):
            old = getattr(module, name, None)
            if isinstance(old, RMSNorm):
                setattr(module, name, Derf(old.weight.numel(), alpha_init))
                n += 1
    return n


# ── Jamba's RMSNorm on the SSM parameters (Lieber et al., arXiv 2403.19887) ───
# Jamba stabilises its Mamba layers by normalising the three input-dependent
# SSM parameters right after x_proj's split (transformers' JambaMambaMixer):
#   dt_r <- RMSNorm(dt_r)   (dt_rank wide, BEFORE dt_proj; softplus(+bias) in the scan)
#   B    <- RMSNorm(B)      (d_state wide)
#   C    <- RMSNorm(C)      (d_state wide)
# each a JambaRMSNorm: learnable per-channel weight (init 1), eps 1e-6, the
# statistic in fp32. B and C play K and Q in the scan's attention form
# (y_i = sum_j C_i^T (prod decay) B_j dt_j x_j), so this is QK-norm's analogue.
#   ssm_norm "none" -> off (the baseline, byte-for-byte)
#            "dt"   -> the dt_r norm only (all that is meaningful at d_state 1,
#                      where RMSNorm over one value is just its sign)
#            "bcdt" -> dt_r, B and C (Jamba; needs d_state >= 2)

SSM_NORMS = ("none", "dt", "bcdt")


def ssm_rms_norm(x, weight, dim, eps=1e-6):
    """JambaRMSNorm.forward over `dim` of x; `weight` already broadcastable.

    Jamba: x in fp32, x * rsqrt(mean(x^2) + eps), cast back to x's dtype,
    times weight. The product is cast to x's dtype once more so a bf16 input
    stays bf16 with an fp32 master weight (the CUDA scan needs B, C, dt in
    u's dtype); in fp32 that cast is a no-op and this is Jamba's op exactly.
    The statistic is computed in at least fp32 (Jamba's .to(float32) for
    bf16 / fp16 / fp32) but a float64 input stays float64, so float64
    reference checks are exact instead of silently fp32.
    """
    input_dtype = x.dtype
    xf = x.to(torch.promote_types(input_dtype, torch.float32))
    xf = xf * torch.rsqrt(xf.pow(2).mean(dim, keepdim=True) + eps)
    return (weight * xf.to(input_dtype)).to(input_dtype)


# ── Positional embeddings ─────────────────────────────────────────────────────

# --- Attention notebook (jit-cifar10, Cell 7) ---
def _get_1d_sincos(embed_dim, pos):
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    pos = pos.reshape(-1)
    out = np.einsum("m,d->md", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)

def get_2d_sincos_pos_embed(embed_dim, grid_size):
    """Used by attention (jit-cifar10) and vmamba notebooks."""
    gh = np.arange(grid_size, dtype=np.float32)
    gw = np.arange(grid_size, dtype=np.float32)
    g = np.meshgrid(gw, gh)
    g = np.stack(g, axis=0).reshape([2, 1, grid_size, grid_size])
    emb_h = _get_1d_sincos(embed_dim // 2, g[0])
    emb_w = _get_1d_sincos(embed_dim // 2, g[1])
    return np.concatenate([emb_h, emb_w], axis=1)

# --- VMamba notebook (jit-vmamba-cifar10, Cell 7) — same maths, different names ---
def _get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    assert embed_dim % 2 == 0
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000 ** omega
    pos = pos.reshape(-1)
    out = np.einsum('m,d->md', pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=1)

def _get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    assert embed_dim % 2 == 0
    emb_h = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])
    emb_w = _get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])
    return np.concatenate([emb_h, emb_w], axis=1)

# --- ViM notebook (jit-vim-cifar10, Cell 7) — public versions of same helpers ---
get_1d_sincos_pos_embed_from_grid = _get_1d_sincos_pos_embed_from_grid
get_2d_sincos_pos_embed_from_grid = _get_2d_sincos_pos_embed_from_grid

def get_2d_sincos_pos_embed_vim(embed_dim, grid_size):
    """Used by the ViM notebook (same result as get_2d_sincos_pos_embed)."""
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)
    grid = np.stack(grid, axis=0).reshape([2, 1, grid_size, grid_size])
    return _get_2d_sincos_pos_embed_from_grid(embed_dim, grid)


# ── Shared embedders (identical across all three notebooks) ──────────────────

class TimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=t.device) / half
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
        return emb

    def forward(self, t):
        return self.mlp(self.timestep_embedding(t, self.frequency_embedding_size))


# ── FNO time embedding (MPDiT, Dao & Metaxas, arXiv 2603.26357) ──────────────
# SpectralConv1d and FNOTimestepEmbedder are VERBATIM from the official code,
# github.com/quandao10/MPDiT, models/mpdit.py at commit
# 258ebda7a2e15dc99f3f3948520e3098f348dd9f (== Algorithms 1-2 of the paper's
# appendix), except that FNOTimestepEmbedder.forward wraps their forward
# (_forward_mpdit, unchanged) with autocast OFF: MPDiT trains in fp32, and under
# our bf16 autocast its einsums / linears / Conv1d would otherwise drop to
# bf16. The output is fp32 (the weights' dtype); in fp32 the wrapper is a no-op,
# so the output equals the official class bit for bit
# (tests/test_fno_time_cpu.py check B). Init as in their model: torch.randn
# spectral weights (unscaled), PyTorch-default Conv1d, xavier + zero bias on
# fc0 / fc1 (their _basic_init), and NOT the std-0.02 init the MLP embedder
# gets. t is passed unchanged: ours has t = 1 clean (theirs t = 1 noise), and
# the embedder is learned, so no flip.

TIME_EMBEDS = ("sinusoidal", "fno")
# FNO init: "mpdit" = MPDiT's model init (above), verbatim; "matched" = the same,
# then fc1.weight (bias 0) rescaled once by fno_matched_scale so the mean
# ||t_emb|| equals the sinusoidal embedder's at the same seed.
FNO_INITS = ("mpdit", "matched")


@torch.no_grad()
def fno_matched_scale(fno, ref, n_t=101):
    """s = mean_t ||ref(t)|| / mean_t ||fno(t)||, t = linspace(0, 1, n_t) on fno's
    device, both in fp32 with autocast off. Draws no random numbers."""
    dev = fno.fc0.weight.device
    t = torch.linspace(0, 1, n_t, device=dev)
    with torch.autocast(device_type=dev.type, enabled=False):
        num = ref(t).float().norm(dim=-1).mean()
        den = fno(t).float().norm(dim=-1).mean()
    return (num / den).item()


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, modes):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes

        self.weights_real = nn.Parameter(
            torch.randn(in_channels, out_channels, modes)
        )
        self.weights_imag = nn.Parameter(
            torch.randn(in_channels, out_channels, modes)
        )

    def forward(self, x):
        # Store original dtype and convert to float32 for FFT
        original_dtype = x.dtype
        x_float32 = x.float()

        # Compute FFT in float32
        x_ft = torch.fft.rfft(x_float32, dim=-1)
        x_ft_real = x_ft.real
        x_ft_imag = x_ft.imag

        # Rest of computation in float32
        out_ft_real = torch.zeros(
            x.shape[0], self.out_channels, x.shape[-1]//2 + 1,
            device=x.device, dtype=torch.float32
        )
        out_ft_imag = torch.zeros(
            x.shape[0], self.out_channels, x.shape[-1]//2 + 1,
            device=x.device, dtype=torch.float32
        )

        if self.modes <= x_ft_real.shape[-1]:
            # Complex multiplication
            x_real_modes = x_ft_real[:, :, :self.modes]
            x_imag_modes = x_ft_imag[:, :, :self.modes]

            # Ensure weights are in float32
            weights_real = self.weights_real.float()
            weights_imag = self.weights_imag.float()

            # Complex multiplication: (a + bi)(c + di) = (ac - bd) + (ad + bc)i
            real_result = torch.einsum("bim,iom->bom", x_real_modes, weights_real) - \
                         torch.einsum("bim,iom->bom", x_imag_modes, weights_imag)
            imag_result = torch.einsum("bim,iom->bom", x_real_modes, weights_imag) + \
                         torch.einsum("bim,iom->bom", x_imag_modes, weights_real)

            out_ft_real[:, :, :self.modes] = real_result
            out_ft_imag[:, :, :self.modes] = imag_result

        # Combine and inverse FFT
        out_ft = torch.complex(out_ft_real, out_ft_imag)
        result = torch.fft.irfft(out_ft, n=x.shape[-1], dim=-1)

        # Convert back to original dtype
        return result.to(original_dtype)


class FNOTimestepEmbedder(nn.Module):
    def __init__(self, hidden_size, modes=16, width=32):
        super().__init__()
        self.modes = modes
        self.width = width

        # Lifting layer - project time to higher dimensional space
        self.fc0 = nn.Linear(1, self.width)

        # Fourier layers
        self.conv0 = SpectralConv1d(self.width, self.width, self.modes)
        self.conv1 = SpectralConv1d(self.width, self.width, self.modes)
        self.conv2 = SpectralConv1d(self.width, self.width, self.modes)

        # Local convolutions
        self.w0 = nn.Conv1d(self.width, self.width, 1)
        self.w1 = nn.Conv1d(self.width, self.width, 1)
        self.w2 = nn.Conv1d(self.width, self.width, 1)

        # Projection layer
        self.fc1 = nn.Linear(self.width, hidden_size)

    def forward(self, t):
        # Ours, not MPDiT's: the whole embedder with autocast off, in the
        # weights' dtype (fp32 in training), so the output is fp32 under bf16.
        with torch.autocast(device_type=t.device.type, enabled=False):
            return self._forward_mpdit(t.to(self.fc0.weight.dtype))

    def _forward_mpdit(self, t):
        # MPDiT's FNOTimestepEmbedder.forward, verbatim.
        batch_size = t.shape[0]
        t = t.unsqueeze(-1)  # [batch, 1]

        # Create a temporal grid around each timestep
        grid = torch.linspace(-1, 1, 32, device=t.device).unsqueeze(0).repeat(batch_size, 1)
        # Center grid around timestep value
        grid = grid + t

        # Lift to higher dimension
        x = self.fc0(grid.unsqueeze(-1))  # [batch, grid_size, width]
        x = x.permute(0, 2, 1)  # [batch, width, grid_size]

        # Fourier layers
        x = self.conv0(x) + self.w0(x)
        x = F.gelu(x)

        x = self.conv1(x) + self.w1(x)
        x = F.gelu(x)

        x = self.conv2(x) + self.w2(x)

        # Global average pooling and projection
        x = x.mean(dim=-1)  # [batch, width]
        x = self.fc1(x)
        return x


class LabelEmbedder(nn.Module):
    """
    Reference LabelEmbedder: NO internal dropout. Label dropout happens
    externally in the flow wrapper (matching JiT's denoiser.py).
    """
    def __init__(self, num_classes, hidden_size):
        super().__init__()
        self.embedding_table = nn.Embedding(num_classes + 1, hidden_size)
        self.num_classes = num_classes

    def forward(self, labels):
        return self.embedding_table(labels)


# ── BottleneckPatchEmbed (identical across all three notebooks) ───────────────
# Attention notebook uses arg name `pca_dim`; Mamba notebooks use `bottleneck_dim`.
# The code is identical — we use `bottleneck_dim` as the canonical name here.

class BottleneckPatchEmbed(nn.Module):
    """Two-Conv2d bottleneck patch embed, matching model_jit.py exactly."""
    def __init__(self, img_size, patch_size, in_chans, bottleneck_dim, embed_dim, bias=True):
        super().__init__()
        self.img_size = (img_size, img_size)
        self.patch_size = (patch_size, patch_size)
        self.num_patches = (img_size // patch_size) ** 2
        self.proj1 = nn.Conv2d(in_chans, bottleneck_dim, kernel_size=patch_size,
                                stride=patch_size, bias=False)
        self.proj2 = nn.Conv2d(bottleneck_dim, embed_dim, kernel_size=1, stride=1, bias=bias)

    def forward(self, x):
        x = self.proj2(self.proj1(x))
        return x.flatten(2).transpose(1, 2)   # (B, N, embed_dim)


# ── SwiGLUFFN (identical across all three notebooks) ─────────────────────────

class SwiGLUFFN(nn.Module):
    """
    Matches model_jit.py exactly:
    hidden_dim is passed as mlp_ratio * hidden_size, then internally
    converted to int(hidden_dim * 2/3) for parameter-matched SwiGLU.
    """
    def __init__(self, dim, hidden_dim, drop=0.0, bias=True):
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.w3  = nn.Linear(hidden_dim, dim, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        hidden = F.silu(x1) * x2
        return self.w3(self.ffn_dropout(hidden))


# ── Conv FFNs: ConvGLU (TransNeXt) and GLUMBConv / Mix-FFN (SANA) ────────────
#
# Both add a depthwise 3x3 conv over the H x W token grid inside a GLU. Width
# follows SwiGLUFFN (hidden_dim -> int(hidden_dim * 2/3)), so they are
# param-matched to it up to the conv's 9h + h (ConvGLU) / 18h + 2h (GLUMBConv).
# The activation is SiLU throughout (TransNeXt uses GELU; SANA already SiLU).
# 1x1 convs are written as nn.Linear on (B, N, C): the same maths as SANA's
# Conv2d-1x1, no NCHW round trip, and the same xavier init as SwiGLU's linears.

def _dwconv_tokens(conv, x, H, W):
    """Depthwise conv over the token grid of x: (B, N, C) with N = P + H*W.

    The trailing H*W tokens are the image grid in row-major order (as patchify
    lays them out). The leading P = N - H*W tokens are the in-context prefix,
    which SS2D returns in front of the grid for both layouts. Each prefix token
    is treated as an isolated zero-padded 1x1 image, so only the kernel's
    centre tap reaches it and nothing mixes between prefix and grid.
    """
    B, N, C = x.shape
    P = N - H * W
    assert P >= 0, f"conv FFN got N={N} < H*W={H * W}"
    grid = x[:, P:].transpose(1, 2).reshape(B, C, H, W)
    grid = conv(grid).flatten(2).transpose(1, 2)            # (B, HW, C)
    if P == 0:
        return grid
    k = conv.kernel_size[0] // 2
    extra = x[:, :P] * conv.weight[:, 0, k, k]
    if conv.bias is not None:
        extra = extra + conv.bias
    return torch.cat([extra.to(grid.dtype), grid], dim=1)


class ConvGLUFFN(nn.Module):
    """ConvGLU (TransNeXt, CVPR 2024), GELU -> SiLU.

    Matches DaiShiResearch/TransNeXt classification/transnext.py
    ConvolutionalGLU + DWConv:
        [g, v] = fc1(u);  y = fc2( SiLU(DWConv3x3(g)) * v )
    i.e. SwiGLUFFN with a depthwise conv on the gate half before its SiLU.
    """
    def __init__(self, dim, hidden_dim, drop=0.0, bias=True):
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.fc1 = nn.Linear(dim, 2 * hidden_dim, bias=bias)
        self.dwconv = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=1,
                                padding=1, bias=True, groups=hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, dim, bias=bias)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x, H, W):
        g, v = self.fc1(x).chunk(2, dim=-1)
        hidden = F.silu(_dwconv_tokens(self.dwconv, g, H, W)) * v
        return self.fc2(self.ffn_dropout(hidden))


class GLUMBConvFFN(nn.Module):
    """Mix-FFN / GLUMBConv (SANA, ICLR 2025).

    Matches NVlabs/Sana diffusion/model/nets/basic_modules.py GLUMBConv as
    wired in the Sana blocks (use_bias=(True, True, False), norm=None,
    act=("silu", "silu", None)):
        s = SiLU(inverted_conv(u));  s = DWConv3x3(s)   (all 2h channels)
        [a, g] = s;                  y = point_conv( a * SiLU(g) )   (no bias)
    Width is param-matched to SwiGLUFFN rather than SANA's int(D * mlp_ratio).
    """
    def __init__(self, dim, hidden_dim, drop=0.0):
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.inverted_conv = nn.Linear(dim, 2 * hidden_dim, bias=True)
        self.depth_conv = nn.Conv2d(2 * hidden_dim, 2 * hidden_dim, kernel_size=3,
                                    stride=1, padding=1, bias=True,
                                    groups=2 * hidden_dim)
        self.point_conv = nn.Linear(hidden_dim, dim, bias=False)
        self.ffn_dropout = nn.Dropout(drop)

    def forward(self, x, H, W):
        x = F.silu(self.inverted_conv(x))
        a, g = _dwconv_tokens(self.depth_conv, x, H, W).chunk(2, dim=-1)
        return self.point_conv(self.ffn_dropout(a * F.silu(g)))


# ── modulate + FinalLayer (identical across all three notebooks) ──────────────

def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class FinalLayer(nn.Module):
    def __init__(self, hidden_size, patch_size, out_channels):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True),
        )

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        return self.linear(x)
