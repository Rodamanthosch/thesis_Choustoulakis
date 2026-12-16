"""
tests/test_spatial_register_ca_cpu.py
=====================================
CPU-only verification of the register <-> patch cross-attention of
JiT-S2-Spatial-Mamba (src/models/spatial_mamba.py: register_ca_mode,
register_ca_width, register_ca_heads, register_lpu) and of its module
src/register_attention.py.

READ = patches read registers (Q = X, K = V = R; X updated);
WRITE = registers read patches (Q = R, K = V = X; R updated).
  read_scan_write (A): LPU1(X) -> X = ca_read(X, R) -> mixer on X only ->
                       R = ca_write(R, X) [not in the last block] -> LPU2(X) -> FFN
  read_scan       (B): LPU1(X) -> X = ca_read(X, R) -> mixer on [R, X] -> LPU2(X) -> FFN
  write_scan      (C): LPU1(X) -> R = ca_write(R, X) -> mixer on [R, X] -> LPU2(X) -> FFN

Runs WITHOUT a GPU and WITHOUT mamba_ssm (reference selective-scan stub).

Checks:
  A. defaults (register_ca_mode none, register_lpu legacy) are BIT-IDENTICAL to
     the commit before the feature (pinned e7edb3f; REGISTER_CA_REFERENCE=<rev>
     overrides): same state_dict keys and init, strict loading both ways, same
     output with every weight perturbed -- without registers and with the
     existing register configurations (class3 positions, head prefix, lpu
     none / zero / paper, gate on / off, d_state 2).
  B. RegisterCrossAttention == an explicit float64 reference (pre-norms,
     projections, head split, per-head QK RMSNorm, softmax(q k^T hd^-1/2) v,
     out_proj, residual) for unequal query / source lengths both ways and
     several (width, heads); bf16 autocast close to fp32; width / heads
     validation; zero out_proj is the EXACT identity on non-zero inputs (the
     residual is added once); with zero CA outputs a B / C block equals the
     skip-control block and an A block equals a no-register block on X plus an
     FFN-only update of R.
  C. init: every CA out_proj zero after the full model init, Q/K/V xavier
     (non-zero), norm gains 1; the skip control's init == the legacy model's;
     every non-CA weight of A / B / C == the skip control's at the same seed;
     adaLN-Zero, LPU-zero and the zero final layer kept.
  D. dataflow vs an independent, UNOPTIMISED hand-written loop (CA written out
     with explicit matmuls; it also computes the last block's post-write and
     its FFN on R), every weight perturbed (adaLN gates, final layer, LPUs, CA
     out_proj open): [R, X] after every block before the last, X after the
     last block and the image output agree; the last block's R differs (its
     dead updates are omitted). Call order per block from forward hooks:
     cpe1 -> CA -> mixer -> (A: write) -> cpe2 -> mlp, READ called with
     (patches, registers), WRITE with (registers, patches).
  E. registers are created once (y_emb + slot at in_context_start), persist
     block to block, nothing is carried across forward calls, samples are
     independent, and in A the slots reach the output ONLY through ca_read.
  F. scan lengths (spy on selective_scan_fn) on the Tiny-IN layout (8x8,
     depth 12, start 4): A = 64 x 12; B / C / both controls = 64 x 4 + 72 x 8;
     register r scanned right before cell (r, 0). ImageNet layout (16x16, 32
     registers at (r, 0), (r, 8)): 256 / 288, A 256 everywhere.
  G. registers bypass both LPUs under register_lpu skip (exactly unchanged by
     an LPU-only block), patches still get them; legacy changes R.
  H. SASF only ever sees the H x W grid of states, in every mode.
  I. the five Tiny-IN configs build IDENTICAL models through both build_models,
     with the expected params, CA modules per block, head_dim and layout;
     their model signatures are pairwise distinct; build_model's defaults are
     the class defaults (so the canonical signature is the built model's).
  J. gradients. J1 (isolated module): at init out_proj gets a gradient and
     Q/K/V get exactly zero; with out_proj open everything does. J2 (whole
     model): finite at init (the zero head blocks the backbone); with the head,
     the adaLN gates and the CA outputs opened every CA parameter and the slots
     get non-zero finite gradients; A's writes get none while the downstream
     reads are closed. bf16 autocast fwd + bwd, grad checkpointing exact,
     orthogonal mixer options run.
  K. guards, register_lpu skip with lpu none (== legacy on the image), and
     model_signature / check_model_signature.
  L. src/flops_counter.py's SDPA hook (extracted with ast, no fvcore needed):
     self-attention unchanged, cross-attention 2 B H Nq Nk d; the module's
     counted Linear MACs == 2 (Nq + Ns) D A and its attention == 2 Nq Ns A.

Run from the repo root:
    PYTHONPATH=. python tests/test_spatial_register_ca_cpu.py
"""
import ast
import copy
import inspect
import os
import subprocess
import sys
import types
import warnings

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as e:                                    # pragma: no cover
    print(f"SKIP (torch not importable here): {e}")
    sys.exit(0)


# ── stub mamba_ssm with a faithful reference selective scan ──────────────────
def selective_scan_ref(u, delta, A, B, C, D=None, z=None,
                       delta_bias=None, delta_softplus=False,
                       return_last_state=False):
    """u: (b, d, l)  delta: (b, d, l)  A: (d, n)  B, C: (b, g, n, l) grouped.
    Computes in float64 when u is float64, float32 otherwise."""
    ct = torch.float64 if u.dtype == torch.float64 else torch.float32
    b, d, l = u.shape
    delta = delta.to(ct)
    if delta_bias is not None:
        delta = delta + delta_bias[None, :, None].to(ct)
    if delta_softplus:
        delta = F.softplus(delta)
    u = u.to(ct)
    A = A.to(ct)
    g = B.shape[1]
    rep = d // g
    Bf = B.to(ct).repeat_interleave(rep, dim=1)
    Cf = C.to(ct).repeat_interleave(rep, dim=1)
    n = A.shape[1]
    h = u.new_zeros(b, d, n)
    ys = []
    for i in range(l):
        dAi = torch.exp(delta[:, :, i].unsqueeze(-1) * A[None])
        dBu = delta[:, :, i].unsqueeze(-1) * Bf[:, :, :, i] * u[:, :, i].unsqueeze(-1)
        h = dAi * h + dBu
        ys.append((h * Cf[:, :, :, i]).sum(-1))
    y = torch.stack(ys, dim=-1)
    if D is not None:
        y = y + D[None, :, None].to(ct) * u
    return y


if "mamba_ssm" not in sys.modules:
    stub = types.ModuleType("mamba_ssm")
    ops = types.ModuleType("mamba_ssm.ops")
    iface = types.ModuleType("mamba_ssm.ops.selective_scan_interface")
    iface.selective_scan_fn = selective_scan_ref
    iface.selective_scan_ref = selective_scan_ref
    sys.modules["mamba_ssm"] = stub
    sys.modules["mamba_ssm.ops"] = ops
    sys.modules["mamba_ssm.ops.selective_scan_interface"] = iface

import src.models.spatial_mamba as sm                     # noqa: E402  (after the stub)
from src.models.spatial_mamba import (                     # noqa: E402
    JiTSpatialMamba, JiTSpatialBlock, REGISTER_CA_MODES,
)
from src.register_attention import (                       # noqa: E402
    RegisterCrossAttention, validate_ca_shape, ca_macs, ca_proj_macs, ca_attn_macs,
)
from src.utils import (                                    # noqa: E402
    model_signature, check_model_signature, signature_diff,
)

CA_MODES = ("read_scan_write", "read_scan", "write_scan")
COLUMN8 = [[r, 0] for r in range(8)]
# 8x8 grid like Tiny-IN, small width; registers enter at block 1 of 4
KW = dict(input_size=32, patch_size=4, hidden_size=32, depth=4, num_classes=7,
          bottleneck_dim=16, sasf_dilations=(1, 2, 3), gate=False, lpu="zero")
REG = dict(in_context_len=8, in_context_start=1, in_context_positions=COLUMN8)
CA = dict(register_ca_width=16, register_ca_heads=4)
H = W = KW["input_size"] // KW["patch_size"]        # 8
HW = H * W
M = 8
Bsz = 2
torch.manual_seed(0)
x_img = torch.randn(Bsz, 3, KW["input_size"], KW["input_size"])
t_in = torch.rand(Bsz)
y_in = torch.randint(0, KW["num_classes"], (Bsz,))


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def perturb(module, scale=0.05, seed=None):
    if seed is not None:
        torch.manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale * torch.randn_like(p))
    return module


def variant(mode, **extra):
    """Model kwargs of one arm: 'legacy' / 'skip' controls or a CA mode."""
    kw = dict(KW, **REG)
    if mode == "legacy":
        pass
    elif mode == "skip":
        kw["register_lpu"] = "skip"
    else:
        kw.update(CA, register_ca_mode=mode, register_lpu="skip")
    kw.update(extra)
    return kw


def as_f64(m):
    """float64 model; TimestepEmbedder's frequency features are always fp32,
    so it stays fp32 (its output is promoted when added to y_emb)."""
    m.double()
    m.t_embedder.float()
    return m


def build(mode, seed=1, dtype=None, **extra):
    torch.manual_seed(seed)
    m = JiTSpatialMamba(**variant(mode, **extra))
    if dtype == torch.float64:
        return as_f64(m)
    return m.to(dtype) if dtype is not None else m


def ca_modules(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, RegisterCrossAttention)]


def expect_raises(fn, exc=(AssertionError, ValueError), what=""):
    try:
        fn()
    except exc:
        return
    raise AssertionError(f"expected {exc} for {what}")


# ═══ A. defaults == the pre-feature commit, bit for bit ═══════════════════════
REF = os.environ.get("REGISTER_CA_REFERENCE", "e7edb3f")
try:
    head_src = subprocess.run(
        ["git", "show", f"{REF}:src/models/spatial_mamba.py"],
        cwd=REPO_ROOT, capture_output=True, check=True,
    ).stdout.decode("utf-8")
except Exception as e:                                      # pragma: no cover
    head_src = None
    print(f"A  SKIPPED (cannot read {REF}:src/models/spatial_mamba.py: {e})")

if head_src is not None:
    head_mod = types.ModuleType("spatial_mamba_ref")
    exec(compile(head_src, f"<{REF}:src/models/spatial_mamba.py>", "exec"), head_mod.__dict__)
    base = dict(input_size=16, patch_size=4, hidden_size=32, depth=3, num_classes=7,
                bottleneck_dim=16, sasf_dilations=(1, 2, 3))
    cases = [
        {}, dict(gate=False, lpu="zero"), dict(gate=True, lpu="paper"),
        dict(lpu="none", gate=False, in_context_len=3, in_context_start=1,
             in_context_positions=[[0, 3], [3, 3], [3, 0]]),
        dict(lpu="zero", gate=False, in_context_len=3, in_context_start=1,
             in_context_positions=[[0, 3], [3, 3], [3, 0]]),
        dict(lpu="paper", gate=True, in_context_len=2, in_context_start=0),   # head prefix
        dict(lpu="zero", gate=False, in_context_len=4, in_context_start=2,
             in_context_positions=[[r, 0] for r in range(4)]),
        dict(lpu="zero", gate=False, d_state=2, in_context_len=2, in_context_start=1,
             in_context_positions=[[1, 1], [2, 2]]),
    ]
    for extra in cases:
        kw = dict(base, **extra)
        for explicit in (False, True):     # defaults omitted / written out
            kw_new = dict(kw, register_ca_mode="none", register_lpu="legacy") if explicit else kw
            torch.manual_seed(1)
            old = head_mod.JiTSpatialMamba(**kw).eval()
            torch.manual_seed(1)
            new = JiTSpatialMamba(**kw_new).eval()
            so, sn = old.state_dict(), new.state_dict()
            assert list(so) == list(sn), (kw, set(so) ^ set(sn))
            assert all(torch.equal(so[k], sn[k]) for k in so), kw
            perturb(old, 0.02, seed=3)
            new.load_state_dict(old.state_dict(), strict=True)       # legacy ckpt -> new
            back = copy.deepcopy(old)
            back.load_state_dict(new.state_dict(), strict=True)      # new ckpt -> legacy
            with torch.no_grad():
                d = (old(x_img[:, :, :16, :16], t_in, y_in)
                     - new(x_img[:, :, :16, :16], t_in, y_in)).abs().max().item()
            assert d == 0.0, (kw, d)
    # a legacy in-context checkpoint also loads strictly into the skip control
    kw = dict(base, **cases[4])
    old = head_mod.JiTSpatialMamba(**kw)
    JiTSpatialMamba(**kw, register_lpu="skip").load_state_dict(old.state_dict(), strict=True)
    print(f"A  defaults: bit-identical to {REF} (init, strict load both ways, output) "
          f"for {len(cases)} configs x (omitted / explicit defaults); a legacy "
          f"checkpoint loads strictly into the skip control")


# ═══ B. the cross-attention module ════════════════════════════════════════════
def rms_ref(x, weight, eps=1e-6):
    """src.primitives.RMSNorm's arithmetic: statistic in fp32, cast back."""
    x32 = x.float()
    return (weight * (x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + eps))).type_as(x)


def ca_ref(mod, query, source):
    """Explicit cross-attention: no F.scaled_dot_product_attention."""
    Bq, Nq, _ = query.shape
    Ns = source.shape[1]
    Hh, hd = mod.heads, mod.width // mod.heads
    qn = rms_ref(query, mod.query_norm.weight)
    sn = rms_ref(source, mod.source_norm.weight)
    q = qn @ mod.q_proj.weight.T + mod.q_proj.bias
    k = sn @ mod.k_proj.weight.T + mod.k_proj.bias
    v = sn @ mod.v_proj.weight.T + mod.v_proj.bias
    q = q.reshape(Bq, Nq, Hh, hd).permute(0, 2, 1, 3)
    k = k.reshape(Bq, Ns, Hh, hd).permute(0, 2, 1, 3)
    v = v.reshape(Bq, Ns, Hh, hd).permute(0, 2, 1, 3)
    q = rms_ref(q, mod.q_norm.weight)                  # over head_dim, per head
    k = rms_ref(k, mod.k_norm.weight)
    logits = (q @ k.transpose(-1, -2)) * hd ** -0.5    # (B, H, Nq, Ns), unmasked
    o = torch.softmax(logits, dim=-1) @ v
    o = o.permute(0, 2, 1, 3).reshape(Bq, Nq, Hh * hd)
    return query + (o @ mod.out_proj.weight.T + mod.out_proj.bias)


n_b = 0
for (width, heads) in ((16, 1), (16, 4), (24, 3), (32, 8)):
    assert validate_ca_shape(width, heads) == width // heads
    for (Nq, Ns) in ((13, 5), (5, 13), (64, 8), (8, 64)):
        torch.manual_seed(width + heads + Nq)
        mod = RegisterCrossAttention(20, width, heads).double()
        perturb(mod, 0.3)                           # gains != 1, out_proj != 0
        q = torch.randn(3, Nq, 20, dtype=torch.float64)
        s = torch.randn(3, Ns, 20, dtype=torch.float64)
        out, ref = mod(q, s), ca_ref(mod, q, s)
        assert out.shape == q.shape
        d = (out - ref).abs().max().item()
        assert d < 1e-12, (width, heads, Nq, Ns, d)
        n_b += 1
# the QK-norm is over head_dim: scaling one head's projected keys changes nothing
mod = perturb(RegisterCrossAttention(20, 16, 4).double(), 0.3, seed=5)
q = torch.randn(2, 6, 20, dtype=torch.float64)
s = torch.randn(2, 9, 20, dtype=torch.float64)
alt = copy.deepcopy(mod)
with torch.no_grad():
    alt.k_proj.weight[4:8] *= 7.0
    alt.k_proj.bias[4:8] *= 7.0
assert (mod(q, s) - alt(q, s)).abs().max().item() < 1e-6
# bf16 autocast on CPU stays close to fp32 and finite
mod32 = perturb(RegisterCrossAttention(20, 16, 4), 0.3, seed=6)
q32, s32 = torch.randn(2, 64, 20), torch.randn(2, 8, 20)
with torch.autocast("cpu", dtype=torch.bfloat16):
    o_bf = mod32(q32, s32)
o_32 = mod32(q32, s32)
rel = ((o_bf.float() - o_32).norm() / o_32.norm()).item()
assert torch.isfinite(o_bf).all() and rel < 3e-2, rel
# validation
for bad in ((0, 4), (16, 0), (-16, 4), (16, -4), (10, 3), (2.5, 1), (16, True)):
    expect_raises(lambda: validate_ca_shape(*bad), ValueError, f"width/heads {bad}")
    expect_raises(lambda: RegisterCrossAttention(20, *bad), ValueError, f"module {bad}")
# zero out_proj: the EXACT identity on non-zero inputs (residual added once)
for (Nq, Ns) in ((64, 8), (8, 64)):
    mod = RegisterCrossAttention(20, 16, 4)
    mod.reset_parameters_()
    q, s = torch.randn(2, Nq, 20) + 1.0, torch.randn(2, Ns, 20) - 1.0
    assert torch.equal(mod(q, s), q)

# block level: zero CA outputs -> B / C block == skip-control block,
# A block == a no-register block on X, and R gets the FFN update only.
def opened_block(block, seed):
    perturb(block, 0.05, seed=seed)
    for _, m in ca_modules(block):
        m.zero_output_()
    return block


x_blk = torch.randn(Bsz, M + HW, KW["hidden_size"], dtype=torch.float64)
c_blk = torch.randn(Bsz, KW["hidden_size"], dtype=torch.float64)
skip_model = build("skip", dtype=torch.float64)
for mode in CA_MODES:
    model = build(mode, dtype=torch.float64)
    blk = opened_block(model.blocks[1], 7)
    with torch.no_grad():
        out = blk(x_blk, c_blk, H, W)
        if mode == "read_scan_write":
            ref_blk = copy.deepcopy(blk)
            ref_blk.register_path = False           # the legacy body, no registers
            X_ref = ref_blk(x_blk[:, M:], c_blk, H, W)
            sh = blk.adaLN_modulation(c_blk).chunk(6, dim=-1)
            R0 = x_blk[:, :M]
            R_ref = R0 + sh[5].unsqueeze(1) * blk.mlp(
                blk.norm2(R0) * (1 + sh[4].unsqueeze(1)) + sh[3].unsqueeze(1))
            assert torch.equal(out[:, M:], X_ref), mode
            assert (out[:, :M] - R_ref).abs().max().item() < 1e-12, mode
        else:
            ctrl = skip_model.blocks[1]
            missing, unexpected = ctrl.load_state_dict(blk.state_dict(), strict=False)
            assert not missing and all(k.startswith("ca_") for k in unexpected)
            assert torch.equal(out, ctrl(x_blk, c_blk, H, W)), mode
print(f"B  RegisterCrossAttention == explicit float64 reference for {n_b} cases "
      f"(Nq != Ns both ways, 4 width/heads), QK-norm per head, bf16 rel {rel:.1e}, "
      f"validation, zero out_proj = exact identity, zero-CA blocks == no-CA blocks")


# ═══ C. initialisation ════════════════════════════════════════════════════════
legacy0, skip0 = build("legacy"), build("skip")
sl, ss = legacy0.state_dict(), skip0.state_dict()
assert list(sl) == list(ss) and all(torch.equal(sl[k], ss[k]) for k in sl)
for mode in CA_MODES:
    model = build(mode)
    mods = ca_modules(model)
    assert mods, mode
    for name, m in mods:
        assert torch.count_nonzero(m.out_proj.weight) == 0 and torch.count_nonzero(m.out_proj.bias) == 0
        for lin in (m.q_proj, m.k_proj, m.v_proj):
            assert torch.count_nonzero(lin.weight) == lin.weight.numel(), name
            assert torch.count_nonzero(lin.bias) == 0
            bound = (6.0 / (lin.in_features + lin.out_features)) ** 0.5   # xavier_uniform
            assert lin.weight.abs().max().item() <= bound
        for norm in (m.query_norm, m.source_norm, m.q_norm, m.k_norm):
            assert torch.equal(norm.weight, torch.ones_like(norm.weight))
    sd = model.state_dict()
    non_ca = [k for k in sd if ".ca_read." not in k and ".ca_write." not in k]
    assert set(non_ca) == set(ss), mode
    assert all(torch.equal(sd[k], ss[k]) for k in non_ca), mode
    for blk in model.blocks:
        assert torch.count_nonzero(blk.adaLN_modulation[-1].weight) == 0
        assert torch.count_nonzero(blk.cpe1.weight) == 0 and torch.count_nonzero(blk.cpe2.weight) == 0
    assert torch.count_nonzero(model.final_layer.linear.weight) == 0
print("C  init: CA out_proj zero, Q/K/V xavier, gains 1; skip control == legacy init; "
      "non-CA weights == the control's at the same seed; adaLN/LPU/final zeros kept")


# ═══ D. dataflow vs an unoptimised hand-written loop ═════════════════════════
def mod_(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def grid_conv(conv, X):
    B_, N_, C_ = X.shape
    g = X.transpose(1, 2).reshape(B_, C_, H, W)
    g = F.conv2d(g, conv.weight, conv.bias, padding=1, groups=C_)
    return g.flatten(2).transpose(1, 2)


def legacy_tokens_lpu(conv, x):
    """Legacy LPU on [R, X]: grid conv on X, centre tap + bias on R."""
    P = x.shape[1] - HW
    tok = x[:, :P] * conv.weight[:, 0, 1, 1] + conv.bias
    return torch.cat([tok, grid_conv(conv, x[:, P:])], dim=1)


def reference_forward(model, mode, ximg, t, y, dead_write, record):
    """The specified computation, written out block by block, WITHOUT the
    last-block omissions (it runs the last post-write with dead_write and the
    last FFN on R)."""
    c = model.t_embedder(t) + model.y_embedder(y)
    x = model.x_embedder(ximg) + model.pos_embed
    start, depth = model.in_context_start, len(model.blocks)
    for i, blk in enumerate(model.blocks):
        sm_, sc_, gm_, sf_, sf2_, gf_ = blk.adaLN_modulation(c).chunk(6, dim=-1)
        if i == start:
            x = torch.cat([model.y_embedder(y).unsqueeze(1).expand(-1, M, -1)
                           + model.incontext_pos_embed, x], dim=1)
        if i < start:                                        # no registers yet
            x = x + grid_conv(blk.cpe1, x)
            x = x + gm_.unsqueeze(1) * blk.mixer(mod_(blk.norm1(x), sm_, sc_), H, W)
            x = x + grid_conv(blk.cpe2, x)
            x = x + gf_.unsqueeze(1) * blk.mlp(mod_(blk.norm2(x), sf_, sf2_))
        elif mode == "legacy":
            x = x + legacy_tokens_lpu(blk.cpe1, x)
            x = x + gm_.unsqueeze(1) * blk.mixer(mod_(blk.norm1(x), sm_, sc_), H, W)
            x = x + legacy_tokens_lpu(blk.cpe2, x)
            x = x + gf_.unsqueeze(1) * blk.mlp(mod_(blk.norm2(x), sf_, sf2_))
        else:
            R, X = x[:, :M], x[:, M:]
            X = X + grid_conv(blk.cpe1, X)                   # LPU1: patches only
            if mode in ("read_scan_write", "read_scan"):
                X = ca_ref(blk.ca_read, X, R)                # READ
            elif mode == "write_scan":
                R = ca_ref(blk.ca_write, R, X)               # WRITE
            if mode == "read_scan_write":
                X = X + gm_.unsqueeze(1) * blk.mixer(mod_(blk.norm1(X), sm_, sc_), H, W)
                write = blk.ca_write if i < depth - 1 else dead_write
                R = ca_ref(write, R, X)                      # post-write (also the dead one)
            else:
                xx = torch.cat([R, X], dim=1)
                xx = xx + gm_.unsqueeze(1) * blk.mixer(mod_(blk.norm1(xx), sm_, sc_), H, W)
                R, X = xx[:, :M], xx[:, M:]
            X = X + grid_conv(blk.cpe2, X)                   # LPU2: patches only
            x = torch.cat([R, X], dim=1)
            x = x + gf_.unsqueeze(1) * blk.mlp(mod_(blk.norm2(x), sf_, sf2_))   # FFN on R too
        record.append(x)
    x = x[:, M:]
    return model.unpatchify(model.final_layer(x, c))


def block_outputs(model, fn):
    outs, hooks = [], [b.register_forward_hook(lambda m, i, o: outs.append(o))
                       for b in model.blocks]
    try:
        res = fn()
    finally:
        for h in hooks:
            h.remove()
    return res, outs


xd = x_img.double()
for mode in ("legacy", "skip") + CA_MODES:
    model = perturb(build(mode, dtype=torch.float64, lpu="zero"), 0.05, seed=11).eval()
    torch.manual_seed(12)
    dead = perturb(RegisterCrossAttention(KW["hidden_size"], 16, 4).double(), 0.3)
    with torch.no_grad():
        out, got = block_outputs(model, lambda: model(xd, t_in, y_in))
        rec = []
        ref = reference_forward(model, "legacy" if mode == "legacy" else mode,
                                xd, t_in, y_in, dead, rec)
    assert out.abs().max() > 1e-3                            # the head is open
    for i, (a, b) in enumerate(zip(got, rec)):
        if i < len(got) - 1 or mode == "legacy":
            assert (a - b).abs().max().item() < 1e-10, (mode, i, (a - b).abs().max().item())
        else:   # last block: X (the image) equal, R deliberately not updated
            assert (a[:, M:] - b[:, M:]).abs().max().item() < 1e-10, (mode, i)
            assert (a[:, :M] - b[:, :M]).abs().max().item() > 1e-6, (mode, "R omission")
    d = (out - ref).abs().max().item()
    assert d < 1e-10, (mode, d)

# call order and direction from forward hooks
def call_log(model, fn):
    log, hooks = [], []
    for i, blk in enumerate(model.blocks):
        for name in ("cpe1", "ca_read", "mixer", "ca_write", "cpe2", "mlp"):
            if hasattr(blk, name):
                hooks.append(getattr(blk, name).register_forward_hook(
                    lambda m, inp, o, i=i, name=name: log.append(
                        (i, name, tuple(tuple(t.shape) for t in inp if torch.is_tensor(t))))))
    try:
        fn()
    finally:
        for h in hooks:
            h.remove()
    return log


D_ = KW["hidden_size"]
for mode in ("skip",) + CA_MODES:
    model = build(mode).eval()
    with torch.no_grad():
        log = call_log(model, lambda: model(x_img, t_in, y_in))
    for i in range(KW["depth"]):
        entries = [e for e in log if e[0] == i]
        names = [e[1] for e in entries]
        shapes = {e[1]: e[2] for e in entries}
        last = i == KW["depth"] - 1
        if i < REG["in_context_start"]:
            assert names == ["cpe1", "mixer", "cpe2", "mlp"], (mode, i, names)
            assert shapes["mixer"][0] == (Bsz, HW, D_) and shapes["mlp"][0] == (Bsz, HW, D_)
            continue
        pre = {"read_scan_write": ["ca_read"], "read_scan": ["ca_read"],
               "write_scan": ["ca_write"], "skip": []}[mode]
        post = ["ca_write"] if mode == "read_scan_write" and not last else []
        assert names == ["cpe1"] + pre + ["mixer"] + post + ["cpe2", "mlp"], (mode, i, names)
        assert shapes["cpe1"][0] == (Bsz, D_, H, W) and shapes["cpe2"][0] == (Bsz, D_, H, W)
        if "ca_read" in shapes:     # READ: query = patches, source = registers
            assert shapes["ca_read"] == ((Bsz, HW, D_), (Bsz, M, D_)), shapes["ca_read"]
        if "ca_write" in shapes:    # WRITE: query = registers, source = patches
            assert shapes["ca_write"] == ((Bsz, M, D_), (Bsz, HW, D_)), shapes["ca_write"]
        L_mix = HW if mode == "read_scan_write" else M + HW
        assert shapes["mixer"][0] == (Bsz, L_mix, D_), (mode, i, shapes["mixer"])
        assert shapes["mlp"][0] == (Bsz, HW if last else M + HW, D_), (mode, i)
    if mode == "read_scan_write":
        assert not hasattr(model.blocks[-1], "ca_write")
print("D  [R, X] after every block (X and the image after the last) == the unoptimised "
      "hand-written loop for legacy / skip / A / B / C (|diff| < 1e-10); last-block R "
      "omission confirmed; call order cpe1 -> CA -> mixer -> (write) -> cpe2 -> mlp; "
      "READ (patches <- registers), WRITE (registers <- patches)")


# ═══ E. register lifecycle ════════════════════════════════════════════════════
def block_io(model, fn):
    ins, outs, hooks = [], [], []

    def rec(m, i, o):          # returns None: a hook's return value would replace o
        ins.append(i[0])
        outs.append(o)
    for b in model.blocks:
        hooks.append(b.register_forward_hook(rec))
    try:
        res = fn()
    finally:
        for h in hooks:
            h.remove()
    return res, ins, outs


for mode in CA_MODES:
    model = perturb(build(mode, dtype=torch.float64), 0.05, seed=21).eval()
    with torch.no_grad():
        out1, ins, outs = block_io(model, lambda: model(xd, t_in, y_in))
        st = REG["in_context_start"]
        R0 = model.y_embedder(y_in).unsqueeze(1) + model.incontext_pos_embed
        assert all(t.shape[1] == HW for t in ins[:st])
        assert torch.equal(ins[st][:, :M], R0)               # created once, here
        for i in range(st, len(ins) - 1):                    # persisted, not recreated
            assert torch.equal(ins[i + 1], outs[i])
        # nothing carried across calls
        y2 = (y_in + 1) % KW["num_classes"]
        model(xd, t_in, y2)
        assert torch.equal(model(xd, t_in, y_in), out1)
        # samples independent: change sample 1 only (same batch shape, so the
        # fp32 norm / time-embedding arithmetic is laid out identically)
        x_b, t_b, y_b = xd.clone(), t_in.clone(), y_in.clone()
        x_b[1] = torch.randn_like(x_b[1])
        t_b[1], y_b[1] = 0.123, (y_b[1] + 3) % KW["num_classes"]
        other = model(x_b, t_b, y_b)
        assert torch.equal(other[0], out1[0]), mode
        assert not torch.equal(other[1], out1[1])

# A: the slots reach the image only through the reads
model = perturb(build("read_scan_write", dtype=torch.float64), 0.05, seed=22)
model(xd, t_in, y_in).pow(2).mean().backward()
g_open = model.incontext_pos_embed.grad.abs().max().item()
model.zero_grad()
for blk in model.blocks:
    if hasattr(blk, "ca_read"):
        blk.ca_read.zero_output_()
model(xd, t_in, y_in).pow(2).mean().backward()
assert g_open > 1e-8 and model.incontext_pos_embed.grad.abs().max().item() == 0.0
print("E  registers: y_emb + slot created once at in_context_start, persisted block to "
      "block, nothing carried across calls, samples independent; in A the slots reach "
      "the image only through ca_read (closed reads -> exactly zero slot gradient)")


# ═══ F. scan lengths and insertion order ═════════════════════════════════════
def scan_lengths(model, *args):
    seen, orig = [], sm.selective_scan_fn

    def spy(u, *a, **k):
        seen.append(u.shape[-1])
        return orig(u, *a, **k)
    sm.selective_scan_fn = spy
    try:
        with torch.no_grad():
            model(*args)
    finally:
        sm.selective_scan_fn = orig
    return seen


tiny = dict(input_size=64, patch_size=8, hidden_size=16, depth=12, num_classes=5,
            bottleneck_dim=8, sasf_dilations=(1, 2, 3), gate=False, lpu="zero",
            in_context_len=8, in_context_start=4, in_context_positions=COLUMN8)
xt = torch.randn(1, 3, 64, 64)
tt, yt = torch.rand(1), torch.randint(0, 5, (1,))
expected_order = []
for r in range(8):
    expected_order += [r] + [8 + 8 * r + col for col in range(8)]
for mode in ("legacy", "skip") + CA_MODES:
    extra = {} if mode == "legacy" else dict(register_lpu="skip")
    if mode in CA_MODES:
        extra.update(register_ca_mode=mode, register_ca_width=8, register_ca_heads=2)
    torch.manual_seed(0)
    model = JiTSpatialMamba(**tiny, **extra).eval()
    lens = scan_lengths(model, xt, tt, yt)
    if mode == "read_scan_write":
        assert lens == [64] * 12, lens
        assert all(b.mixer.in_context_positions == () for b in model.blocks)
        assert model.in_context_positions == tuple((r, 0) for r in range(8))   # metadata only
    else:
        assert lens == [64] * 4 + [72] * 8, (mode, lens)
        for b in model.blocks:
            assert b.mixer.in_context_positions == tuple(8 * r for r in range(8))
            order, _ = b.mixer._scan_order(64, "cpu")
            assert order.tolist() == expected_order
    n_read = sum(hasattr(b, "ca_read") for b in model.blocks)
    n_write = sum(hasattr(b, "ca_write") for b in model.blocks)
    assert (n_read, n_write) == {"legacy": (0, 0), "skip": (0, 0), "read_scan_write": (8, 7),
                                 "read_scan": (8, 0), "write_scan": (0, 8)}[mode], mode
    assert all(not b.register_path for b in model.blocks[:4])

# ImageNet layout: 16x16 grid, 32 registers before (r, 0) and (r, 8)
pos32 = [[r, c] for r in range(16) for c in (0, 8)]
inet = dict(input_size=256, patch_size=16, hidden_size=16, depth=3, num_classes=5,
            bottleneck_dim=8, sasf_dilations=(1, 3, 5), gate=False, lpu="zero",
            in_context_len=32, in_context_start=1, in_context_positions=pos32,
            register_lpu="skip", register_ca_width=8, register_ca_heads=2)
xi = torch.randn(1, 3, 256, 256)
exp32 = []
for r in range(16):
    for half in (0, 1):
        exp32 += [2 * r + half] + [32 + 16 * r + 8 * half + col for col in range(8)]
for mode, want in (("read_scan", [256, 288, 288]), ("write_scan", [256, 288, 288]),
                   ("read_scan_write", [256, 256, 256])):
    torch.manual_seed(0)
    model = perturb(JiTSpatialMamba(**inet, register_ca_mode=mode), 0.02, seed=3).eval()
    lens = scan_lengths(model, xi, tt, yt)
    assert lens == want, (mode, lens)
    if mode != "read_scan_write":
        order, _ = model.blocks[1].mixer._scan_order(256, "cpu")
        assert order.tolist() == exp32
    with torch.no_grad():
        assert torch.isfinite(model(xi, tt, yt)).all()
print("F  scan lengths: A 64 x 12 (positions = metadata only), B / C / controls 64 x 4 + "
      "72 x 8, register r right before cell (r, 0); A 8 reads / 7 writes, B 8 reads, "
      "C 8 writes; ImageNet 16x16 with 32 registers at (r,0),(r,8): 256 / 288")


# ═══ G. registers bypass both LPUs ════════════════════════════════════════════
xg = torch.randn(Bsz, M + HW, KW["hidden_size"], dtype=torch.float64)
cg = torch.randn(Bsz, KW["hidden_size"], dtype=torch.float64)
for mode in ("legacy", "skip") + CA_MODES:
    model = build(mode, dtype=torch.float64, lpu="paper")   # non-zero LPUs, adaLN zero
    blk = model.blocks[1]
    with torch.no_grad():
        out = blk(xg, cg, H, W)        # gates 0, CA out 0: only the LPUs act
    dX = (out[:, M:] - xg[:, M:]).abs().max().item()
    assert dX > 1e-3, (mode, dX)       # patches get both LPUs
    if mode == "legacy":
        assert (out[:, :M] - xg[:, :M]).abs().max().item() > 1e-3
    else:
        assert torch.equal(out[:, :M], xg[:, :M]), mode
        X_ref = xg[:, M:] + grid_conv(blk.cpe1, xg[:, M:])
        X_ref = X_ref + grid_conv(blk.cpe2, X_ref)
        assert (out[:, M:] - X_ref).abs().max().item() < 1e-12
print("G  register_lpu skip: an LPU-only block leaves R exactly unchanged and applies "
      "both LPUs to X; legacy changes R (centre tap)")


# ═══ H. SASF only on the grid ═════════════════════════════════════════════════
for mode in ("legacy", "skip") + CA_MODES:
    model = perturb(build(mode), 0.05, seed=31).eval()
    shapes, hooks = [], [b.mixer.state_fusion.register_forward_hook(
        lambda m, i, o: shapes.append(tuple(i[0].shape))) for b in model.blocks]
    with torch.no_grad():
        model(x_img, t_in, y_in)
    for h_ in hooks:
        h_.remove()
    d_inner = model.blocks[0].mixer.d_inner
    assert shapes == [(Bsz, d_inner, H, W)] * KW["depth"], (mode, shapes)
print("H  SASF input is (B, d_inner, H, W) in every block of every mode: grid states only")


# ═══ I. configs: train == eval build_model, params, layout, signatures ═══════
def load_build_model(rel):
    src = open(os.path.join(REPO_ROOT, rel), encoding="utf-8").read()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "build_model")
    ns = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), rel, "exec"), ns)
    return ns["build_model"], fn


try:
    import yaml
except ImportError:                                         # pragma: no cover
    yaml = None
    print("I  SKIPPED (pyyaml missing)")

CONFIGS = {
    "read_scan_write": ("jit-s2-spatial-nogate-ca-read-scan-write-m8.yaml", 35_618_148, (8, 7)),
    "read_scan_write_w128": ("jit-s2-spatial-nogate-ca-read-scan-write-m8-w128.yaml", 32_662_308, (8, 7)),
    "read_scan": ("jit-s2-spatial-nogate-ca-read-scan-m8.yaml", 32_851_300, (8, 0)),
    "read_scan_w128": ("jit-s2-spatial-nogate-ca-read-scan-m8-w128.yaml", 31_274_852, (8, 0)),
    "write_scan": ("jit-s2-spatial-nogate-ca-write-scan-m8.yaml", 32_851_300, (0, 8)),
    "write_scan_w128": ("jit-s2-spatial-nogate-ca-write-scan-m8-w128.yaml", 31_274_852, (0, 8)),
    "skip": ("jit-s2-spatial-nogate-incontext-m8-lpuskip.yaml", 29_689_188, (0, 0)),
    "legacy": ("jit-s2-spatial-nogate-incontext-m8-lpulegacy.yaml", 29_689_188, (0, 0)),
}
if yaml is not None:
    bm_train, fn_train = load_build_model("scripts/run_experiment.py")
    bm_eval, fn_eval = load_build_model("scripts/evaluate.py")
    sigs = {}
    for key, (fname, want_params, (want_r, want_w)) in CONFIGS.items():
        mode = key.removesuffix("_w128")
        width = 128 if key.endswith("_w128") else 256
        cfg = yaml.safe_load(open(os.path.join(REPO_ROOT, "configs/tiny_imagenet", fname),
                                  encoding="utf-8"))
        m = cfg["model"]
        assert m["in_context_len"] == 8 and m["in_context_start"] == 4
        assert m["in_context_content"] == "class" and m["in_context_positions"] == COLUMN8
        assert m["ffn"] == "swiglu" and m["gate"] is False and m["lpu"] == "zero"
        assert m["d_state"] == 1 and m["expand"] == 1 and m["sasf_dilations"] == [1, 2, 3]
        assert (m["input_size"], m["patch_size"], m["hidden_size"], m["depth"],
                m["bottleneck_dim"], m["num_classes"]) == (64, 8, 384, 12, 128, 200)
        assert m.get("register_lpu", "legacy") == ("legacy" if mode == "legacy" else "skip")
        assert m.get("register_ca_mode", "none") == (mode if mode in CA_MODES else "none")
        if mode in CA_MODES:
            assert m["register_ca_width"] == width and m["register_ca_heads"] == 4
        t_ = cfg["training"]
        assert (t_["epochs"], t_["batch_size"], t_["blr"], t_["ema_decay1"], t_["ema_decay2"]) \
            == (100, 128, 5e-5, 0.9999, 0.9996)
        assert cfg["sampling"] == {"method": "heun", "steps": 50}
        assert cfg["cfg"]["cfg_scale"] == 2.5 and cfg["cfg"]["cfg_interval"] == [0.1, 1.0]
        torch.manual_seed(0)
        a = bm_train(cfg)
        torch.manual_seed(0)
        b = bm_eval(cfg)
        sa, sb = a.state_dict(), b.state_dict()
        assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa), fname
        assert n_params(a) == want_params, (fname, n_params(a))
        n_r = sum(hasattr(blk, "ca_read") for blk in a.blocks)
        n_w = sum(hasattr(blk, "ca_write") for blk in a.blocks)
        assert (n_r, n_w) == (want_r, want_w), (fname, n_r, n_w)
        for _, cm in ca_modules(a):
            assert cm.head_dim == width // 4 and cm.width == width and cm.heads == 4
        assert a.register_ca_mode == (mode if mode in CA_MODES else "none")
        sigs[key] = model_signature(cfg)
        assert cfg["checkpoint"]["output_dir"].endswith(cfg["experiment"]["name"])
        del a, b
    names = list(sigs)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            assert signature_diff(sigs[names[i]], sigs[names[j]]), (names[i], names[j])

    # build_model's m.get defaults are the class defaults (the signature's)
    def get_defaults(fn, arch):
        branch = next(n for n in ast.walk(fn) if isinstance(n, ast.If)
                      and isinstance(n.test, ast.Compare)
                      and getattr(n.test.comparators[0], "value", None) == arch)
        call = next(n for n in ast.walk(branch.body[-1]) if isinstance(n, ast.Call))
        out = {}
        for kw in call.keywords:
            for n in ast.walk(kw.value):
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr == "get" and len(n.args) == 2):
                    out[kw.arg] = ast.literal_eval(n.args[1])
        return out

    from src.utils import _canonical
    from src.models.spatial_global import JiTSpatialGlobal
    for arch, cls in (("spatial_mamba", JiTSpatialMamba), ("spatial_global", JiTSpatialGlobal)):
        params = inspect.signature(cls.__init__).parameters
        for fn in (fn_train, fn_eval):
            got = get_defaults(fn, arch)
            assert "register_ca_mode" in got and "register_lpu" in got, arch
            for k, v in got.items():
                assert _canonical(v) == _canonical(params[k].default), (arch, k, v, params[k].default)
    print("I  8 Tiny-IN configs: train == eval build_model, params A 35,618,148 / A w128 "
          "32,662,308 / B, C 32,851,300 / B, C w128 31,274,852 / controls 29,689,188, "
          "CA modules A (8,7) / B (8,0) / C (0,8) at both widths, head_dim 64 (w128: 32), "
          "recipe kept; signatures pairwise distinct; build_model defaults == class defaults")


# ═══ J. gradients ═════════════════════════════════════════════════════════════
# J1: the isolated module
mod = RegisterCrossAttention(20, 16, 4).double()
mod.reset_parameters_()
q = torch.randn(2, 10, 20, dtype=torch.float64, requires_grad=True)
s = torch.randn(2, 4, 20, dtype=torch.float64, requires_grad=True)
(mod(q, s) * torch.randn(2, 10, 20, dtype=torch.float64)).sum().backward()
assert mod.out_proj.weight.grad.abs().max() > 0 and mod.out_proj.bias.grad.abs().max() > 0
for lin in (mod.q_proj, mod.k_proj, mod.v_proj):
    assert lin.weight.grad.abs().max().item() == 0.0       # expected at zero out_proj
assert s.grad.abs().max().item() == 0.0
mod.zero_grad()
perturb(mod, 0.2, seed=41)
q.grad = s.grad = None
(mod(q, s) * torch.randn(2, 10, 20, dtype=torch.float64)).sum().backward()
for p_name, p in mod.named_parameters():
    assert p.grad is not None and p.grad.abs().max() > 0, p_name
assert s.grad.abs().max() > 0

# J2: the whole model
for mode in CA_MODES:
    model = build(mode, dtype=torch.float64)
    model(xd, t_in, y_in).pow(2).mean().backward()       # zero head: backbone blocked
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.zero_grad()
    # open the head and the adaLN gates, keep the CA outputs closed
    with torch.no_grad():
        torch.manual_seed(42)
        for lin in [model.final_layer.linear, model.final_layer.adaLN_modulation[-1]] + \
                [b.adaLN_modulation[-1] for b in model.blocks]:
            lin.weight.add_(0.05 * torch.randn_like(lin.weight))
            lin.bias.add_(0.05 * torch.randn_like(lin.bias))
    model(xd, t_in, y_in).pow(2).mean().backward()
    for name, cm in ca_modules(model):
        g = cm.out_proj.weight.grad.abs().max().item()
        if mode == "read_scan_write" and "ca_write" in name:
            assert g == 0.0, (name, g)       # its only path is the (closed) next read
        else:
            assert g > 0, (mode, name)
    model.zero_grad()
    # open the CA outputs too: every CA parameter and the slots get gradients
    for _, cm in ca_modules(model):
        with torch.no_grad():
            cm.out_proj.weight.add_(0.05 * torch.randn_like(cm.out_proj.weight))
    model(xd, t_in, y_in).pow(2).mean().backward()
    for name, p in model.named_parameters():
        if ".ca_" in name or name == "incontext_pos_embed":
            assert p.grad is not None and torch.isfinite(p.grad).all(), name
            assert p.grad.abs().max() > 0, (mode, name)

# bf16 autocast fwd + bwd, grad checkpointing, orthogonal mixer options
for mode in CA_MODES:
    model = perturb(build(mode), 0.05, seed=51)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = model(x_img, t_in, y_in).float().pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss) and all(
        p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    plain = perturb(build(mode, dtype=torch.float64), 0.05, seed=52)
    ckpt = copy.deepcopy(plain)
    for b in ckpt.blocks:
        b.grad_checkpoint = True
    for mdl in (plain, ckpt):
        mdl(xd, t_in, y_in).pow(2).mean().backward()
    assert torch.equal(plain(xd, t_in, y_in), ckpt(xd, t_in, y_in))
    for (n1, p1), (_, p2) in zip(plain.named_parameters(), ckpt.named_parameters()):
        assert (p1.grad is None) == (p2.grad is None), n1
        assert p1.grad is None or torch.equal(p1.grad, p2.grad), n1
for mode in ("read_scan_write", "read_scan"):
    for extra in (dict(gate=True), dict(d_state=2), dict(feature_rope="1d"),
                  dict(ssm_norm="dt"), dict(lpu="none")):
        model = perturb(build(mode, **extra), 0.05, seed=53)
        loss = model(x_img, t_in, y_in).pow(2).mean()
        loss.backward()
        assert torch.isfinite(loss), (mode, extra)
print("J  J1 module: out_proj gets a gradient, Q/K/V exactly zero at init, all non-zero "
      "once out_proj is open; J2 model: finite at init, CA out_proj grads once the head + "
      "gates open (A's writes: zero until the reads open), every CA parameter and the "
      "slots once the CA outputs open; bf16 fwd+bwd finite; grad checkpointing "
      "bit-identical; gate / d_state 2 / feature_rope / ssm_norm / lpu none run")


# ═══ K. guards, skip + lpu none, signatures ══════════════════════════════════
bad_cases = [
    dict(register_ca_mode="bogus", register_lpu="skip"),
    dict(register_lpu="bogus"),
    dict(register_ca_mode="read_scan", register_lpu="legacy"),
    dict(register_ca_mode="read_scan", register_lpu="skip", ffn="convglu"),
    dict(register_lpu="skip", ffn="glumbconv"),
    dict(register_ca_mode="write_scan", register_lpu="skip", norm="derf"),
    dict(register_ca_mode="read_scan", register_lpu="skip", register_ca_width=10,
         register_ca_heads=3),
    dict(register_ca_mode="read_scan", register_lpu="skip", register_ca_width=0),
    dict(register_ca_mode="read_scan", register_lpu="skip", register_ca_heads=0),
    dict(register_ca_mode="read_scan_write", register_lpu="skip", in_context_start=4),
    dict(register_ca_mode="read_scan", register_lpu="skip", in_context_content="time_class"),
    dict(register_ca_mode="read_scan", register_lpu="skip", dwconv_can=True),
]
for extra in bad_cases:
    expect_raises(lambda: JiTSpatialMamba(**{**KW, **REG, **extra}), what=str(extra))
for extra in (dict(register_ca_mode="read_scan", register_lpu="skip"), dict(register_lpu="skip")):
    expect_raises(lambda: JiTSpatialMamba(**dict(KW, **extra)), what=f"no registers {extra}")
expect_raises(lambda: JiTSpatialMamba(**dict(KW, aux_tokens="swap", aux_tokens_start=1,
                                              register_ca_mode="read_scan", register_lpu="skip")),
              what="aux tokens")
from src.models.spatial_global import JiTSpatialGlobal   # noqa: E402
gkw = dict(input_size=16, patch_size=4, hidden_size=32, depth=3, num_classes=7,
           bottleneck_dim=16, sasf_dilations=(1, 2, 3), gate=False, global_len=2, global_start=1)
for extra in (dict(register_ca_mode="read_scan"), dict(register_lpu="skip")):
    expect_raises(lambda: JiTSpatialGlobal(**gkw, **extra), what=f"spatial_global {extra}")
JiTSpatialGlobal(**gkw, register_ca_mode="none", register_lpu="legacy")
# register_lpu skip with lpu none: allowed, and the image equals legacy's
leg = perturb(build("legacy", dtype=torch.float64, lpu="none"), 0.05, seed=61).eval()
skp = build("skip", dtype=torch.float64, lpu="none").eval()
skp.load_state_dict(leg.state_dict(), strict=True)
with torch.no_grad():
    d = (leg(xd, t_in, y_in) - skp(xd, t_in, y_in)).abs().max().item()
assert d < 1e-12, d

# signatures
if yaml is not None:
    cfg = yaml.safe_load(open(os.path.join(REPO_ROOT, "configs/tiny_imagenet",
                                           CONFIGS["read_scan"][0]), encoding="utf-8"))
    base_cfg = yaml.safe_load(open(os.path.join(
        REPO_ROOT, "configs/tiny_imagenet/jit-s2-spatial-nogate.yaml"), encoding="utf-8"))
    explicit = copy.deepcopy(base_cfg)
    explicit["model"].update(register_ca_mode="none", register_lpu="legacy",
                             register_ca_width=256, register_ca_heads=4,
                             grad_checkpoint=True, mlp_ratio=4)
    assert model_signature(explicit) == model_signature(base_cfg)
    sig = model_signature(cfg)
    assert sig["register_ca_mode"] == "read_scan" and sig["in_context_positions"] == COLUMN8
    assert check_model_signature({"model_signature": sig}, cfg) is True
    assert check_model_signature({}, cfg) is None
    other = copy.deepcopy(cfg)
    other["model"]["register_ca_heads"] = 8
    try:
        check_model_signature({"model_signature": sig}, other)
        raise AssertionError("signature mismatch not refused")
    except ValueError as e:
        assert "register_ca_heads" in str(e)
    assert check_model_signature({"model_signature": sig}, other, allow_mismatch=True) is False
    # save_checkpoint / load_checkpoint round trip carries signature + run config
    import tempfile
    from src.utils import save_checkpoint, load_checkpoint

    class _Den(nn.Module):
        def __init__(self, net):
            super().__init__()
            self.net, self.ema_params1, self.ema_params2 = net, None, None
    small = copy.deepcopy(cfg)
    small["model"].update(hidden_size=32, depth=5, register_ca_width=16, bottleneck_dim=8)
    den = _Den(JiTSpatialMamba(**{k: v for k, v in small["model"].items()
                                  if k in inspect.signature(JiTSpatialMamba.__init__).parameters}))
    opt = torch.optim.SGD(den.net.parameters(), lr=0.1)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "ckpt.pt")
        save_checkpoint(path, 1, 1, den, opt, [1.0], 1.0,
                        model_signature=model_signature(small), run_config=small)
        payload = load_checkpoint(path, den, optimizer=opt)
        assert payload["run_config"] == small
        assert check_model_signature(payload, small) is True
        try:
            check_model_signature(payload, other)
            raise AssertionError("checkpoint of another architecture accepted")
        except ValueError:
            pass
    moved = copy.deepcopy(cfg)
    moved["model"]["in_context_positions"] = [[r, 1] for r in range(8)]
    assert signature_diff(model_signature(moved), sig) == {
        "in_context_positions": ([[r, 1] for r in range(8)], COLUMN8)}
print(f"K  guards ({len(bad_cases) + 5} rejected combinations); skip + lpu none allowed and "
      f"== legacy on the image (|diff| {d:.1e}); signatures canonical (omitted == explicit "
      f"defaults), mismatches refused, legacy checkpoints (no signature) tolerated")


# ═══ L. FLOPs: SDPA hook and the module's analytic MACs ═══════════════════════
fc_src = open(os.path.join(REPO_ROOT, "src/flops_counter.py"), encoding="utf-8").read()
fc_fn = next(n for n in ast.parse(fc_src).body
             if isinstance(n, ast.FunctionDef) and n.name == "_sdpa_flop_jit")
fc_ns = {"warnings": warnings}
exec(compile(ast.Module(body=[fc_fn], type_ignores=[]), "flops_counter", "exec"), fc_ns)
sdpa_hook = fc_ns["_sdpa_flop_jit"]


class _Val:
    def __init__(self, shape):
        self.shape = shape

    def type(self):
        return types.SimpleNamespace(sizes=lambda: list(self.shape))


def hook(*shapes):
    return sdpa_hook([_Val(s) for s in shapes] + [_Val(())], None)


Bb, Hh, N_, d_ = 2, 6, 64, 64
assert hook((Bb, Hh, N_, d_), (Bb, Hh, N_, d_), (Bb, Hh, N_, d_)) == 2 * Bb * Hh * N_ * N_ * d_
assert hook((Bb, N_, d_), (Bb, N_, d_), (Bb, N_, d_)) == 2 * Bb * N_ * N_ * d_
assert hook((Bb, 4, 64, 64), (Bb, 4, 8, 64), (Bb, 4, 8, 64)) == 2 * Bb * 4 * 64 * 8 * 64
assert hook((Bb, 4, 8, 64), (Bb, 4, 64, 64), (Bb, 4, 64, 64)) == 2 * Bb * 4 * 8 * 64 * 64
assert hook((1, 2, 5, 8), (1, 2, 7, 8), (1, 2, 7, 3)) == 1 * 2 * 5 * 7 * (8 + 3)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    assert hook((1, 2, 5, 8), (1, 2, 7, 4), (1, 2, 7, 4)) == 0       # inconsistent d
    assert hook((1, 5, 8), (1, 2, 7, 8), (1, 2, 7, 8)) == 0           # rank mismatch
# the module's own Linear MACs and attention MACs
for (Nq, Ns, Dm, A, Hh_) in ((64, 8, 384, 256, 4), (8, 64, 384, 256, 4), (13, 5, 20, 24, 3)):
    mod = RegisterCrossAttention(Dm, A, Hh_)
    counted, hooks = [], []
    for lin in mod.linears():
        hooks.append(lin.register_forward_hook(
            lambda m, i, o: counted.append(i[0].shape[0] * i[0].shape[1]
                                           * m.in_features * m.out_features)))
    with torch.no_grad():
        mod(torch.randn(1, Nq, Dm), torch.randn(1, Ns, Dm))
    for h_ in hooks:
        h_.remove()
    assert sum(counted) == ca_proj_macs(Nq, Ns, Dm, A)
    hd = A // Hh_
    assert hook((1, Hh_, Nq, hd), (1, Hh_, Ns, hd), (1, Hh_, Ns, hd)) == ca_attn_macs(Nq, Ns, A)
assert ca_macs(64, 8, 384, 256) == 14_417_920
print("L  SDPA hook: self-attention 2BHN^2d unchanged, cross-attention 2BH Nq Nk d (both "
      "ways), 3-D form, bad shapes -> 0; module Linear MACs == 2(Nq+Ns)DA, SDPA == 2 Nq Ns A; "
      "Tiny-IN CA call = 14,417,920 MACs")

print("ALL CHECKS PASSED")
