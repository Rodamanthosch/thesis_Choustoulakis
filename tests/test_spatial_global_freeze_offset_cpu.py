"""
tests/test_spatial_global_freeze_offset_cpu.py
==============================================
CPU-only verification of two additions to JiT-S2-Spatial-Global
(src/models/spatial_global.py):

  * set_global_freeze("all" | "class" | "time"): the eval ablation that
    replaces each global block's image anchor source S_l(t, y) by an average
    (scripts/evaluate.py --global_freeze);
  * global_source "linear": the token-free control, h = SASF(x + s_l) with
    s_l = W_l SiLU(c), W_l zero-init (SpatialOffsetSSM).

Runs WITHOUT a GPU and WITHOUT mamba_ssm (reference selective scan stub, kept
in float64 when fed float64). TimestepEmbedder builds its sinusoid in fp32, so
for the float64 model-level proofs this test casts it to the MLP's dtype (a
no-op for fp32 models).

Checks:
  A.  global_source "tokens" without a freeze is bit-identical to the commit
      before this feature (pinned d13b59e; GLOBAL_FREEZE_REFERENCE=<rev>
      overrides): full / write-only / global_len 0 / gate on, same keys and
      init at the same seed, strict loading both ways, max|diff| == 0 with
      every weight perturbed.
  B.  write-only S_l(t, y) is image-independent: two random images give the
      same S in every block (max|diff| == 0), and capture_sources (zero
      image) gives it too.
  C.  _forward_global with the exact per-sample captured S == the normal
      output (float64, <= 1e-12); a scaled override changes the image, the
      token stream is untouched (it keeps its own S).
  D.  token source, write-only: the "all" / "time" tables == a naive float64
      loop over the quadrature nodes and every class (single-sample captures
      on random images, explicit weighted sums, the null class's own row);
      "class" == the naive per-t class mean; invariances (class rows equal
      across y at a fixed t, time rows equal across t at a fixed y, "all"
      constant); a frozen forward == _forward_global on the naive sources.
  E.  freeze guards: full mode and global_len 0 raise; unknown mode and
      missing P_mean / P_std raise; None restores the output exactly; a forward
      after an in-place weight change raises; the "class" cache gives the
      uncached result exactly.
  F.  linear at zero-init IS JiTSpatialMamba (no gate): same shared weights and
      RNG state at the same seed, only offset_proj.* new, max|diff| == 0 with
      the baseline's weights transplanted (gate off and on).
  G.  SpatialOffsetSSM with a random s == a naive float64 transcription
      (explicit decay sums, + s, replicate-clamped SASF, y = C h + D u,
      LayerNorm, SiLU(z), out_proj), 3x4 grid, gate on / off.
  H.  linear: no tokens anywhere: every scan call has L == H*W, no
      incontext_* parameter, the blocks keep H*W rows.
  I.  linear: every parameter's .grad is not None at the real init (DDP), and
      non-zero after perturbing the zero-init weights (offset_proj included).
  J.  linear: parameter count = baseline + (depth - start) * D * d_inner;
      guards (global_len > 0, readback true, bad source, bad start, CAN on).
  K.  both build_models agree on the offset-linear config (30,865,764
      params) and on the two token configs; model_signature carries
      global_source; a signature saved without it matches the default and
      not "linear".
  L.  freeze on the linear source: the tables == a naive loop over
      offset_proj_k(SiLU(c(t, y))) computed directly; the unfrozen forward ==
      _forward_global on those offsets.
  M.  scripts/measure_spatial_global.py: tok_read == a direct computation,
      NaN in the last block; the linear source gives finite r_xe / s_norm /
      class_frac / time_frac and NaN g_over_s / tok_read.

Run from the repo root:
    PYTHONPATH=. python tests/test_spatial_global_freeze_offset_cpu.py
"""
import ast
import copy
import os
import subprocess
import sys
import types

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

try:
    import torch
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

import src.models.spatial_mamba as spatial_mod                              # noqa: E402
import src.models.spatial_global as global_mod                              # noqa: E402
from src.models.spatial_mamba import (StructureAwareSSM, JiTSpatialMamba,  # noqa: E402
                                      logit_normal_nodes)
from src.models.spatial_global import (SpatialGlobalSSM, SpatialOffsetSSM,  # noqa: E402
                                       JiTSpatialGlobal)
from src.primitives import TimestepEmbedder                                  # noqa: E402


def _t_embed(self, t):      # fp32 sinusoid cast to the MLP's dtype (no-op in fp32)
    emb = self.timestep_embedding(t, self.frequency_embedding_size)
    return self.mlp(emb.to(self.mlp[0].weight.dtype))


TimestepEmbedder.forward = _t_embed

DIL = (1, 2)
KW = dict(input_size=16, patch_size=4, hidden_size=32, depth=4, num_classes=5,
          bottleneck_dim=16, gate=False, lpu="zero", sasf_dilations=DIL)
GRID = KW["input_size"] // KW["patch_size"]              # 4 x 4
HW = GRID * GRID
START = 1                                                # global blocks 1, 2, 3 (3 = last)
NB = KW["depth"] - START
NC = KW["num_classes"]
PM, PS = -0.8, 0.8
NODES = 5
Bsz = 3


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def perturb(module, scale=0.05):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale * torch.randn_like(p))
    return module


def perturb_zero_init(model, scale=0.05):
    """Only the adaLN-Zero / LPU-zero / zero-output / offset weights (what makes
    the init gradients 0)."""
    with torch.no_grad():
        mods = [blk.adaLN_modulation[-1] for blk in model.blocks]
        mods += [model.final_layer.adaLN_modulation[-1], model.final_layer.linear]
        mods += [c for blk in model.blocks for c in (getattr(blk, "cpe1", None),
                                                     getattr(blk, "cpe2", None)) if c is not None]
        mods += list(getattr(model, "offset_proj", []))
        for mod in mods:
            for p in mod.parameters():
                p.add_(scale * torch.randn_like(p))
    return model


def tokens_model(mode="writeonly", M=3, seed=0, cls=JiTSpatialGlobal, **extra):
    torch.manual_seed(seed)
    kw = dict(KW)
    kw.update(extra)
    return cls(**kw, global_len=M, global_start=START,
               global_readback=(mode == "full"))


def linear_model(seed=0, **extra):
    torch.manual_seed(seed)
    kw = dict(KW)
    kw.update(extra)
    return JiTSpatialGlobal(**kw, global_len=0, global_start=START, global_readback=False,
                            global_source="linear")


def maxdiff(a, b):
    return (a - b).abs().max().item()


def inputs(dtype=torch.float32, seed=7, B=Bsz):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, 3, KW["input_size"], KW["input_size"], generator=g).to(dtype)
    t = torch.rand(B, generator=g)
    y = torch.randint(0, NC + 1, (B,), generator=g)        # null class included
    return x, t, y


def hooked_sources(model, x, t, y):
    """S_l the global mixers see in a REAL forward on image x: (B, NB, d)."""
    rec = {}
    mixers = model.global_mixers()

    def mk(j):
        def hook(mod, args):
            xm, H, W = args[:3]
            rec[j] = args[3] if isinstance(mod, SpatialOffsetSSM) else mod.terms(xm, H, W)["S"][..., 0]
        return hook
    hs = [m.register_forward_pre_hook(mk(j)) for j, m in enumerate(mixers)]
    try:
        with torch.no_grad():
            model(x, t, y)
    finally:
        for h in hs:
            h.remove()
    return torch.stack([rec[j] for j in range(len(mixers))], dim=1)


# ═══ A. token source, no freeze: bit-identical to the reference commit ══════
REF = os.environ.get("GLOBAL_FREEZE_REFERENCE", "d13b59e")
try:
    ref_src = subprocess.run(["git", "show", f"{REF}:src/models/spatial_global.py"],
                             cwd=REPO_ROOT, capture_output=True, check=True).stdout.decode("utf-8")
except Exception as e:                                      # pragma: no cover
    print(f"A  SKIPPED (git show {REF} failed: {e})")
    ref_src = None
if ref_src is not None:
    ref_mod = types.ModuleType("ref_spatial_global")
    exec(compile(ref_src, f"{REF}:src/models/spatial_global.py", "exec"), ref_mod.__dict__)
    x, t, y = inputs()
    for mode, M, extra in (("full", 3, {}), ("writeonly", 3, {}), ("full", 0, {}),
                           ("writeonly", 3, dict(gate=True))):
        ref = tokens_model(mode, M, cls=ref_mod.JiTSpatialGlobal, **extra)
        rng_ref = torch.get_rng_state()
        new = tokens_model(mode, M, **extra)
        assert torch.equal(rng_ref, torch.get_rng_state())
        sd_r, sd_n = ref.state_dict(), new.state_dict()
        assert list(sd_r) == list(sd_n) and all(torch.equal(sd_r[k], sd_n[k]) for k in sd_r)
        perturb(ref, 0.1)
        new.load_state_dict(ref.state_dict(), strict=True)
        ref.load_state_dict(new.state_dict(), strict=True)
        with torch.no_grad():
            assert maxdiff(ref(x, t, y), new(x, t, y)) == 0, (mode, M, extra)
    print(f"A  token source, no freeze == {REF} (full / write-only / M 0 / gate on): same "
          "keys, init and RNG, strict both ways, max|diff| == 0 perturbed")

# ═══ B. write-only S is image-independent ═══════════════════════════════════
wo = perturb(tokens_model("writeonly"), 0.1)
x1, t, y = inputs(seed=1)
x2 = torch.randn_like(x1)
S1, S2 = hooked_sources(wo, x1, t, y), hooked_sources(wo, x2, t, y)
assert S1.shape == (Bsz, NB, wo.blocks[START].mixer.d_inner)
assert maxdiff(S1, S2) == 0
assert maxdiff(wo.capture_sources(t, y), S1) == 0
full = perturb(tokens_model("full"), 0.1)
assert maxdiff(hooked_sources(full, x1, t, y), hooked_sources(full, x2, t, y)) > 0
print("B  write-only S_l(t, y): two random images and the zero image give max|diff| == 0 "
      "in every block (full mode: S depends on the image, as expected)")

# ═══ C. overriding with the exact S reproduces the output (float64) ═════════
wo64 = perturb(tokens_model("writeonly"), 0.1).double()
x, t, y = inputs(torch.float64)
with torch.no_grad():
    out = wo64(x, t, y)
    cap = wo64.capture_sources(t, y)
    over = wo64._forward_global(x, t, y, cap)
    d_c = maxdiff(out, over)
    assert d_c <= 1e-12, d_c
    assert maxdiff(out, wo64._forward_global(x, t, y, 1.5 * cap)) > 1e-6
    # the token stream keeps its own S: the frozen-source hook still sees S == cap
    assert maxdiff(hooked_sources(wo64, x, t, y), cap) <= 1e-12
print(f"C  _forward_global with the captured per-sample S == normal output, max|diff| "
      f"{d_c:.1e} (float64); a scaled S changes the image")


# ═══ D. token tables == naive loop (float64) ════════════════════════════════
def naive_tables(model, single):
    """single(t_float, y_int) -> (NB, d) float64. Returns (all, time, class_fn)."""
    ts, ws = logit_normal_nodes(PM, PS, NODES)
    per_y = []
    for yy in range(NC + 1):
        acc = 0
        for t_i, w_i in zip(ts.tolist(), ws.tolist()):
            acc = acc + w_i * single(t_i, yy)
        per_y.append(acc)
    time_tab = torch.stack(per_y)                                       # (NC + 1, NB, d)
    all_tab = time_tab[:NC].mean(0)

    def class_row(tv):
        return torch.stack([single(tv, yy) for yy in range(NC)]).mean(0)
    return all_tab, time_tab, class_row


def single_tokens(model):
    def f(tv, yy):
        g = torch.Generator().manual_seed(int(1e6 * tv) + yy)
        xi = torch.randn(1, 3, KW["input_size"], KW["input_size"], generator=g).double()
        return hooked_sources(model, xi, torch.tensor([tv]), torch.tensor([yy]))[0].double()
    return f


def check_tables(model, single, label):
    all_tab, time_tab, class_row = naive_tables(model, single)
    x, _, _ = inputs(torch.float64, B=4)
    t4 = torch.tensor([0.3, 0.3, 0.7, 0.7])
    y4 = torch.tensor([0, 2, 2, NC])                                    # incl. null
    c4 = model.t_embedder(t4) + model.y_embedder(y4)
    worst = 0.0
    with torch.no_grad():
        for mode in ("all", "time", "class"):
            model.set_global_freeze(mode, P_mean=PM, P_std=PS, n_nodes=NODES)
            src = model._frozen_sources(c4, t4, y4)
            if mode == "all":
                worst = max(worst, maxdiff(model.global_freeze["tables"]["S"], all_tab))
                want = all_tab.expand(4, *all_tab.shape)
                assert all(torch.equal(src[0], src[i]) for i in range(4))
            elif mode == "time":
                worst = max(worst, maxdiff(model.global_freeze["tables"]["S"], time_tab))
                want = time_tab[y4]
                assert torch.equal(src[1], src[2])                       # same y, other t
            else:
                want = torch.stack([class_row(float(tv)) for tv in t4])
                assert torch.equal(src[0], src[1]) and torch.equal(src[2], src[3])  # same t
            worst = max(worst, maxdiff(src, want))
            out = model(x, t4, y4)
            model.set_global_freeze(None)
            worst = max(worst, maxdiff(out, model._forward_global(x, t4, y4, want)))
    assert worst <= 1e-12, (label, worst)
    print(f"{label} all / time / class tables and frozen forwards == naive float64 loop "
          f"({NODES} nodes, {NC} classes + null), max|diff| {worst:.1e}; class rows equal "
          f"across y at fixed t, time rows across t at fixed y, all constant")


check_tables(wo64, single_tokens(wo64), "D ")

# ═══ E. freeze guards ═══════════════════════════════════════════════════════
full64 = perturb(tokens_model("full"), 0.1).double()
for model, kw in ((full64, dict(mode="all", P_mean=PM, P_std=PS)),
                  (full64, dict(mode="class")),
                  (tokens_model("writeonly", M=0), dict(mode="class")),
                  (wo64, dict(mode="bogus")),
                  (wo64, dict(mode="all")),
                  (wo64, dict(mode="time", P_mean=PM))):
    try:
        model.set_global_freeze(**kw)
    except AssertionError:
        continue
    raise AssertionError(f"set_global_freeze accepted {kw}")
x, t, y = inputs(torch.float64)
with torch.no_grad():
    plain = wo64(x, t, y)
    wo64.set_global_freeze("all", P_mean=PM, P_std=PS, n_nodes=NODES)
    frozen = wo64(x, t, y)
    assert maxdiff(plain, frozen) > 0
    wo64.set_global_freeze(None)
    assert torch.equal(wo64(x, t, y), plain)
    wo64.set_global_freeze("class")
    first = wo64(x, t, y)
    assert len(wo64.global_freeze["class_cache"]) == len(torch.unique(t))
    assert torch.equal(wo64(x, t, y), first)                            # cached
    wo64.set_global_freeze("class")                                     # fresh cache
    assert not wo64.global_freeze["class_cache"]
    assert torch.equal(wo64(x, t, y), first)
    wo64.blocks[0].mixer.Ds.add_(0.01)                                  # in-place change
try:
    with torch.no_grad():
        wo64(x, t, y)
except AssertionError:
    pass
else:
    raise AssertionError("a forward on stale freeze tables did not raise")
with torch.no_grad():
    wo64.blocks[0].mixer.Ds.sub_(0.01)
wo64.set_global_freeze(None)
print("E  freeze guards: full mode, global_len 0, unknown mode and missing P_mean/P_std "
      "raise; None restores the output exactly; class cache == uncached; stale weights raise")

# ═══ F. linear at zero-init IS the no-gate baseline ═════════════════════════
x, t, y = inputs()
for gate in (False, True):
    torch.manual_seed(0)
    base = JiTSpatialMamba(**dict(KW, gate=gate))
    rng_base = torch.get_rng_state()
    lin = linear_model(gate=gate)
    assert torch.equal(rng_base, torch.get_rng_state()), "the linear build moved the RNG"
    sd_b, sd_l = base.state_dict(), lin.state_dict()
    assert set(sd_l) - set(sd_b) == {f"offset_proj.{k}.weight" for k in range(NB)}
    assert set(sd_b) <= set(sd_l) and all(torch.equal(sd_b[k], sd_l[k]) for k in sd_b)
    assert all(torch.count_nonzero(g.weight) == 0 for g in lin.offset_proj)
    assert [type(b.mixer).__name__ for b in lin.blocks] == \
        ["StructureAwareSSM"] * START + ["SpatialOffsetSSM"] * NB
    perturb(base, 0.1)
    missing, unexpected = lin.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and set(missing) == {f"offset_proj.{k}.weight" for k in range(NB)}
    with torch.no_grad():
        assert maxdiff(base(x, t, y), lin(x, t, y)) == 0, gate
print("F  linear at zero-init: same shared weights and RNG as JiTSpatialMamba (no gate) at "
      "the same seed, only offset_proj.* new, max|diff| == 0 transplanted (gate off / on)")


# ═══ G. SpatialOffsetSSM == naive transcription (float64) ═══════════════════
def naive_sasf(mx, h, H, W):
    """h: (B, L, Din) raster -> fused, by explicit replicate-clamped sums."""
    Bn, L, Din = h.shape
    g = h.reshape(Bn, H, W, Din)
    out = torch.zeros_like(g)
    sf = mx.state_fusion
    for a, k, d in zip(sf.alpha, sf.kernels, sf.dilations):
        for r in range(H):
            for c in range(W):
                acc = 0
                for i in range(3):
                    for j in range(3):
                        rr = min(max(r + (i - 1) * d, 0), H - 1)
                        cc = min(max(c + (j - 1) * d, 0), W - 1)
                        acc = acc + k[:, 0, i, j] * g[:, rr, cc]
                out[:, r, c] = out[:, r, c] + a * acc
    return out.reshape(Bn, L, Din)


def naive_offset(mx, x, H, W, s):
    Bn, L, _ = x.shape
    Din, R, kc = mx.d_inner, mx.dt_rank, mx.d_conv // 2
    xz = x @ mx.in_proj.weight.T
    u, z = (xz[..., :Din], xz[..., Din:]) if mx.gate else (xz, None)
    ug = F.silu(F.conv2d(u.reshape(Bn, H, W, Din).permute(0, 3, 1, 2),
                         mx.conv2d.weight, mx.conv2d.bias, padding=kc, groups=Din))
    ug = ug.reshape(Bn, Din, L).transpose(1, 2)                                 # (B, L, Din)
    p = ug @ mx.x_proj_weight.T
    Dx = F.softplus(p[..., :R] @ mx.dt_projs_weight.T + mx.dt_projs_bias)
    Bx, Cx = p[..., R], p[..., R + 1]
    A = -torch.exp(mx.A_logs[:, 0])
    cs = torch.cumsum(Dx, dim=1)
    diff = cs[:, :, None, :] - cs[:, None, :, :]
    causal = torch.tril(torch.ones(L, L, dtype=torch.bool))[None, :, :, None]
    decay = torch.where(causal, torch.exp(diff * A), torch.zeros_like(diff))
    states = torch.einsum("btsd,bsd,bs->btd", decay, Dx * ug, Bx)
    h = naive_sasf(mx, states + s[:, None, :], H, W)
    y = h * Cx[..., None] + mx.Ds * ug
    y = F.layer_norm(y, (Din,), mx.out_norm.weight, mx.out_norm.bias, mx.out_norm.eps)
    if z is not None:
        y = y * F.silu(z)
    return y @ mx.out_proj.weight.T


Hr, Wr = 3, 4
with torch.no_grad():
    worst = 0.0
    for gate in (False, True):
        torch.manual_seed(5)
        mx = perturb(SpatialOffsetSSM(24, gate=gate, dilations=DIL).double(), 0.3)
        xs = torch.randn(2, Hr * Wr, 24, dtype=torch.float64)
        s = torch.randn(2, 24, dtype=torch.float64)
        worst = max(worst, maxdiff(mx(xs, Hr, Wr, s), naive_offset(mx, xs, Hr, Wr, s)))
        # s = 0 is StructureAwareSSM exactly -- in fp32 (StructureAwareSSM takes
        # A / delta bias via .float(), the offset mixer via promote_types)
        ss = StructureAwareSSM(24, d_state=1, gate=gate, dilations=DIL)
        mx32 = copy.deepcopy(mx).float()
        ss.load_state_dict(mx32.state_dict(), strict=True)
        xs32 = xs.float()
        assert maxdiff(mx32(xs32, Hr, Wr, torch.zeros(2, 24)), ss(xs32, Hr, Wr)) == 0
    assert worst < 1e-10, worst
print(f"G  SpatialOffsetSSM == naive transcription (x + s before SASF), float64, 3x4, gate "
      f"on/off, max|diff| {worst:.1e}; s = 0 == StructureAwareSSM exactly")

# ═══ H. linear: no tokens anywhere ══════════════════════════════════════════
lin = perturb(linear_model(), 0.05)
seen = []


def recording(u, *a, **kw):
    seen.append(u.shape[-1])
    return selective_scan_ref(u, *a, **kw)


rows = []
hs = [b.register_forward_pre_hook(lambda mod, args: rows.append(args[0].shape[1]))
      for b in lin.blocks]
spatial_mod.selective_scan_fn = global_mod.selective_scan_fn = recording
try:
    with torch.no_grad():
        out = lin(*inputs())
finally:
    spatial_mod.selective_scan_fn = global_mod.selective_scan_fn = selective_scan_ref
    for h in hs:
        h.remove()
assert seen == [HW] * KW["depth"] and rows == [HW] * KW["depth"], (seen, rows)
assert lin.in_context_len == 0 and not any("incontext" in k for k in lin.state_dict())
assert out.shape == (Bsz, 3, KW["input_size"], KW["input_size"])
print(f"H  linear: scan L == {HW} and {HW} rows in all {KW['depth']} blocks, no incontext "
      "parameters")

# ═══ I. linear: no dead parameters ══════════════════════════════════════════
for perturbed in (False, True):
    lin = linear_model()
    if perturbed:
        perturb_zero_init(lin)
    lin(*inputs()).square().mean().backward()
    for name, p in lin.named_parameters():
        if not p.requires_grad:                     # the fixed sin-cos pos_embed
            continue
        assert p.grad is not None, name
        if perturbed:
            assert p.grad.abs().sum() > 0, name
print("I  linear: every parameter has .grad at init (DDP), every .grad non-zero after "
      "perturbing the zero-init weights (offset_proj included)")

# ═══ J. linear: parameter count and guards ══════════════════════════════════
torch.manual_seed(0)
d_inner = KW["hidden_size"]                                              # expand 1
assert n_params(linear_model()) - n_params(JiTSpatialMamba(**KW)) == NB * KW["hidden_size"] * d_inner
bad = [dict(global_len=3), dict(global_readback=True), dict(global_source="mlp"),
       dict(global_start=KW["depth"]), dict(global_start=-1), dict(dwconv_can=True),
       dict(in_context_len=2, in_context_content="time_class"), dict(d_state=2)]
for kw in bad:
    args = dict(KW, global_len=0, global_start=START, global_readback=False,
                global_source="linear")
    args.update(kw)
    try:
        JiTSpatialGlobal(**args)
    except (AssertionError, ValueError):
        continue
    raise AssertionError(f"guard missing for {kw}")
print(f"J  linear: + (depth - start) * D * d_inner params; {len(bad)} bad settings raise")

# ═══ K. both build_models, signatures ═══════════════════════════════════════
try:
    import yaml                                             # noqa: E402
except ImportError as e:                                    # pragma: no cover
    print(f"K  SKIPPED (pyyaml not importable here: {e})")
    yaml = None


def load_build_model(rel):
    path = os.path.join(REPO_ROOT, rel)
    src = open(path, encoding="utf-8").read()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "build_model")
    ns = {}
    exec(compile(ast.Module([fn], []), path, "exec"), ns)
    return ns["build_model"]


if yaml is not None:
    from src.utils import model_signature, check_model_signature
    bm_train = load_build_model("scripts/run_experiment.py")
    bm_eval = load_build_model("scripts/evaluate.py")
    want = {"offset-linear": 30_865_764, "global-full": 29_697_636,
            "global-writeonly": 29_694_948}
    torch.manual_seed(0)
    x64 = torch.randn(1, 3, 64, 64)
    t64, y64 = torch.rand(1), torch.randint(0, 200, (1,))
    for name, n_want in want.items():
        cfg = yaml.safe_load(open(os.path.join(REPO_ROOT, "configs", "tiny_imagenet",
                                               f"jit-s2-spatial-nogate-{name}.yaml"),
                                  encoding="utf-8"))
        torch.manual_seed(0)
        mt = bm_train(cfg)
        torch.manual_seed(0)
        me = bm_eval(cfg)
        sd_t, sd_e = mt.state_dict(), me.state_dict()
        assert list(sd_t) == list(sd_e) and all(torch.equal(sd_t[k], sd_e[k]) for k in sd_t)
        assert n_params(mt) == n_want, (name, n_params(mt))
        assert mt.global_source == ("linear" if name == "offset-linear" else "tokens")
        perturb_zero_init(mt)
        me.load_state_dict(mt.state_dict(), strict=True)
        with torch.no_grad():
            assert maxdiff(mt(x64, t64, y64), me(x64, t64, y64)) == 0
        sig = model_signature(cfg)
        assert sig["global_source"] == mt.global_source
        old = {k: v for k, v in sig.items() if k != "global_source"}     # saved before the key
        if mt.global_source == "tokens":
            assert check_model_signature({"model_signature": old}, cfg) is True
        else:
            try:
                check_model_signature({"model_signature": old}, cfg)
            except ValueError:
                pass
            else:
                raise AssertionError("a signature without global_source matched 'linear'")
        print(f"K  jit-s2-spatial-nogate-{name}.yaml: train == eval build_model, "
              f"{n_params(mt):,} params; signature carries global_source "
              f"({'old signature matches the default' if mt.global_source == 'tokens' else 'an old signature is refused'})")


# ═══ L. freeze on the linear source ═════════════════════════════════════════
lin64 = perturb_zero_init(perturb(linear_model(), 0.05)).double()


def single_linear(model):
    def f(tv, yy):
        with torch.no_grad():
            c = model.t_embedder(torch.tensor([tv])) + model.y_embedder(torch.tensor([yy]))
            return torch.stack([g(c)[0] for g in model.offset_proj]).double()   # direct
    return f


x, t, y = inputs(torch.float64)
with torch.no_grad():
    c = lin64.t_embedder(t) + lin64.y_embedder(y)
    direct = torch.stack([g(c) for g in lin64.offset_proj], dim=1)
    assert maxdiff(lin64(x, t, y), lin64._forward_global(x, t, y, direct)) == 0
    assert maxdiff(lin64.capture_sources(t, y), direct) == 0
check_tables(lin64, single_linear(lin64), "L ")

# ═══ M. the diagnostic ══════════════════════════════════════════════════════
import importlib.util                                                         # noqa: E402
spec = importlib.util.spec_from_file_location(
    "measure_spatial_global", os.path.join(REPO_ROOT, "scripts", "measure_spatial_global.py"))
msg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msg)
torch.manual_seed(3)
images = torch.randn(NC, 1, 3, KW["input_size"], KW["input_size"])
for mode in ("writeonly", "full"):
    tm = perturb_zero_init(perturb(tokens_model(mode), 0.05)).eval()
    res = msg.measure(tm, images, t_steps=2, batch_size=4)
    assert res["tok_read"].shape == (NB, 2, NC + 1)
    assert torch.isfinite(torch.from_numpy(res["tok_read"][:-1])).all()
    assert torch.isnan(torch.from_numpy(res["tok_read"][-1])).all()
    # tok_read of one block against a direct computation
    mx = tm.blocks[START].mixer
    xm = torch.randn(2, 3 + HW, KW["hidden_size"])
    with torch.no_grad():
        got = msg.block_metrics(mx, xm, GRID, GRID)[0]["tok_read"]
        tt = mx.terms(xm, GRID, GRID)
        mem = mx.alpha_ee[None, :, None] * tt["S"]
        if mx.readback:
            mem = mem + mx.alpha_ex[None, :, None] * tt["G"]
        num = (mem * tt["C_e"]).flatten(1).norm(dim=-1)
        den = (mx.Ds[None, :, None] * tt["u_e"]).flatten(1).norm(dim=-1)
    assert torch.allclose(got.float(), num / den, rtol=1e-5), (got, num / den)
lin = perturb_zero_init(perturb(linear_model(), 0.05)).eval()
res = msg.measure(lin, images, t_steps=2, batch_size=4)
for m in ("r_xe", "s_norm"):
    assert torch.isfinite(torch.from_numpy(res[m])).all(), m
for m in ("class_frac", "time_frac"):
    assert torch.isfinite(torch.from_numpy(res[m][:, :, :NC])).all(), m
for m in ("g_over_s", "tok_read"):
    assert torch.isnan(torch.from_numpy(res[m])).all(), m
print("M  diagnostic: tok_read == direct computation (full / write-only), NaN in the last "
      "block; linear source: r_xe, s_norm, class/time_frac finite, g_over_s / tok_read NaN")

print("\nALL CHECKS PASSED")
