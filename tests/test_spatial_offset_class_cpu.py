"""
tests/test_spatial_offset_class_cpu.py
======================================
CPU-only verification of global_source "linear_class" in JiT-S2-Spatial-Global
(src/models/spatial_global.py): the class-only state offset

    s_l = W_l SiLU(y_emb)        (global_source "linear": W_l SiLU(t_emb + y_emb))

added to the scan states before SASF in blocks global_start .. depth-1
(SpatialOffsetSSM, W_l = offset_proj[k], zero-init CANGenerator). Everything
else is the "linear" model: same modules, names, init and parameter count.

Runs WITHOUT a GPU and WITHOUT mamba_ssm (reference selective scan stub, kept
in float64 when fed float64). TimestepEmbedder builds its sinusoid in fp32, so
for the float64 proofs this test casts it to the MLP's dtype (a no-op in fp32).

Checks:
  A.  global_source "tokens" (full / write-only / global_len 0 / gate on) and
      "linear" are bit-identical to the commit before this feature (pinned
      cf2c2b1; OFFSET_CLASS_REFERENCE=<rev> overrides): same keys, init and
      RNG, strict loading both ways, max|diff| == 0 with every weight
      perturbed; for "linear" also the all / class / time frozen forwards.
  B.  linear_class at zero-init IS JiTSpatialMamba (gate off / on): same RNG
      and shared weights at the same seed, only offset_proj.* new, max|diff|
      == 0 with the baseline's weights transplanted.
  C.  the offset does not depend on t: the s_l every global mixer receives in
      a real forward, same y with another t AND another image, max|diff| == 0;
      == offset_proj_k(SiLU(y_emb)) computed directly, == capture_sources. The
      linear model with the same weights does move with t (control).
  D.  same s -> same mixer: linear's state_dict loads strictly into
      linear_class (same keys); every SpatialOffsetSSM, and _forward_global
      on the same sources, give max|diff| == 0.
  E.  every parameter has .grad at init (DDP) and a non-zero .grad after
      perturbing the zero-init weights (offset_proj included).
  F.  parameter count == linear's == baseline + (depth - start) * D * d_inner;
      guards (global_len > 0, readback true, bad start, CAN on, ...).
  G.  freeze, float64: "time" raises (it is the identity); the "all" /
      "class" tables and frozen forwards == naive loops over
      offset_proj_k(SiLU(y_emb)); every class row == the "all" table (<= 1e-12);
      None restores the output exactly; stale weights raise.
  H.  both build_models on jit-s2-spatial-nogate-offset-class.yaml: train ==
      eval, 30,865,764 params; the signature carries linear_class; a signature
      without global_source, or with "linear", is refused for this config.
      Also configs/imagenet/jit-b16-spatial-nogate-offset-class-imagenet.yaml:
      the no-gate B/16 config plus the Tiny-IN offset keys and nothing else;
      train == eval, 123,294,756 params, no tokens, every block the identity
      at init (CPU forward at 256x256, batch 1).
  I.  scripts/measure_spatial_global.py on linear_class: time_frac <= 1e-12
      for every class (null included); r_xe / s_norm / class_frac finite;
      g_over_s / tok_read NaN.

Run from the repo root:
    PYTHONPATH=. python tests/test_spatial_offset_class_cpu.py
"""
import ast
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

from src.models.spatial_mamba import JiTSpatialMamba, logit_normal_nodes   # noqa: E402
from src.models.spatial_global import (SpatialOffsetSSM, JiTSpatialGlobal,  # noqa: E402
                                       GLOBAL_SOURCES, OFFSET_SOURCES)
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
START = 1                                                # global blocks 1, 2, 3
NB = KW["depth"] - START
NC = KW["num_classes"]
PM, PS = -0.8, 0.8
NODES = 5
Bsz = 3

assert GLOBAL_SOURCES == ("tokens", "linear", "linear_class")
assert OFFSET_SOURCES == ("linear", "linear_class")


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def maxdiff(a, b):
    return (a - b).abs().max().item()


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
    return cls(**dict(KW, **extra), global_len=M, global_start=START,
               global_readback=(mode == "full"))


def offset_model(source="linear_class", seed=0, cls=JiTSpatialGlobal, **extra):
    torch.manual_seed(seed)
    return cls(**dict(KW, **extra), global_len=0, global_start=START,
               global_readback=False, global_source=source)


def inputs(dtype=torch.float32, seed=7, B=Bsz):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, 3, KW["input_size"], KW["input_size"], generator=g).to(dtype)
    t = torch.rand(B, generator=g)
    y = torch.randint(0, NC + 1, (B,), generator=g)        # null class included
    return x, t, y


def hooked_sources(model, x, t, y):
    """The offsets s_l the global mixers receive in a REAL forward: (B, NB, d)."""
    rec = {}
    mixers = model.global_mixers()

    def mk(j):
        def hook(mod, args):
            assert isinstance(mod, SpatialOffsetSSM)
            rec[j] = args[3]
        return hook
    hs = [m.register_forward_pre_hook(mk(j)) for j, m in enumerate(mixers)]
    try:
        with torch.no_grad():
            model(x, t, y)
    finally:
        for h in hs:
            h.remove()
    return torch.stack([rec[j] for j in range(len(mixers))], dim=1)


def direct_offsets(model, y):
    """offset_proj_k(SiLU(y_emb)) computed directly: (B, NB, d)."""
    with torch.no_grad():
        ye = model.y_embedder(y)
        return torch.stack([g(ye) for g in model.offset_proj], dim=1)


# ═══ A. tokens / linear: bit-identical to the reference commit ══════════════
REF = os.environ.get("OFFSET_CLASS_REFERENCE", "cf2c2b1")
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
    builds = [("tokens full", lambda c: tokens_model("full", 3, cls=c)),
              ("tokens write-only", lambda c: tokens_model("writeonly", 3, cls=c)),
              ("tokens M 0", lambda c: tokens_model("full", 0, cls=c)),
              ("tokens write-only gate", lambda c: tokens_model("writeonly", 3, cls=c, gate=True)),
              ("linear", lambda c: offset_model("linear", cls=c)),
              ("linear gate", lambda c: offset_model("linear", cls=c, gate=True))]
    for name, build in builds:
        ref = build(ref_mod.JiTSpatialGlobal)
        rng_ref = torch.get_rng_state()
        new = build(JiTSpatialGlobal)
        assert torch.equal(rng_ref, torch.get_rng_state()), name
        sd_r, sd_n = ref.state_dict(), new.state_dict()
        assert list(sd_r) == list(sd_n) and all(torch.equal(sd_r[k], sd_n[k]) for k in sd_r), name
        perturb(ref, 0.1)
        new.load_state_dict(ref.state_dict(), strict=True)
        ref.load_state_dict(new.state_dict(), strict=True)
        with torch.no_grad():
            assert maxdiff(ref(x, t, y), new(x, t, y)) == 0, name
            if name.startswith("linear"):
                for mode in ("all", "class", "time"):
                    ref.set_global_freeze(mode, P_mean=PM, P_std=PS, n_nodes=NODES)
                    new.set_global_freeze(mode, P_mean=PM, P_std=PS, n_nodes=NODES)
                    assert maxdiff(ref(x, t, y), new(x, t, y)) == 0, (name, mode)
                    ref.set_global_freeze(None)
                    new.set_global_freeze(None)
    print(f"A  tokens (full / write-only / M 0 / gate) and linear (gate off / on) == {REF}: "
          "same keys, init and RNG, strict both ways, max|diff| == 0 perturbed; linear's "
          "all / class / time frozen forwards == 0 too")

# ═══ B. linear_class at zero-init IS the no-gate baseline ═══════════════════
x, t, y = inputs()
for gate in (False, True):
    torch.manual_seed(0)
    base = JiTSpatialMamba(**dict(KW, gate=gate))
    rng_base = torch.get_rng_state()
    lc = offset_model(gate=gate)
    assert torch.equal(rng_base, torch.get_rng_state()), "the linear_class build moved the RNG"
    sd_b, sd_c = base.state_dict(), lc.state_dict()
    assert set(sd_c) - set(sd_b) == {f"offset_proj.{k}.weight" for k in range(NB)}
    assert set(sd_b) <= set(sd_c) and all(torch.equal(sd_b[k], sd_c[k]) for k in sd_b)
    assert all(torch.count_nonzero(g.weight) == 0 for g in lc.offset_proj)
    assert [type(b.mixer).__name__ for b in lc.blocks] == \
        ["StructureAwareSSM"] * START + ["SpatialOffsetSSM"] * NB
    perturb(base, 0.1)
    missing, unexpected = lc.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and set(missing) == {f"offset_proj.{k}.weight" for k in range(NB)}
    with torch.no_grad():
        assert maxdiff(base(x, t, y), lc(x, t, y)) == 0, gate
print("B  linear_class at zero-init: same shared weights and RNG as JiTSpatialMamba at the "
      "same seed, only offset_proj.* new, max|diff| == 0 transplanted (gate off / on)")

# ═══ C. the offset does not depend on t ═════════════════════════════════════
lc = perturb(offset_model(), 0.1)
x1, t1, y = inputs(seed=1)
x2 = torch.randn_like(x1)
t2 = (t1 + 0.37) % 1.0
assert (t1 - t2).abs().min() > 0.1
s1, s2 = hooked_sources(lc, x1, t1, y), hooked_sources(lc, x2, t2, y)
assert s1.shape == (Bsz, NB, lc.blocks[START].mixer.d_inner)
assert s1.abs().sum() > 0
assert maxdiff(s1, s2) == 0
assert maxdiff(s1, direct_offsets(lc, y)) == 0
assert maxdiff(lc.capture_sources(t2, y), s1) == 0
lin = offset_model("linear")
lin.load_state_dict(lc.state_dict(), strict=True)
assert maxdiff(hooked_sources(lin, x1, t1, y), hooked_sources(lin, x1, t2, y)) > 1e-6
yb = torch.tensor([0, 1, NC])                          # other classes move it
assert maxdiff(direct_offsets(lc, yb)[0], direct_offsets(lc, yb)[1]) > 0
print("C  linear_class s_l: same y with another t and another image gives max|diff| == 0 "
      "in every block; == offset_proj_k(SiLU(y_emb)) and capture_sources exactly; the "
      "linear model with the same weights moves with t")

# ═══ D. same s -> same mixer ════════════════════════════════════════════════
lc = perturb(offset_model(), 0.1)
lin = offset_model("linear")
lin.load_state_dict(lc.state_dict(), strict=True)
lc.load_state_dict(lin.state_dict(), strict=True)
xs = torch.randn(2, HW, KW["hidden_size"])
s = torch.randn(2, lc.blocks[START].mixer.d_inner)
with torch.no_grad():
    for i in range(START, KW["depth"]):
        assert type(lc.blocks[i].mixer) is type(lin.blocks[i].mixer) is SpatialOffsetSSM
        assert maxdiff(lc.blocks[i].mixer(xs, GRID, GRID, s),
                       lin.blocks[i].mixer(xs, GRID, GRID, s)) == 0
    x, t, y = inputs()
    src = torch.randn(Bsz, NB, s.shape[-1])
    assert maxdiff(lc._forward_global(x, t, y, src), lin._forward_global(x, t, y, src)) == 0
print("D  linear's state_dict loads strictly into linear_class; every SpatialOffsetSSM and "
      "_forward_global on the same sources: max|diff| == 0")

# ═══ E. no dead parameters ══════════════════════════════════════════════════
for perturbed in (False, True):
    lc = offset_model()
    if perturbed:
        perturb_zero_init(lc)
    lc(*inputs()).square().mean().backward()
    for name, p in lc.named_parameters():
        if not p.requires_grad:                     # the fixed sin-cos pos_embed
            continue
        assert p.grad is not None, name
        if perturbed:
            assert p.grad.abs().sum() > 0, name
print("E  linear_class: every parameter has .grad at init (DDP), every .grad non-zero after "
      "perturbing the zero-init weights (offset_proj included)")

# ═══ F. parameter count and guards ══════════════════════════════════════════
torch.manual_seed(0)
d_inner = KW["hidden_size"]                                              # expand 1
n_lc, n_lin = n_params(offset_model()), n_params(offset_model("linear"))
assert n_lc == n_lin == n_params(JiTSpatialMamba(**KW)) + NB * KW["hidden_size"] * d_inner
bad = [dict(global_len=3), dict(global_readback=True), dict(global_start=KW["depth"]),
       dict(global_start=-1), dict(dwconv_can=True), dict(sasf_can=True),
       dict(in_context_len=2), dict(d_state=2)]
for kw in bad:
    args = dict(KW, global_len=0, global_start=START, global_readback=False,
                global_source="linear_class")
    args.update(kw)
    try:
        JiTSpatialGlobal(**args)
    except (AssertionError, ValueError):
        continue
    raise AssertionError(f"guard missing for {kw}")
print(f"F  linear_class: {n_lc - n_params(JiTSpatialMamba(**KW)):,} = (depth - start) * D * "
      f"d_inner params over the baseline, == linear's; {len(bad)} bad settings raise")

# ═══ G. freeze (float64) ════════════════════════════════════════════════════
lc64 = perturb_zero_init(perturb(offset_model(), 0.05)).double()
try:
    lc64.set_global_freeze("time", P_mean=PM, P_std=PS, n_nodes=NODES)
except AssertionError:
    pass
else:
    raise AssertionError("linear_class accepted the time freeze (it is the identity)")
assert lc64.global_freeze is None


def single(tv, yy):                                  # direct, no forward
    return direct_offsets(lc64, torch.tensor([yy]))[0].double()


ts, ws = logit_normal_nodes(PM, PS, NODES)
per_y = []
for yy in range(NC + 1):
    acc = 0
    for t_i, w_i in zip(ts.tolist(), ws.tolist()):
        acc = acc + w_i * single(t_i, yy)
    per_y.append(acc)
all_tab = torch.stack(per_y)[:NC].mean(0)                               # (NB, d)


def class_row(tv):
    return torch.stack([single(tv, yy) for yy in range(NC)]).mean(0)


x, _, _ = inputs(torch.float64, B=4)
t4 = torch.tensor([0.3, 0.3, 0.7, 0.7])
y4 = torch.tensor([0, 2, 2, NC])                                       # incl. null
c4 = lc64.t_embedder(t4) + lc64.y_embedder(y4)
worst, eq = 0.0, 0.0
with torch.no_grad():
    plain = lc64(x, t4, y4)
    for mode in ("all", "class"):
        lc64.set_global_freeze(mode, P_mean=PM, P_std=PS, n_nodes=NODES)
        src = lc64._frozen_sources(c4, t4, y4)
        if mode == "all":
            worst = max(worst, maxdiff(lc64.global_freeze["tables"]["S"], all_tab))
            want = all_tab.expand(4, *all_tab.shape)
        else:
            want = torch.stack([class_row(float(tv)) for tv in t4])
            eq = max(eq, maxdiff(src, all_tab.expand(4, *all_tab.shape)))
        assert all(torch.equal(src[0], src[i]) for i in (1,)), mode   # same t
        worst = max(worst, maxdiff(src, want))
        out = lc64(x, t4, y4)
        assert maxdiff(out, plain) > 0, mode
        lc64.set_global_freeze(None)
        worst = max(worst, maxdiff(out, lc64._forward_global(x, t4, y4, want)))
    assert worst <= 1e-12 and eq <= 1e-12, (worst, eq)
    assert torch.equal(lc64(x, t4, y4), plain)
    lc64.set_global_freeze("all", P_mean=PM, P_std=PS, n_nodes=NODES)
    lc64.offset_proj[0].weight.add_(0.01)                              # in-place change
try:
    with torch.no_grad():
        lc64(x, t4, y4)
except AssertionError:
    pass
else:
    raise AssertionError("a forward on stale freeze tables did not raise")
lc64.set_global_freeze(None)
print(f"G  linear_class freeze: time raises (identity); all / class tables and frozen "
      f"forwards == naive float64 loops (max|diff| {worst:.1e}); class rows == the all "
      f"table ({eq:.1e}); None restores the output exactly; stale weights raise")

# ═══ H. both build_models, signatures ═══════════════════════════════════════
try:
    import yaml                                             # noqa: E402
except ImportError as e:                                    # pragma: no cover
    print(f"H  SKIPPED (pyyaml not importable here: {e})")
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

    def load_cfg(name):
        return yaml.safe_load(open(os.path.join(REPO_ROOT, "configs", "tiny_imagenet",
                                                f"jit-s2-spatial-nogate-{name}.yaml"),
                                   encoding="utf-8"))

    want = {"offset-class": 30_865_764, "offset-linear": 30_865_764}
    torch.manual_seed(0)
    x64 = torch.randn(1, 3, 64, 64)
    t64, y64 = torch.rand(1), torch.randint(0, 200, (1,))
    for name, n_want in want.items():
        cfg = load_cfg(name)
        torch.manual_seed(0)
        mt = bm_train(cfg)
        torch.manual_seed(0)
        me = bm_eval(cfg)
        sd_t, sd_e = mt.state_dict(), me.state_dict()
        assert list(sd_t) == list(sd_e) and all(torch.equal(sd_t[k], sd_e[k]) for k in sd_t)
        assert n_params(mt) == n_want, (name, n_params(mt))
        assert mt.global_source == {"offset-class": "linear_class",
                                    "offset-linear": "linear"}[name]
        perturb_zero_init(mt)
        me.load_state_dict(mt.state_dict(), strict=True)
        with torch.no_grad():
            assert maxdiff(mt(x64, t64, y64), me(x64, t64, y64)) == 0
    cfg_c, cfg_l = load_cfg("offset-class"), load_cfg("offset-linear")
    sig_c, sig_l = model_signature(cfg_c), model_signature(cfg_l)
    assert sig_c["global_source"] == "linear_class" and sig_l["global_source"] == "linear"
    assert {k for k in sig_c if sig_c[k] != sig_l[k]} == {"global_source"}
    assert check_model_signature({"model_signature": sig_c}, cfg_c) is True
    old = {k: v for k, v in sig_c.items() if k != "global_source"}
    for saved in (old, sig_l):
        try:
            check_model_signature({"model_signature": saved}, cfg_c)
        except ValueError:
            continue
        raise AssertionError("the offset-class config accepted a non-linear_class signature")
    try:
        check_model_signature({"model_signature": sig_c}, cfg_l)
    except ValueError:
        pass
    else:
        raise AssertionError("the offset-linear config accepted a linear_class signature")
    print("H  jit-s2-spatial-nogate-offset-class.yaml: train == eval build_model, 30,865,764 "
          "params (== offset-linear); the signatures differ only in global_source; a "
          "linear or pre-global_source signature is refused, and vice versa")

    # ImageNet-256 B/16: the no-gate config + the Tiny-IN offset keys
    def load_in(name):
        return yaml.safe_load(open(os.path.join(REPO_ROOT, "configs", "imagenet",
                                                f"jit-b16-spatial-nogate{name}-imagenet.yaml"),
                                   encoding="utf-8"))

    cfg_b, expect = load_in("-offset-class"), load_in("")
    offset_keys = {k: v for k, v in cfg_c["model"].items()
                   if k.startswith("global_") or k == "offset_bias"}
    assert offset_keys == dict(global_source="linear_class", global_len=0, global_start=4,
                               global_readback=False)
    expect["experiment"].update(name="jit-b16-spatial-imagenet-nogate-offset-class",
                                model="spatial_global")
    expect["model"].update(offset_keys)
    expect["checkpoint"]["output_dir"] = "experiments/imagenet/jit-b16-spatial-nogate-offset-class"
    assert cfg_b == expect
    torch.manual_seed(0)
    mt = bm_train(cfg_b)
    torch.manual_seed(0)
    me = bm_eval(cfg_b)
    sd_t, sd_e = mt.state_dict(), me.state_dict()
    assert list(sd_t) == list(sd_e) and all(torch.equal(sd_t[k], sd_e[k]) for k in sd_t)
    assert n_params(mt) == 118_576_164 + 8 * 768 * 768 == 123_294_756, n_params(mt)
    assert type(mt) is type(me) is JiTSpatialGlobal and mt.global_source == "linear_class"
    assert mt.global_len == mt.in_context_len == 0
    assert not any("incontext" in k for k in sd_t)                        # no token slots
    assert [type(b.mixer).__name__ for b in mt.blocks] == \
        ["StructureAwareSSM"] * 4 + ["SpatialOffsetSSM"] * 8
    x256, t1, y1 = torch.randn(1, 3, 256, 256), torch.rand(1), torch.randint(0, 1000, (1,))
    seen = []
    hooks = [b.register_forward_hook(
        lambda mod, args, out: seen.append((tuple(out.shape), maxdiff(out, args[0]))))
        for b in mt.blocks]
    with torch.no_grad():
        mt(x256, t1, y1)
        for h in hooks:
            h.remove()
        assert seen == [((1, 256, 768), 0.0)] * 12, seen
        perturb_zero_init(mt)
        me.load_state_dict(mt.state_dict(), strict=True)
        out_t = mt(x256, t1, y1)
        assert out_t.abs().sum() > 0 and maxdiff(out_t, me(x256, t1, y1)) == 0
    del mt, me, sd_t, sd_e
    print("H  jit-b16-spatial-nogate-offset-class-imagenet.yaml: the no-gate B/16 config + the "
          "Tiny-IN offset keys only; train == eval build_model, 123,294,756 params, no tokens, "
          "every block the identity at init (256 rows)")

# ═══ I. the diagnostic ══════════════════════════════════════════════════════
import importlib.util                                                         # noqa: E402
spec = importlib.util.spec_from_file_location(
    "measure_spatial_global", os.path.join(REPO_ROOT, "scripts", "measure_spatial_global.py"))
msg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msg)
torch.manual_seed(3)
images = torch.randn(NC, 2, 3, KW["input_size"], KW["input_size"])
lc = perturb_zero_init(perturb(offset_model(), 0.05)).eval()
res = msg.measure(lc, images, t_steps=3, batch_size=4)
tf = torch.from_numpy(res["time_frac"])
assert tf.shape == (NB, 3, NC + 1) and torch.isfinite(tf).all()
assert tf.max() <= 1e-12, tf.max()
for m in ("r_xe", "s_norm"):
    assert torch.isfinite(torch.from_numpy(res[m])).all(), m
cf = torch.from_numpy(res["class_frac"][:, :, :NC])
assert torch.isfinite(cf).all() and cf.min() > 0
for m in ("g_over_s", "tok_read"):
    assert torch.isnan(torch.from_numpy(res[m])).all(), m
print(f"I  diagnostic on linear_class: max time_frac {tf.max().item():.1e} (null included); "
      "r_xe, s_norm, class_frac finite (class_frac > 0); g_over_s / tok_read NaN")

print("\nALL CHECKS PASSED")
