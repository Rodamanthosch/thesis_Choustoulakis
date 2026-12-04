"""
tests/test_spatial_offset_bias_cpu.py
=====================================
CPU-only verification of offset_bias in JiT-S2-Spatial-Global
(src/models/spatial_global.py), for both offset sources:

    s_l = g_l(input) + b_l,   g_l = offset_proj[k] (W_l SiLU(.)),
    input c = t_emb + y_emb (global_source linear) | y_emb (linear_class),

b_l = offset_bias[k], a raw zero-init (d_inner,) Parameter per block
global_start .. depth-1, added in the generator's dtype; the anchor (before
SASF) and everything else are unchanged.

Runs WITHOUT a GPU and WITHOUT mamba_ssm (reference selective scan stub, kept
in float64 when fed float64). TimestepEmbedder builds its sinusoid in fp32, so
for the float64 proofs this test casts it to the MLP's dtype (a no-op in fp32).

Checks:
  A.  offset_bias false (the default) is bit-identical to the commit before
      this feature (pinned 5e83e4d; OFFSET_BIAS_REFERENCE=<rev> overrides) for
      linear and linear_class (gate off / on) and the token source (write-only):
      same keys, init and RNG, strict loading both ways, max|diff| == 0 with
      every weight perturbed, the frozen forwards included.
  B.  offset_bias true at zero-init IS JiTSpatialMamba (both sources, gate off /
      on): same RNG and shared weights at the same seed, the no-bias model's
      keys in the same order followed by offset_bias.*, biases zero, max|diff|
      == 0 with the baseline's weights transplanted.
  C.  every b_l (and every other parameter) has .grad at init (DDP) and a
      non-zero .grad after perturbing the zero-init weights.
  D.  with bias == the no-bias model fed s + b: the offset each mixer receives
      == the no-bias model's (same weights) + b_l, and the bias model's
      forward == the no-bias _forward_global on g + b (max|diff| == 0).
  E.  parameter count: + (depth - start) * d_inner over the no-bias model;
      b_l is 1-D and add_weight_decay puts it in the no-decay group; guards
      (tokens + bias, non-bool).
  F.  freeze, float64: the all / class (and time, linear) tables and frozen
      forwards == naive loops over g_l + b_l; linear_class "all" == b_l +
      mean_y W_l SiLU(y_emb) computed directly; linear_class "time" raises.
  G.  both build_models on jit-s2-spatial-nogate-offset-class-bias.yaml: train
      == eval, 30,868,836 params; the signature carries offset_bias: the bias
      config refuses the offset-class signature (with or without the key) and
      the offset-class config refuses the bias signature; an offset-class
      signature saved before the key still matches its own config.
  H.  scripts/measure_spatial_global.py: b_over_s == ||b_l|| / ||s_l|| computed
      directly; finite with a bias, NaN without one and for the token source.

Run from the repo root:
    PYTHONPATH=. python tests/test_spatial_offset_bias_cpu.py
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
from src.models.spatial_global import SpatialOffsetSSM, JiTSpatialGlobal    # noqa: E402
from src.primitives import TimestepEmbedder                                  # noqa: E402
from src.utils import add_weight_decay                                       # noqa: E402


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
D_INNER = KW["hidden_size"]                              # expand 1
PM, PS = -0.8, 0.8
NODES = 5
Bsz = 3
SOURCES = ("linear", "linear_class")
BIAS_KEYS = {f"offset_bias.{k}" for k in range(NB)}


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
    """Only the adaLN-Zero / LPU-zero / zero-output / offset weights and biases
    (what makes the init gradients 0)."""
    with torch.no_grad():
        mods = [blk.adaLN_modulation[-1] for blk in model.blocks]
        mods += [model.final_layer.adaLN_modulation[-1], model.final_layer.linear]
        mods += [c for blk in model.blocks for c in (getattr(blk, "cpe1", None),
                                                     getattr(blk, "cpe2", None)) if c is not None]
        mods += list(getattr(model, "offset_proj", []))
        if hasattr(model, "offset_bias"):
            mods.append(model.offset_bias)
        for mod in mods:
            for p in mod.parameters():
                p.add_(scale * torch.randn_like(p))
    return model


def offset_model(source="linear_class", bias=True, seed=0, cls=JiTSpatialGlobal, **extra):
    torch.manual_seed(seed)
    kw = dict(KW, **extra, global_len=0, global_start=START, global_readback=False,
              global_source=source)
    if bias is not None:                    # None: the reference class has no such kwarg
        kw["offset_bias"] = bias
    return cls(**kw)


def tokens_model(seed=0, cls=JiTSpatialGlobal):
    torch.manual_seed(seed)
    return cls(**KW, global_len=3, global_start=START, global_readback=False)


def inputs(dtype=torch.float32, seed=7, B=Bsz):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, 3, KW["input_size"], KW["input_size"], generator=g).to(dtype)
    t = torch.rand(B, generator=g)
    y = torch.randint(0, NC + 1, (B,), generator=g)        # null class included
    return x, t, y


def gen_input(model, t, y):
    ye = model.y_embedder(y)
    return ye if model.global_source == "linear_class" else model.t_embedder(t) + ye


def direct_g(model, t, y):
    """offset_proj_k(SiLU(input)) without the bias: (B, NB, d)."""
    with torch.no_grad():
        inp = gen_input(model, t, y)
        return torch.stack([g(inp) for g in model.offset_proj], dim=1)


def bias_stack(model):
    return torch.stack(list(model.offset_bias)).detach()                     # (NB, d)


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


def strip_bias(sd):
    return {k: v for k, v in sd.items() if not k.startswith("offset_bias.")}


# ═══ A. offset_bias false: bit-identical to the reference commit ════════════
REF = os.environ.get("OFFSET_BIAS_REFERENCE", "5e83e4d")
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
    builds = [("tokens write-only", lambda c, b: tokens_model(cls=c), ())]
    for src in SOURCES:
        for gate in (False, True):
            modes = ("all", "class", "time") if src == "linear" else ("all", "class")
            builds.append((f"{src} gate={gate}",
                           lambda c, b, src=src, gate=gate: offset_model(src, b, cls=c, gate=gate),
                           modes))
    for name, build, modes in builds:
        ref = build(ref_mod.JiTSpatialGlobal, None)
        rng_ref = torch.get_rng_state()
        new = build(JiTSpatialGlobal, False)
        assert torch.equal(rng_ref, torch.get_rng_state()), name
        sd_r, sd_n = ref.state_dict(), new.state_dict()
        assert list(sd_r) == list(sd_n) and all(torch.equal(sd_r[k], sd_n[k]) for k in sd_r), name
        perturb(ref, 0.1)
        new.load_state_dict(ref.state_dict(), strict=True)
        ref.load_state_dict(new.state_dict(), strict=True)
        with torch.no_grad():
            assert maxdiff(ref(x, t, y), new(x, t, y)) == 0, name
            for mode in modes:
                ref.set_global_freeze(mode, P_mean=PM, P_std=PS, n_nodes=NODES)
                new.set_global_freeze(mode, P_mean=PM, P_std=PS, n_nodes=NODES)
                assert maxdiff(ref(x, t, y), new(x, t, y)) == 0, (name, mode)
                ref.set_global_freeze(None)
                new.set_global_freeze(None)
    print(f"A  offset_bias false == {REF} for linear / linear_class (gate off / on) and tokens "
          "write-only: same keys, init and RNG, strict both ways, max|diff| == 0 perturbed, "
          "frozen forwards included")

# ═══ B. bias at zero-init IS the no-gate baseline ═══════════════════════════
x, t, y = inputs()
for src in SOURCES:
    for gate in (False, True):
        nob = offset_model(src, False, gate=gate)
        torch.manual_seed(0)
        base = JiTSpatialMamba(**dict(KW, gate=gate))
        rng_base = torch.get_rng_state()
        wb = offset_model(src, True, gate=gate)
        assert torch.equal(rng_base, torch.get_rng_state()), "the bias build moved the RNG"
        sd_b, sd_w, sd_n = base.state_dict(), wb.state_dict(), nob.state_dict()
        assert list(sd_w)[:len(sd_n)] == list(sd_n) and set(sd_w) - set(sd_n) == BIAS_KEYS
        assert all(torch.equal(sd_n[k], sd_w[k]) for k in sd_n)
        assert set(sd_b) <= set(sd_w) and all(torch.equal(sd_b[k], sd_w[k]) for k in sd_b)
        assert all(torch.count_nonzero(b) == 0 for b in wb.offset_bias)
        assert all(b.shape == (D_INNER,) and b.dtype == torch.float32 for b in wb.offset_bias)
        perturb(base, 0.1)
        missing, unexpected = wb.load_state_dict(base.state_dict(), strict=False)
        assert not unexpected and set(missing) == \
            {f"offset_proj.{k}.weight" for k in range(NB)} | BIAS_KEYS
        with torch.no_grad():
            assert maxdiff(base(x, t, y), wb(x, t, y)) == 0, (src, gate)
print("B  offset_bias at zero-init: same RNG and shared weights as JiTSpatialMamba and the "
      "no-bias model (its keys first, then offset_bias.*), biases zero fp32 (d_inner,), "
      "max|diff| == 0 transplanted (linear / linear_class, gate off / on)")

# ═══ C. no dead parameters ══════════════════════════════════════════════════
for src in SOURCES:
    for perturbed in (False, True):
        wb = offset_model(src, True)
        if perturbed:
            perturb_zero_init(wb)
        wb(*inputs()).square().mean().backward()
        for name, p in wb.named_parameters():
            if not p.requires_grad:                 # the fixed sin-cos pos_embed
                continue
            assert p.grad is not None, (src, name)
            if perturbed:
                assert p.grad.abs().sum() > 0, (src, name)
print("C  offset_bias: every b_l (and every other parameter) has .grad at init (DDP), "
      "non-zero after perturbing the zero-init weights (both sources)")

# ═══ D. with bias == no-bias fed s + b ══════════════════════════════════════
x, t, y = inputs()
for src in SOURCES:
    wb = perturb(offset_model(src, True), 0.1)
    nob = offset_model(src, False)
    nob.load_state_dict(strip_bias(wb.state_dict()), strict=True)
    b = bias_stack(wb)
    assert b.abs().sum() > 0
    s_w, s_n = hooked_sources(wb, x, t, y), hooked_sources(nob, x, t, y)
    assert maxdiff(s_w, s_n + b) == 0 and maxdiff(s_n, direct_g(wb, t, y)) == 0, src
    with torch.no_grad():
        assert maxdiff(wb(x, t, y), nob._forward_global(x, t, y, s_n + b)) == 0, src
        xs = torch.randn(2, HW, KW["hidden_size"])
        for i in range(START, KW["depth"]):     # the mixer is shared: s + b in, same out
            assert maxdiff(wb.blocks[i].mixer(xs, GRID, GRID, s_w[:2, i - START]),
                           nob.blocks[i].mixer(xs, GRID, GRID, s_n[:2, i - START] + b[i - START])) == 0
print("D  offset_bias: each mixer receives the no-bias offset + b_l, and the forward == the "
      "no-bias _forward_global on g + b (max|diff| == 0, both sources)")

# ═══ E. counts, weight decay, guards ════════════════════════════════════════
for src in SOURCES:
    wb, nob = offset_model(src, True), offset_model(src, False)
    assert n_params(wb) - n_params(nob) == NB * D_INNER
    groups = add_weight_decay(wb, weight_decay=0.05)
    no_decay = {id(p) for p in groups[0]["params"]}
    assert all(id(b) in no_decay for b in wb.offset_bias)
    assert all(id(g.weight) not in no_decay for g in wb.offset_proj)
bad = [dict(global_source="tokens", global_len=3), dict(offset_bias="yes"),
       dict(offset_bias=1)]
for kw in bad:
    args = dict(KW, global_len=0, global_start=START, global_readback=False,
                global_source="linear_class", offset_bias=True)
    args.update(kw)
    try:
        JiTSpatialGlobal(**args)
    except (AssertionError, ValueError):
        continue
    raise AssertionError(f"guard missing for {kw}")
print(f"E  offset_bias: + {NB * D_INNER} = (depth - start) * d_inner params; b_l in the "
      f"no-decay group, W_l not; {len(bad)} bad settings raise")


# ═══ F. freeze (float64) ════════════════════════════════════════════════════
def check_freeze(model):
    src = model.global_source
    b = bias_stack(model).double()

    def single(tv, yy):
        return direct_g(model, torch.tensor([tv]), torch.tensor([yy]))[0].double() + b

    ts, ws = logit_normal_nodes(PM, PS, NODES)
    per_y = []
    for yy in range(NC + 1):
        acc = 0
        for t_i, w_i in zip(ts.tolist(), ws.tolist()):
            acc = acc + w_i * single(t_i, yy)
        per_y.append(acc)
    time_tab = torch.stack(per_y)
    all_tab = time_tab[:NC].mean(0)

    def class_row(tv):
        return torch.stack([single(tv, yy) for yy in range(NC)]).mean(0)

    x, _, _ = inputs(torch.float64, B=4)
    t4 = torch.tensor([0.3, 0.3, 0.7, 0.7])
    y4 = torch.tensor([0, 2, 2, NC])
    c4 = model.t_embedder(t4) + model.y_embedder(y4)
    worst = 0.0
    modes = ("all", "class", "time") if src == "linear" else ("all", "class")
    with torch.no_grad():
        plain = model(x, t4, y4)
        for mode in modes:
            model.set_global_freeze(mode, P_mean=PM, P_std=PS, n_nodes=NODES)
            got = model._frozen_sources(c4, t4, y4)
            if mode == "all":
                worst = max(worst, maxdiff(model.global_freeze["tables"]["S"], all_tab))
                want = all_tab.expand(4, *all_tab.shape)
            elif mode == "time":
                worst = max(worst, maxdiff(model.global_freeze["tables"]["S"], time_tab))
                want = time_tab[y4]
            else:
                want = torch.stack([class_row(float(tv)) for tv in t4])
            worst = max(worst, maxdiff(got, want))
            out = model(x, t4, y4)
            model.set_global_freeze(None)
            worst = max(worst, maxdiff(out, model._forward_global(x, t4, y4, want)))
        assert torch.equal(model(x, t4, y4), plain)
        if src == "linear_class":
            # all == b_l + mean_y W_l SiLU(y_emb), no quadrature
            ye = model.y_embedder(torch.arange(NC))
            closed = b + torch.stack([g(ye) for g in model.offset_proj], dim=1).mean(0)
            model.set_global_freeze("all", P_mean=PM, P_std=PS, n_nodes=NODES)
            worst = max(worst, maxdiff(model.global_freeze["tables"]["S"], closed))
            model.set_global_freeze(None)
            try:
                model.set_global_freeze("time", P_mean=PM, P_std=PS, n_nodes=NODES)
            except AssertionError:
                pass
            else:
                raise AssertionError("linear_class + bias accepted the time freeze")
    assert worst <= 1e-12, (src, worst)
    return worst


for src in SOURCES:
    m64 = perturb_zero_init(perturb(offset_model(src, True), 0.05)).double()
    w = check_freeze(m64)
    print(f"F  {src} + bias: freeze tables and frozen forwards == naive float64 loops over "
          f"g_l + b_l (max|diff| {w:.1e})"
          + ("; all == b_l + mean_y W_l SiLU(y_emb); time raises" if src == "linear_class"
             else "; all / class / time"))

# ═══ G. both build_models, signatures ═══════════════════════════════════════
try:
    import yaml                                             # noqa: E402
except ImportError as e:                                    # pragma: no cover
    print(f"G  SKIPPED (pyyaml not importable here: {e})")
    yaml = None


def load_build_model(rel):
    path = os.path.join(REPO_ROOT, rel)
    src = open(path, encoding="utf-8").read()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "build_model")
    ns = {}
    exec(compile(ast.Module([fn], []), path, "exec"), ns)
    return ns["build_model"]


def refused(saved, cfg):
    try:
        check_model_signature({"model_signature": saved}, cfg)
    except ValueError:
        return True
    return False


if yaml is not None:
    from src.utils import model_signature, check_model_signature
    bm_train = load_build_model("scripts/run_experiment.py")
    bm_eval = load_build_model("scripts/evaluate.py")

    def load_cfg(name):
        return yaml.safe_load(open(os.path.join(REPO_ROOT, "configs", "tiny_imagenet",
                                                f"jit-s2-spatial-nogate-{name}.yaml"),
                                   encoding="utf-8"))

    torch.manual_seed(0)
    x64 = torch.randn(1, 3, 64, 64)
    t64, y64 = torch.rand(1), torch.randint(0, 200, (1,))
    want = {"offset-class-bias": (30_868_836, True), "offset-class": (30_865_764, False),
            "offset-linear": (30_865_764, False)}
    for name, (n_want, has_bias) in want.items():
        cfg = load_cfg(name)
        torch.manual_seed(0)
        mt = bm_train(cfg)
        torch.manual_seed(0)
        me = bm_eval(cfg)
        sd_t, sd_e = mt.state_dict(), me.state_dict()
        assert list(sd_t) == list(sd_e) and all(torch.equal(sd_t[k], sd_e[k]) for k in sd_t)
        assert n_params(mt) == n_want, (name, n_params(mt))
        assert mt.offset_bias_on is has_bias and hasattr(mt, "offset_bias") is has_bias
        perturb_zero_init(mt)
        me.load_state_dict(mt.state_dict(), strict=True)
        with torch.no_grad():
            assert maxdiff(mt(x64, t64, y64), me(x64, t64, y64)) == 0, name
    cfg_b, cfg_c = load_cfg("offset-class-bias"), load_cfg("offset-class")
    sig_b, sig_c = model_signature(cfg_b), model_signature(cfg_c)
    assert sig_b["offset_bias"] is True and sig_c["offset_bias"] is False
    assert {k for k in sig_b if sig_b[k] != sig_c[k]} == {"offset_bias"}
    old_c = {k: v for k, v in sig_c.items() if k != "offset_bias"}     # saved at 5e83e4d
    assert check_model_signature({"model_signature": sig_b}, cfg_b) is True
    assert check_model_signature({"model_signature": old_c}, cfg_c) is True
    assert refused(sig_c, cfg_b) and refused(old_c, cfg_b) and refused(sig_b, cfg_c)
    print("G  jit-s2-spatial-nogate-offset-class-bias.yaml: train == eval build_model, "
          "30,868,836 params (offset-class / -linear unchanged at 30,865,764); signatures "
          "differ only in offset_bias; bias <-> no-bias refused both ways, an offset-class "
          "signature without the key still matches its own config")

# ═══ H. the diagnostic ══════════════════════════════════════════════════════
import importlib.util                                                         # noqa: E402
spec = importlib.util.spec_from_file_location(
    "measure_spatial_global", os.path.join(REPO_ROOT, "scripts", "measure_spatial_global.py"))
msg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(msg)
assert "b_over_s" in msg.PER_SAMPLE
wb = perturb_zero_init(perturb(offset_model("linear_class", True), 0.05)).eval()
mx = wb.blocks[START + 1].mixer
xm = torch.randn(2, HW, KW["hidden_size"])
s = torch.randn(2, D_INNER)
b = wb.offset_bias[1]
with torch.no_grad():
    got = msg.block_metrics(mx, xm, GRID, GRID, s=s, b=b)[0]["b_over_s"]
    assert torch.allclose(got, b.double().norm() / s.double().norm(dim=-1), rtol=1e-12)
    assert torch.isnan(msg.block_metrics(mx, xm, GRID, GRID, s=s)[0]["b_over_s"]).all()
torch.manual_seed(3)
images = torch.randn(NC, 2, 3, KW["input_size"], KW["input_size"])
res = msg.measure(wb, images, t_steps=2, batch_size=4)
bo = torch.from_numpy(res["b_over_s"])
assert bo.shape == (NB, 2, NC + 1) and torch.isfinite(bo).all() and (bo > 0).all()
assert res["time_frac"].max() <= 1e-12                          # linear_class: still no t
for model in (perturb_zero_init(perturb(offset_model("linear_class", False), 0.05)).eval(),
              perturb_zero_init(perturb(tokens_model(), 0.05)).eval()):
    r = msg.measure(model, images, t_steps=2, batch_size=4)
    assert torch.isnan(torch.from_numpy(r["b_over_s"])).all()
print("H  diagnostic: b_over_s == ||b_l|| / ||s_l|| directly; finite and > 0 with a bias "
      "(time_frac still ~0 for linear_class), NaN without one and for the token source")

print("\nALL CHECKS PASSED")
