"""
tests/test_spatial_embed_cond_cpu.py
====================================
CPU-only verification of the time-conditioned patch embedding of
JiT-S2-Spatial-Mamba (src/models/spatial_mamba.py::TimeCondPatchEmbed), two
mutually exclusive modifiers of the bottleneck patch embedder.

Notation: z = a flattened noisy patch (C*p*p, proj1's (C, p, p) order), B0 =
proj1 (no bias), U = proj2, t = the model's t_emb (y / c never fed).
  embed_tgate: h = g(t) * (B0 z), g(t) = 1 + W_g SiLU(t)   (W_g zero-init)
  embed_mix_k: a = (B0 z)^2, alpha = softmax(s(t) W_r a + b(t)) over K,
               s(t) = 1 + w_s SiLU(t), b(t) = W_b SiLU(t)  (w_s, W_b zero-init)
               h = B0 z + sum_k alpha_k dB_k z              (dB_k zero-init)
  e = U h. W_r ~ N(0, 0.01) from a private generator (EMBED_MIX_ROUTER_SEED).

Runs WITHOUT a GPU and WITHOUT mamba_ssm (reference selective scan stub).

Checks:
  A.  both flags off are bit-identical to the commit before the feature
      (pinned 69a2014; EMBED_COND_REFERENCE=<rev> overrides): same keys, init
      and RNG after construction, strict loading both ways, max|diff| == 0
      with every weight perturbed (gate off / on, in-context class tokens).
  B.  each flag on, at init, at the same seed as the flags-off model: same RNG
      after construction; every flags-off key present, in order, with an equal
      tensor, the new keys inside the x_embedder.* block; the new params'
      init (zeros; W_r == the private generator's draw, bias 0); with the
      shared weights perturbed identically the full output max|diff| == 0, and
      the embedder alone == the plain one under CPU bf16 autocast.
  C.  maths, float64: the embedder with every new param randomised == a naive
      per-patch transcription of the formulas (tgate; mix K = 4 and K = 1);
      the model passes exactly t_embedder(t) to the embedder (also with
      time_embed fno), and the embedder output does not move with y.
  D.  counts and wiring: +12,320 (tgate) / +26,633 (mix K = 4) at Tiny-IN
      widths and by formula on the small model; both build_models on both
      configs give the same tensors, 29,643,140 / 29,657,453 params, every
      shared tensor == the bneck32 model's at seed 42; each YAML is bneck32's
      with only the name and the one key changed; every new param gets a
      finite .grad at init, non-zero for t_gate / mix_delta once the shared
      weights are perturbed.
  E.  signatures and guards: tgate, mix4 and bneck32 refuse each other's
      checkpoints; a legacy bneck32 signature (without the two keys) matches
      bneck32 and is refused by tgate / mix4; both flags on, a non-bool
      embed_tgate and a negative / bool embed_mix_k raise.

scripts/measure_embed_cond.py (the diagnostic):
  F.  on the small model, both flags, every new param randomised (float64):
      g, rel_gain, P, var_g, var_P vs hand loops; the frequency centroid vs
      an explicit DFT double sum; spearman vs a hand average-rank formula
      (ties included); mix_alpha vs a per-patch hand softmax, and the output
      rebuilt from it == the module's forward exactly; usage, both entropies
      and alpha_var vs hand loops; cosines and norm ratios vs hand values;
      noisy(x, t, e, noise_scale) == the z Denoiser.forward feeds the net
      (sample_t fixed, same seed, noise_scale 2.0), bit for bit.
  G.  end to end on CPU: a small-model config per flag, a checkpoint written by
      save_checkpoint with its signature, 6 fake val PNGs; main() writes
      embed_diag.json (expected keys / shapes, finite) and every PNG; a
      both-off config is refused.

Run from the repo root:
    PYTHONPATH=. python tests/test_spatial_embed_cond_cpu.py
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
    import yaml
except ImportError as e:                                    # pragma: no cover
    print(f"SKIP (torch / pyyaml not importable here): {e}")
    sys.exit(0)


# ── stub mamba_ssm with a reference selective scan ───────────────────────────
def selective_scan_ref(u, delta, A, B, C, D=None, z=None,
                       delta_bias=None, delta_softplus=False,
                       return_last_state=False):
    """u: (b, d, l)  delta: (b, d, l)  A: (d, n)  B, C: (b, g, n, l) grouped."""
    ct = torch.float64 if u.dtype == torch.float64 else torch.float32
    b, d, l = u.shape
    delta = delta.to(ct)
    if delta_bias is not None:
        delta = delta + delta_bias[None, :, None].to(ct)
    if delta_softplus:
        delta = F.softplus(delta)
    u = u.to(ct)
    A = A.to(ct)
    rep = d // B.shape[1]
    Bf = B.to(ct).repeat_interleave(rep, dim=1)
    Cf = C.to(ct).repeat_interleave(rep, dim=1)
    h = u.new_zeros(b, d, A.shape[1])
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

from src.models.spatial_mamba import (                                       # noqa: E402
    JiTSpatialMamba, TimeCondPatchEmbed, EMBED_MIX_ROUTER_SEED)
from src.primitives import BottleneckPatchEmbed                              # noqa: E402
from src.utils import model_signature, check_model_signature                 # noqa: E402

KW = dict(input_size=16, patch_size=4, hidden_size=32, depth=4, num_classes=5,
          bottleneck_dim=8, gate=False, lpu="zero", sasf_dilations=(1, 2))
P, BD, DH = KW["patch_size"], KW["bottleneck_dim"], KW["hidden_size"]
ZD = 3 * P * P
BASE_CFG = "configs/tiny_imagenet/jit-s2-spatial-nogate-bneck32.yaml"
CONFIGS = {"tgate": ("configs/tiny_imagenet/jit-s2-spatial-nogate-bneck32-tgate.yaml",
                     {"embed_tgate": True}),
           "mix4": ("configs/tiny_imagenet/jit-s2-spatial-nogate-bneck32-mix4.yaml",
                    {"embed_mix_k": 4})}
BASE_PARAMS = 29_630_820
EXPECTED = {"tgate": 29_643_140, "mix4": 29_657_453}
DELTA = {"tgate": 12_320, "mix4": 26_633}
VARIANTS = {"tgate": dict(embed_tgate=True), "mix4": dict(embed_mix_k=4),
            "mix1": dict(embed_mix_k=1)}
NEW_KEYS = {
    "tgate": ["x_embedder.t_gate.weight", "x_embedder.t_gate.bias"],
    "mix": ["x_embedder.mix_delta", "x_embedder.mix_scale.weight", "x_embedder.mix_scale.bias",
            "x_embedder.mix_bias.weight", "x_embedder.mix_bias.bias",
            "x_embedder.mix_router.weight", "x_embedder.mix_router.bias"],
}


def new_keys(extra):
    return NEW_KEYS["tgate" if extra.get("embed_tgate") else "mix"]


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def maxdiff(a, b):
    return (a - b).abs().max().item()


def perturb(module, scale=0.05, seed=123, skip=()):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in module.named_parameters():
            if n not in skip:
                p.add_(scale * torch.randn(p.shape, generator=g, dtype=p.dtype))
    return module


def inputs(seed=7, B=3, dtype=torch.float32):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, 3, KW["input_size"], KW["input_size"], generator=g, dtype=dtype)
    t = torch.rand(B, generator=g, dtype=dtype)
    y = torch.randint(0, KW["num_classes"] + 1, (B,), generator=g)   # null class included
    return x, t, y


def build(cls=JiTSpatialMamba, seed=0, **extra):
    torch.manual_seed(seed)
    return cls(**dict(KW, **extra))


# ═══ A. flags off == the reference commit ═══════════════════════════════════
REF = os.environ.get("EMBED_COND_REFERENCE", "69a2014")
try:
    ref_src = subprocess.run(["git", "show", f"{REF}:src/models/spatial_mamba.py"],
                             cwd=REPO_ROOT, capture_output=True, check=True).stdout.decode("utf-8")
except Exception as e:                                      # pragma: no cover
    print(f"A  SKIPPED (git show {REF} failed: {e})")
    ref_src = None
if ref_src is not None:
    ref_mod = types.ModuleType("ref_spatial_mamba")
    exec(compile(ref_src, f"{REF}:src/models/spatial_mamba.py", "exec"), ref_mod.__dict__)
    x, t, y = inputs()
    cases = [dict(gate=False), dict(gate=True),
             dict(in_context_len=2, in_context_start=1, in_context_positions=[[0, 1], [2, 3]])]
    for extra in cases:
        ref = build(ref_mod.JiTSpatialMamba, **extra)
        rng_ref = torch.get_rng_state()
        new = build(embed_tgate=False, embed_mix_k=0, **extra)
        assert torch.equal(rng_ref, torch.get_rng_state()), extra
        assert type(new.x_embedder) is BottleneckPatchEmbed
        sd_r, sd_n = ref.state_dict(), new.state_dict()
        assert list(sd_r) == list(sd_n) and all(torch.equal(sd_r[k], sd_n[k]) for k in sd_r)
        perturb(ref, 0.1)
        new.load_state_dict(ref.state_dict(), strict=True)
        ref.load_state_dict(new.state_dict(), strict=True)
        with torch.no_grad():
            assert maxdiff(ref(x, t, y), new(x, t, y)) == 0, extra
    print(f"A  flags off == {REF}: same keys, init and RNG, strict both ways, max|diff| == 0 "
          "perturbed (gate off / on, in-context class tokens)")


# ═══ B. flags on at init == flags off ═══════════════════════════════════════
x, t, y = inputs()
for name, extra in VARIANTS.items():
    off = build()
    rng_off = torch.get_rng_state()
    on = build(**extra)
    assert torch.equal(rng_off, torch.get_rng_state()), f"{name}: the swap moved the RNG"
    assert isinstance(on.x_embedder, TimeCondPatchEmbed)
    sd_off, sd_on = off.state_dict(), on.state_dict()
    keys_off, keys_on = list(sd_off), list(sd_on)
    nk = new_keys(extra)
    # shared keys keep their order; the new ones sit inside the x_embedder.* block
    # (a raw Parameter, mix_delta, is listed before the module's submodules)
    assert [k for k in keys_on if k not in nk] == keys_off and sorted(set(keys_on) - set(keys_off)) == sorted(nk)
    pos = [i for i, k in enumerate(keys_on) if k.startswith("x_embedder.")]
    assert pos == list(range(pos[0], pos[0] + 3 + len(nk))), (name, keys_on)
    assert all(torch.equal(sd_off[k], sd_on[k]) for k in keys_off), name
    emb = on.x_embedder
    if extra.get("embed_tgate"):
        assert torch.count_nonzero(emb.t_gate.weight) == 0 and torch.count_nonzero(emb.t_gate.bias) == 0
        assert emb.t_gate.weight.shape == (BD, DH)
    else:
        K = extra["embed_mix_k"]
        for z in (emb.mix_delta, emb.mix_scale.weight, emb.mix_scale.bias,
                  emb.mix_bias.weight, emb.mix_bias.bias, emb.mix_router.bias):
            assert torch.count_nonzero(z) == 0
        assert emb.mix_delta.shape == (K, BD, ZD)
        g = torch.Generator().manual_seed(EMBED_MIX_ROUTER_SEED)
        expect = torch.empty(K, BD).normal_(0.0, 0.01, generator=g)
        assert torch.equal(emb.mix_router.weight, expect)
    # shared weights perturbed identically; the new ones stay at init
    perturb(off, 0.1)
    missing, unexpected = on.load_state_dict(off.state_dict(), strict=False)
    assert sorted(missing) == sorted(nk) and not unexpected
    with torch.no_grad():
        out_off, out_on = off(x, t, y), on(x, t, y)
        assert out_off.abs().max() > 0
        assert maxdiff(out_off, out_on) == 0, name
        with torch.autocast("cpu", dtype=torch.bfloat16):
            t_emb = on.t_embedder(t)
            e_off, e_on = off.x_embedder(x), on.x_embedder(x, t_emb)
        assert e_on.dtype == e_off.dtype == torch.bfloat16
        assert torch.equal(e_off, e_on), name
print("B  flags on at init (tgate, mix K 4, mix K 1): same RNG, flags-off keys in order with the "
      "new ones in the x_embedder.* block, shared tensors equal, zero-init / private-generator "
      "W_r; max|diff| == 0 perturbed, embedder == plain under bf16 autocast")


# ═══ C. maths vs a naive per-patch float64 transcription ════════════════════
def naive_embed(emb, x, t_emb):
    """Literal per-patch transcription of the formulas, float64."""
    B, C, Hh, Ww = x.shape
    gh, gw = Hh // P, Ww // P
    B0 = emb.proj1.weight.reshape(emb.proj1.out_channels, -1)    # (b, C*p*p)
    U = emb.proj2.weight.reshape(emb.proj2.out_channels, -1)     # (D, b)
    out = torch.empty(B, gh * gw, U.shape[0], dtype=x.dtype)
    for n in range(B):
        st = F.silu(t_emb[n])
        for i in range(gh):
            for j in range(gw):
                z = x[n, :, i * P:(i + 1) * P, j * P:(j + 1) * P].reshape(-1)
                u = B0 @ z
                if emb.tgate:
                    g = 1 + emb.t_gate.weight @ st + emb.t_gate.bias
                    h = g * u
                else:
                    a = u ** 2
                    s = 1 + emb.mix_scale.weight @ st + emb.mix_scale.bias          # (1,)
                    bt = emb.mix_bias.weight @ st + emb.mix_bias.bias              # (K,)
                    logits = s * (emb.mix_router.weight @ a + emb.mix_router.bias) + bt
                    alpha = torch.exp(logits - logits.max())
                    alpha = alpha / alpha.sum()
                    h = u.clone()
                    for k in range(emb.mix_k):
                        h = h + alpha[k] * (emb.mix_delta[k] @ z)
                out[n, i * gw + j] = U @ h + emb.proj2.bias
    return out


xd, td, yd = inputs(dtype=torch.float64)
for name, extra in VARIANTS.items():
    m = build(**extra).double()
    emb = m.x_embedder
    perturb(emb, 0.3, seed=5)               # every param, the new ones included
    t_emb = torch.randn(xd.shape[0], DH, dtype=torch.float64,
                        generator=torch.Generator().manual_seed(9))
    with torch.no_grad():
        got, want = emb(xd, t_emb), naive_embed(emb, xd, t_emb)
    assert maxdiff(got, want) < 1e-12, (name, maxdiff(got, want))
    if not extra.get("embed_tgate"):
        assert maxdiff(got, BottleneckPatchEmbed.forward(emb, xd)) > 1e-3   # really mixes

    # the model feeds exactly t_embedder(t), never y
    for te in ("sinusoidal", "fno"):
        mm = build(time_embed=te, **extra)                # fp32: the sinusoid is fp32
        perturb(mm.x_embedder, 0.3, seed=5)
        seen = []
        hk = mm.x_embedder.register_forward_hook(lambda mod, a, o: seen.append((a, o)))
        with torch.no_grad():
            mm(x, t, y)
            mm(x, t, (y + 1) % (KW["num_classes"] + 1))
            ref_t = mm.t_embedder(t)
        hk.remove()
        (a1, o1), (a2, o2) = seen
        assert len(a1) == 2 and torch.equal(a1[1], ref_t) and torch.equal(a2[1], ref_t), (name, te)
        assert torch.equal(o1, o2), (name, te)
print("C  embedder == naive per-patch float64 transcription (tgate, mix K 4, mix K 1; < 1e-12); "
      "the model passes t_embedder(t) (sinusoidal and fno) and y does not reach the embedder")


# ═══ D. counts, builders, configs, grads ═══════════════════════════════════
def load_build_model(rel):
    path = os.path.join(REPO_ROOT, rel)
    src = open(path, encoding="utf-8").read()
    fn = next(n for n in ast.parse(src).body
              if isinstance(n, ast.FunctionDef) and n.name == "build_model")
    ns = {}
    exec(compile(ast.Module([fn], []), path, "exec"), ns)
    return ns["build_model"]


def load_yaml(rel):
    return yaml.safe_load(open(os.path.join(REPO_ROOT, rel), encoding="utf-8"))


def refused(saved, cfg):
    try:
        check_model_signature({"model_signature": saved}, cfg)
    except ValueError:
        return True
    return False


# formula on the small model
base_n = n_params(build())
assert n_params(build(embed_tgate=True)) - base_n == DH * BD + BD
for K in (1, 4):
    assert n_params(build(embed_mix_k=K)) - base_n == \
        (DH + 1) + (DH * K + K) + (BD * K + K) + K * BD * ZD
assert 384 * 32 + 32 == DELTA["tgate"]
assert (384 + 1) + (384 * 4 + 4) + (32 * 4 + 4) + 4 * 32 * 192 == DELTA["mix4"]

bm_train = load_build_model("scripts/run_experiment.py")
bm_eval = load_build_model("scripts/evaluate.py")
cfg_base = load_yaml(BASE_CFG)
seed = cfg_base["experiment"]["seed"]
assert seed == 42
torch.manual_seed(seed)
m_base = bm_eval(cfg_base)
assert n_params(m_base) == BASE_PARAMS, n_params(m_base)
sd_base = m_base.state_dict()
cfgs = {}
for tag, (rel, keys) in CONFIGS.items():
    cfg = load_yaml(rel)
    expect = copy.deepcopy(cfg_base)
    expect["experiment"]["name"] = f"jit-s2-spatial-tinyin-nogate-bneck32-{tag}"
    expect["model"].update(keys)
    assert cfg == expect, f"{rel} differs from bneck32 beyond the name and {keys}"
    cfgs[tag] = cfg
    torch.manual_seed(seed)
    m_e = bm_eval(cfg)
    torch.manual_seed(seed)
    m_t = bm_train(cfg)
    sd_e, sd_t = m_e.state_dict(), m_t.state_dict()
    assert list(sd_e) == list(sd_t) and all(torch.equal(sd_e[k], sd_t[k]) for k in sd_e)
    assert isinstance(m_e.x_embedder, TimeCondPatchEmbed)
    assert n_params(m_e) == EXPECTED[tag] == BASE_PARAMS + DELTA[tag], n_params(m_e)
    assert all(torch.equal(sd_base[k], sd_e[k]) for k in sd_base), tag
    del m_e, m_t, sd_e, sd_t
del m_base, sd_base

# every new param gets a finite .grad at init (DDP); non-zero once the trunk is live
for name, extra in VARIANTS.items():
    for live in (False, True):
        m = build(**extra)
        nk = {k[len("x_embedder."):] for k in new_keys(extra)}
        if live:
            perturb(m, 0.1, skip={"x_embedder." + k for k in nk})
        m(x, t, y).square().mean().backward()
        for n, p in m.x_embedder.named_parameters():
            if n in nk:
                assert p.grad is not None and torch.isfinite(p.grad).all(), (name, n)
        if live:
            gp = (m.x_embedder.t_gate.weight if extra.get("embed_tgate")
                  else m.x_embedder.mix_delta)
            assert gp.grad.abs().max() > 0, name
print(f"D  +{DELTA['tgate']:,} (tgate) / +{DELTA['mix4']:,} (mix K 4), formula on the small model; "
      f"both build_models agree, {EXPECTED['tgate']:,} / {EXPECTED['mix4']:,} params, every "
      "bneck32 tensor equal at seed 42; YAMLs = bneck32 + name + one key; finite grads "
      "on every new param (t_gate / mix_delta non-zero with a live trunk)")


# ═══ E. signatures and guards ═══════════════════════════════════════════════
sig_b = model_signature(cfg_base)
sig_g, sig_m = model_signature(cfgs["tgate"]), model_signature(cfgs["mix4"])
assert sig_b["embed_tgate"] is False and sig_b["embed_mix_k"] == 0
assert sig_g["embed_tgate"] is True and sig_m["embed_mix_k"] == 4
for a, ca in ((sig_b, cfg_base), (sig_g, cfgs["tgate"]), (sig_m, cfgs["mix4"])):
    assert not refused(a, ca)
    for b, cb in ((sig_b, cfg_base), (sig_g, cfgs["tgate"]), (sig_m, cfgs["mix4"])):
        if a is not b:
            assert refused(a, cb), (a is sig_b, b is sig_b)
legacy = {k: v for k, v in sig_b.items() if k not in ("embed_tgate", "embed_mix_k")}
assert not refused(legacy, cfg_base)
assert refused(legacy, cfgs["tgate"]) and refused(legacy, cfgs["mix4"])


def raises(**extra):
    try:
        build(**extra)
    except AssertionError:
        return True
    return False


assert raises(embed_tgate=True, embed_mix_k=4)
assert raises(embed_tgate=1) and raises(embed_tgate="true")
assert raises(embed_mix_k=-1) and raises(embed_mix_k=True) and raises(embed_mix_k=2.0)
print("E  signatures: tgate / mix4 / bneck32 refuse each other, a legacy bneck32 signature "
      "matches bneck32 only; guards: both flags, non-bool tgate, negative / bool / float K raise")



# ═══ F. the diagnostic's metric functions vs hand float64 computations ══════
import math                                                                 # noqa: E402
import tempfile                                                             # noqa: E402
import json                                                                 # noqa: E402
from scripts import measure_embed_cond as med                               # noqa: E402
from src.train import Denoiser                                              # noqa: E402

torch.set_grad_enabled(False)          # hand loops read parameters as floats
TT = 7                                                                      # t values
te64 = torch.randn(TT, DH, dtype=torch.float64, generator=torch.Generator().manual_seed(11))

# tgate: gains, norms, power, variances
m = build(embed_tgate=True).double()
emb = m.x_embedder
perturb(emb, 0.3, seed=21)
res = med.tgate_metrics(emb, te64)
Wg, bg = emb.t_gate.weight.detach(), emb.t_gate.bias.detach()
B0 = emb.proj1.weight.detach().reshape(BD, -1)
U = emb.proj2.weight.detach().reshape(DH, BD)
for c in range(BD):
    nb0 = math.sqrt(sum(float(v) ** 2 for v in B0[c]))
    nu = math.sqrt(sum(float(v) ** 2 for v in U[:, c]))
    gs = []
    for i in range(TT):
        st = te64[i] / (1 + torch.exp(-te64[i]))                          # SiLU by hand
        gs.append(1 + float(sum(Wg[c, j] * st[j] for j in range(DH))) + float(bg[c]))
    mg = sum(gs) / TT
    for i in range(TT):
        assert abs(res["g"][c, i].item() - gs[i]) < 1e-12
        assert abs(res["rel_gain"][c, i].item() - gs[i] / mg) < 1e-12
        assert abs(res["power"][c, i].item() - gs[i] * nb0 * nu) < 1e-12
for i in range(TT):
    for key, M in (("var_g", res["g"]), ("var_P", res["power"])):
        col = [M[c, i].item() for c in range(BD)]
        mu = sum(col) / BD
        assert abs(res[key][i].item() - sum((v - mu) ** 2 for v in col) / BD) < 1e-12


# centroid: explicit DFT double sum
def hand_centroid(w):
    Cc, p, q = w.shape
    num = den = 0.0
    for ky in range(p):
        for kx in range(q):
            if ky == 0 and kx == 0:
                continue
            amp = 0.0
            for ch in range(Cc):
                acc = 0j
                for a in range(p):
                    for b in range(q):
                        acc += float(w[ch, a, b]) * complex(
                            math.cos(-2 * math.pi * (ky * a / p + kx * b / q)),
                            math.sin(-2 * math.pi * (ky * a / p + kx * b / q)))
                amp += abs(acc)
            fy = (ky if ky < p / 2 else ky - p) / p
            fx = (kx if kx < q / 2 else kx - q) / q
            r = math.sqrt(fy * fy + fx * fx)
            num += amp * r
            den += amp
    return num / den


for c in range(BD):
    assert abs(res["centroid"][c].item() - hand_centroid(emb.proj1.weight[c].detach())) < 1e-12, c


# spearman: hand average ranks (1 + #less + (#equal - 1) / 2), ties included
def hand_spearman(a, b):
    def rk(v):
        return [1 + sum(w < x for w in v) + (sum(w == x for w in v) - 1) / 2 for x in v]
    ra, rb = rk(a), rk(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    cov = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return cov / math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))


for i in range(TT):
    a = res["centroid"].tolist()
    b = res["power"][:, i].tolist()
    assert abs(res["spearman"][i].item() - hand_spearman(a, b)) < 1e-12
ta = [3.0, 1.0, 2.0, 2.0, 5.0, 1.0, 4.0]
tb = [1.0, 2.0, 2.0, 3.0, 1.0, 0.5, 9.0]
assert abs(med.spearman(torch.tensor(ta), torch.tensor(tb)) - hand_spearman(ta, tb)) < 1e-12
assert math.isnan(med.spearman(torch.ones(5), torch.arange(5.0)))

# mix: alpha (hand softmax + exact rebuild), stats, static
for K in (4, 1):
    m = build(embed_mix_k=K).double()
    emb = m.x_embedder
    perturb(emb, 0.3, seed=31)
    xb = torch.randn(3, 3, KW["input_size"], KW["input_size"], dtype=torch.float64,
                     generator=torch.Generator().manual_seed(12))
    tb_ = te64[:3]
    with torch.no_grad():
        alpha = med.mix_alpha(emb, xb, tb_)                                  # (3, 16, K)
        u = emb.proj1(xb)
        d = F.conv2d(xb, emb.mix_delta.view(K * BD, 3, P, P), stride=P)
        d = d.view(3, K, BD, *d.shape[2:])
        gw = KW["input_size"] // P
        al = alpha.reshape(3, gw, gw, K)
        h = u + torch.einsum("bhwk,bkchw->bchw", al, d)
        rebuilt = emb.proj2(h).flatten(2).transpose(1, 2)
        assert torch.equal(rebuilt, emb(xb, tb_)), K
    B0 = emb.proj1.weight.reshape(BD, -1)
    for n in range(3):
        st = tb_[n] / (1 + torch.exp(-tb_[n]))
        s_ = 1 + float(emb.mix_scale.weight[0] @ st) + float(emb.mix_scale.bias[0])
        for i in range(gw):
            for j in range(gw):
                zp = xb[n, :, i * P:(i + 1) * P, j * P:(j + 1) * P].reshape(-1)
                a_ = (B0 @ zp) ** 2
                lg = [s_ * (float(emb.mix_router.weight[k] @ a_) + float(emb.mix_router.bias[k]))
                      + float(emb.mix_bias.weight[k] @ st) + float(emb.mix_bias.bias[k])
                      for k in range(K)]
                mx = max(lg)
                ex = [math.exp(v - mx) for v in lg]
                for k in range(K):
                    assert abs(alpha[n, i * gw + j, k].item() - ex[k] / sum(ex)) < 1e-12

    st_ = med.alpha_stats(alpha)
    rows = alpha.reshape(-1, K).tolist()
    M_ = len(rows)
    use = [sum(r[k] for r in rows) / M_ for k in range(K)]
    Hp = sum(-sum(v * math.log(v) for v in r if v > 0) for r in rows) / M_
    Hu = -sum(v * math.log(v) for v in use if v > 0)
    var = [sum((r[k] - use[k]) ** 2 for r in rows) / M_ for k in range(K)]
    assert max(abs(st_["usage"][k].item() - use[k]) for k in range(K)) < 1e-12
    assert abs(st_["entropy_patch"].item() - Hp) < 1e-12
    assert abs(st_["entropy_usage"].item() - Hu) < 1e-12
    assert max(abs(st_["alpha_var"][k].item() - var[k]) for k in range(K)) < 1e-12

    ds = med.delta_stats(emb)
    flat = [emb.mix_delta[k].reshape(-1).tolist() for k in range(K)]
    nrm = [math.sqrt(sum(v * v for v in f)) for f in flat]
    nB0 = math.sqrt(sum(v * v for v in emb.proj1.weight.reshape(-1).tolist()))
    for a_i in range(K):
        assert abs(ds["norm_ratio"][a_i].item() - nrm[a_i] / nB0) < 1e-12
        for b_i in range(K):
            cs = sum(x * y for x, y in zip(flat[a_i], flat[b_i])) / (nrm[a_i] * nrm[b_i])
            assert abs(ds["cosine"][a_i, b_i].item() - cs) < 1e-12
    with torch.no_grad():
        emb.mix_delta[0].zero_()
    ds0 = med.delta_stats(emb)
    assert torch.isnan(ds0["cosine"][0]).all() and torch.isnan(ds0["cosine"][:, 0]).all()

# noisy == Denoiser.forward's z, bit for bit
net = build(embed_mix_k=4)
den = Denoiser(net=net, img_size=KW["input_size"], num_classes=KW["num_classes"],
               noise_scale=2.0).eval()
xn = torch.randn(4, 3, KW["input_size"], KW["input_size"], generator=torch.Generator().manual_seed(5))
t_fix = torch.tensor([0.1, 0.37, 0.5, 0.93])
den.sample_t = lambda n, device=None: t_fix.clone()
seen = []
hk = net.register_forward_pre_hook(lambda mod, a: seen.append(a[0].clone()))
torch.manual_seed(77)
with torch.no_grad():
    den(xn, torch.zeros(4, dtype=torch.long))
hk.remove()
torch.manual_seed(77)
e_unit = torch.randn_like(xn)
assert torch.equal(med.noisy(xn, t_fix.view(-1, 1, 1, 1), e_unit, 2.0), seen[0])
for i in range(4):     # the script's per-t scalar form gives the same values
    assert torch.equal(med.noisy(xn[i:i + 1], t_fix[i], e_unit[i:i + 1], 2.0), seen[0][i:i + 1])
print("F  diagnostic metrics == hand float64 computations: g / rel_gain / P / variances, DFT "
      "centroid, spearman (ties), alpha (hand softmax; rebuilt output == forward exactly), usage / "
      "entropies / alpha_var, cosines (NaN at a zero dB) and norm ratios; noisy == Denoiser.forward's "
      "z bit for bit (noise_scale 2.0)")
torch.set_grad_enabled(True)


# ═══ G. end to end on CPU ═══════════════════════════════════════════════════
# scripts/evaluate.py (and so the diagnostic) imports torchvision at the top.
try:
    import torchvision                                                      # noqa: F401
    HAVE_TV = True
except ImportError:
    HAVE_TV = False


def check_g():
    from PIL import Image
    from scripts.evaluate import build_model as bm_eval_mod
    from src.utils import save_checkpoint

    TINY_MODEL = dict(input_size=16, patch_size=4, hidden_size=32, depth=2, num_classes=5,
                      bottleneck_dim=8, sasf_dilations=[1, 2])
    with tempfile.TemporaryDirectory() as tmp:
        img_dir = os.path.join(tmp, "data", "val", "images")
        os.makedirs(img_dir)
        gimg = torch.Generator().manual_seed(3)
        for i in range(6):
            arr = (torch.rand(20, 20, 3, generator=gimg) * 255).to(torch.uint8).numpy()
            Image.fromarray(arr).save(os.path.join(img_dir, f"val_{i}.png"))

        def make(tag, keys):
            cfg = copy.deepcopy(cfg_base)
            cfg["experiment"]["name"] = f"tiny-{tag}"
            cfg["experiment"]["data_dir"] = os.path.join(tmp, "data")
            cfg["model"].update(TINY_MODEL)
            cfg["model"].update(keys)
            path = os.path.join(tmp, f"{tag}.yaml")
            with open(path, "w") as f:
                yaml.safe_dump(cfg, f, sort_keys=False)
            return cfg, path

        for tag, keys in (("tgate", {"embed_tgate": True}), ("mix", {"embed_mix_k": 3})):
            cfg, path = make(tag, keys)
            torch.manual_seed(0)
            net = bm_eval_mod(cfg)
            perturb(net, 0.2, seed=41)
            d = Denoiser(net=net, img_size=16, num_classes=5)
            d.init_ema()
            ck = os.path.join(tmp, f"{tag}.pt")
            save_checkpoint(ck, 3, 30, d, torch.optim.AdamW(net.parameters()), [], 0.0,
                            model_signature=model_signature(cfg), run_config=cfg)
            out = os.path.join(tmp, f"out_{tag}")
            res = med.main(["--config", path, "--checkpoint", ck, "--ema", "1", "--out_dir", out,
                            "--data_dir", os.path.join(tmp, "data"), "--n_images", "6",
                            "--batch_size", "4", "--device", "cpu"])
            with open(os.path.join(out, "embed_diag.json")) as f:
                js = json.load(f)
            meta = js["meta"]
            assert meta["epoch"] == 3 and len(meta["t"]) == 50 and 0 < min(meta["t"]) and max(meta["t"]) < 1
            if tag == "tgate":
                body = js["tgate"]
                assert meta["mode"] == "tgate" and meta["n_images"] is None
                assert torch.tensor(body["g"]).shape == (8, 50)
                for k in ("rel_gain", "power"):
                    assert torch.tensor(body[k]).shape == (8, 50)
                for k in ("var_g", "var_P", "spearman"):
                    assert torch.tensor(body[k]).shape == (50,)
                assert torch.tensor(body["centroid"]).shape == (8,)
                pngs = ("tgate_relgain_heatmap.png", "tgate_power_heatmap.png",
                        "tgate_variance.png", "tgate_spearman.png")
            else:
                body = js["mix"]
                assert meta["mode"] == "mix" and meta["K"] == 3 and meta["n_images"] == 6
                assert torch.tensor(body["usage"]).shape == (50, 3)
                assert torch.tensor(body["alpha_var"]).shape == (50, 3)
                assert torch.tensor(body["entropy_patch"]).shape == (50,)
                assert torch.tensor(body["cosine"]).shape == (3, 3)
                assert torch.allclose(torch.tensor(body["usage"], dtype=torch.float64).sum(-1),
                                      torch.ones(50, dtype=torch.float64))
                assert abs(body["log_k"] - math.log(3)) < 1e-12
                assert (torch.tensor(body["entropy_usage"]) <= math.log(3) + 1e-9).all()
                pngs = ("mix_usage.png", "mix_entropy.png", "mix_cosine.png")
            for k, v in body.items():
                assert torch.isfinite(torch.tensor(v, dtype=torch.float64)).all(), (tag, k)
            for png in pngs:
                assert os.path.getsize(os.path.join(out, png)) > 0, png

        cfg_off, path_off = make("off", {})
        try:
            med.main(["--config", path_off, "--checkpoint", "unused.pt", "--out_dir",
                      os.path.join(tmp, "out_off"), "--device", "cpu"])
            raise AssertionError("a both-off model was measured")
        except SystemExit as ex:
            assert "both off" in str(ex)
    print("G  measure_embed_cond.main end to end on CPU (tgate; mix K 3 on 6 fake val PNGs): "
          "embed_diag.json with the expected keys / shapes, finite; every PNG written; both-off refused")


if HAVE_TV:
    check_g()
else:
    print("G  SKIPPED: torchvision is not installed here (scripts/evaluate.py imports it); "
          "F covers every metric function")

print("\nALL CHECKS PASSED")
