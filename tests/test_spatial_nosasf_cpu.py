"""
tests/test_spatial_nosasf_cpu.py
================================
CPU proofs for spatial_mamba's `state_fusion` flag ("sasf" default | "none":
no StateFusion, h = the raw scan states, i.e. ONE row-major Mamba-1 scan) and
the Tiny-IN config jit-s2-spatial-nogate-nolpu-nosasf.yaml.

  A.  state_fusion "sasf" == the reference commit (pinned bd207b6;
      NOSASF_REFERENCE=<rev> overrides), from `git show <rev>:`: same keys,
      init and RNG, strict loading both ways, max|diff| == 0 with every weight
      perturbed (gate off / on, lpu zero, in-context tokens, aux tokens,
      d_state 2 shared / per_state, sasf_can).
  B.  "none" at the same seed: the keys are the sasf model's minus exactly
      blocks.*.mixer.state_fusion.*, in order; every shared tensor and the RNG
      state after construction are equal; the parameter difference is the
      SASF count (small model by formula; Tiny-IN 124,452 -> 29,469,504).
  C.  the "none" mixer (perturbed, float64, rectangular 3x5 grid) == a naive
      per-step transcription of one row-major Mamba-1 scan,
        h_t = exp(dt_t A) h_{t-1} + dt_t B_t u_t,  y_t = C_t h_t + D u_t,
      dt = softplus(dt_proj(dt_r) + bias), then LayerNorm + out_proj
      (d_state 1, and d_state 2 shared: y[c] = sum_n C[n] h[c, n] + D u);
      it differs from the sasf mixer on the same weights.
  D.  guards: none + sasf_can, none + per_state, unknown modes raise.
  E.  both build_models on the nolpu and nosasf configs (same state_dict at
      seed 42); the YAML is nolpu + name + output_dir + state_fusion;
      signatures: nolpu and nosasf refuse each other, a legacy nolpu signature
      (without the key) matches nolpu and is refused by nosasf.
  F.  "none": finite forward + backward, every parameter gets a finite .grad
      (with and without in-context tokens), the mixer's non-zero when live.

Run from the repo root:
    PYTHONPATH=. python tests/test_spatial_nosasf_cpu.py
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

from src.models.spatial_mamba import JiTSpatialMamba, StructureAwareSSM     # noqa: E402
from src.utils import model_signature, check_model_signature                 # noqa: E402

KW = dict(input_size=16, patch_size=4, hidden_size=32, depth=4, num_classes=5,
          bottleneck_dim=8, gate=False, lpu="none", sasf_dilations=(1, 2))
BASE_CFG = "configs/tiny_imagenet/jit-s2-spatial-nogate-nolpu.yaml"
NEW_CFG = "configs/tiny_imagenet/jit-s2-spatial-nogate-nolpu-nosasf.yaml"
BASE_PARAMS, NEW_PARAMS, SASF_PARAMS = 29_593_956, 29_469_504, 124_452


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def maxdiff(a, b):
    return (a - b).abs().max().item()


def perturb(module, scale=0.05, seed=123):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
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


def is_sasf_key(k):
    return ".mixer.state_fusion." in k


TOKENS = dict(in_context_len=2, in_context_start=1, in_context_positions=[[0, 1], [2, 3]])
x, t, y = inputs()


# ═══ A. state_fusion "sasf" == the reference commit ══════════════════════════
REF = os.environ.get("NOSASF_REFERENCE", "bd207b6")
try:
    ref_src = subprocess.run(["git", "show", f"{REF}:src/models/spatial_mamba.py"],
                             cwd=REPO_ROOT, capture_output=True, check=True).stdout.decode("utf-8")
except Exception as e:                                      # pragma: no cover
    print(f"A  SKIPPED (git show {REF} failed: {e})")
    ref_src = None
if ref_src is not None:
    ref_mod = types.ModuleType("ref_spatial_mamba")
    exec(compile(ref_src, f"{REF}:src/models/spatial_mamba.py", "exec"), ref_mod.__dict__)
    cases = [dict(), dict(gate=True), dict(lpu="zero"), TOKENS,
             dict(aux_tokens="swap", aux_tokens_start=1),
             dict(d_state=2), dict(d_state=2, sasf_state_kernels="per_state"),
             dict(sasf_can=True, dwconv_can=True)]
    for extra in cases:
        ref = build(ref_mod.JiTSpatialMamba, **extra)
        rng_ref = torch.get_rng_state()
        new = build(state_fusion="sasf", **extra)
        assert torch.equal(rng_ref, torch.get_rng_state()), extra
        default = build(**extra)
        sd_r, sd_n, sd_d = ref.state_dict(), new.state_dict(), default.state_dict()
        assert list(sd_r) == list(sd_n) == list(sd_d), extra
        assert all(torch.equal(sd_r[k], sd_n[k]) and torch.equal(sd_r[k], sd_d[k]) for k in sd_r)
        perturb(ref, 0.1)
        new.load_state_dict(ref.state_dict(), strict=True)
        ref.load_state_dict(new.state_dict(), strict=True)
        with torch.no_grad():
            out = ref(x, t, y)
            assert out.abs().max() > 0
            assert maxdiff(out, new(x, t, y)) == 0, extra
    print(f"A  state_fusion sasf == {REF}: same keys, init and RNG, strict both ways, max|diff| "
          f"== 0 perturbed ({len(cases)} cases: gate off / on, lpu zero, class tokens, aux tokens, "
          "d_state 2 shared / per_state, CAN)")


# ═══ B. "none" at the same seed ═════════════════════════════════════════════
d_inner, n_dil = KW["hidden_size"], len(KW["sasf_dilations"])
for extra in (dict(), dict(gate=True, lpu="zero"), TOKENS, dict(d_state=2)):
    sasf = build(**extra)
    rng_sasf = torch.get_rng_state()
    none = build(state_fusion="none", **extra)
    assert torch.equal(rng_sasf, torch.get_rng_state()), extra
    assert all(b.mixer.state_fusion is None and b.mixer.state_fusion_mode == "none"
               for b in none.blocks)
    sd_s, sd_n = sasf.state_dict(), none.state_dict()
    gone = [k for k in sd_s if is_sasf_key(k)]
    assert len(gone) == KW["depth"] * (n_dil + 1), gone           # kernels.j + alpha
    assert [k for k in sd_s if not is_sasf_key(k)] == list(sd_n), extra
    assert all(torch.equal(sd_s[k], sd_n[k]) for k in sd_n), extra
    assert n_params(sasf) - n_params(none) == KW["depth"] * (n_dil * d_inner * 9 + n_dil)
    # the same shared weights, perturbed: none really drops SASF
    perturb(sasf, 0.1)
    none.load_state_dict({k: v for k, v in sasf.state_dict().items() if not is_sasf_key(k)},
                         strict=True)
    with torch.no_grad():
        assert maxdiff(sasf(x, t, y), none(x, t, y)) > 1e-4, extra
print("B  none: same RNG, keys = sasf's minus blocks.*.mixer.state_fusion.* in order, every "
      "shared tensor equal, -depth*(n_dil*9*d_inner + n_dil) params; output differs from sasf "
      "on the same perturbed weights")


# ═══ C. the "none" mixer == a naive one-scan Mamba-1 transcription ══════════
def naive_mixer(m, xin, H, W):
    """Per-step float64 transcription of in_proj -> DWConv + SiLU -> one
    row-major Mamba-1 scan (h_t = exp(dt_t A) h_{t-1} + dt_t B_t u_t,
    y_t = C_t h_t + D u_t) -> LayerNorm -> out_proj. No gate."""
    Bsz, L, _ = xin.shape
    d, N, R = m.d_inner, m.d_state, m.dt_rank
    u = xin @ m.in_proj.weight.T                                         # (B, L, d)
    u = u.view(Bsz, H, W, d).permute(0, 3, 1, 2)
    u = F.silu(F.conv2d(u, m.conv2d.weight, m.conv2d.bias, padding=m.d_conv // 2, groups=d))
    u = u.reshape(Bsz, d, L).transpose(1, 2)                            # row-major (B, L, d)
    # A and the dt bias are handed to the scan in float32, as the module does
    A = -torch.exp(m.A_logs.float()).double()                           # (d, N)
    bias = m.dt_projs_bias.float().double()
    out = torch.empty(Bsz, L, d, dtype=torch.float64)
    for b in range(Bsz):
        h = torch.zeros(d, N, dtype=torch.float64)
        for i in range(L):
            ui = u[b, i]
            xdbl = m.x_proj_weight @ ui
            dt_r, Bt, Ct = xdbl[:R], xdbl[R:R + N], xdbl[R + N:]
            dt = F.softplus(m.dt_projs_weight @ dt_r + bias)            # (d,)
            for c in range(d):
                for n in range(N):
                    h[c, n] = torch.exp(dt[c] * A[c, n]) * h[c, n] + dt[c] * Bt[n] * ui[c]
            out[b, i] = (h * Ct[None]).sum(-1) + m.Ds * ui
    y = F.layer_norm(out, (d,), m.out_norm.weight, m.out_norm.bias, m.out_norm.eps)
    return y @ m.out_proj.weight.T


H, W = 3, 5
xm = torch.randn(2, H * W, 16, dtype=torch.float64, generator=torch.Generator().manual_seed(3))
for N in (1, 2):
    mk = dict(d_model=16, d_state=N, gate=False, dilations=(1, 2))
    torch.manual_seed(1)
    mixer = StructureAwareSSM(state_fusion="none", **mk).double()
    perturb(mixer, 0.2, seed=11)
    assert mixer.state_fusion is None and not any("state_fusion" in k for k in mixer.state_dict())
    with torch.no_grad():
        got, want = mixer(xm, H, W), naive_mixer(mixer, xm, H, W)
    assert maxdiff(got, want) < 1e-12, (N, maxdiff(got, want))
    torch.manual_seed(1)
    with_sasf = StructureAwareSSM(**mk).double()
    missing, unexpected = with_sasf.load_state_dict(mixer.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("state_fusion.") for k in missing)
    with torch.no_grad():
        assert maxdiff(with_sasf(xm, H, W), got) > 1e-3, N
print("C  none mixer == naive per-step float64 one-scan Mamba-1 on a 3x5 grid (d_state 1 and "
      "2 shared; < 1e-12), and != the sasf mixer on the same weights")


# ═══ D. guards ══════════════════════════════════════════════════════════════
def raises(fn):
    try:
        fn()
    except AssertionError:
        return True
    return False


assert raises(lambda: build(state_fusion="none", sasf_can=True))
assert raises(lambda: build(state_fusion="none", d_state=2, sasf_state_kernels="per_state"))
assert raises(lambda: build(state_fusion="bogus"))
assert raises(lambda: StructureAwareSSM(16, state_fusion="bogus"))
assert raises(lambda: StructureAwareSSM(16, d_state=2, state_kernels="per_state", state_fusion="none"))
assert not raises(lambda: build(state_fusion="none", dwconv_can=True))   # DWConv CAN only: allowed
print("D  guards: none + sasf_can, none + per_state and unknown modes raise (model and mixer)")


# ═══ E. builders, config, signatures ════════════════════════════════════════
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


cfg_base, cfg_new = load_yaml(BASE_CFG), load_yaml(NEW_CFG)
expect = copy.deepcopy(cfg_base)
expect["experiment"]["name"] = "jit-s2-spatial-tinyin-nogate-nolpu-nosasf"
expect["checkpoint"]["output_dir"] = "experiments/tiny_imagenet/jit-s2-spatial-nogate-nolpu-nosasf"
expect["model"]["state_fusion"] = "none"
assert cfg_new == expect, f"{NEW_CFG} differs from nolpu beyond name, output_dir and state_fusion"
keys = list(cfg_new["model"])
assert keys[keys.index("lpu") + 1] == "state_fusion"      # the key sits right after lpu

bm_train, bm_eval = load_build_model("scripts/run_experiment.py"), load_build_model("scripts/evaluate.py")
seed = cfg_base["experiment"]["seed"]
assert seed == 42
models = {}
for tag, cfg in (("nolpu", cfg_base), ("nosasf", cfg_new)):
    torch.manual_seed(seed)
    m_e = bm_eval(cfg)
    torch.manual_seed(seed)
    m_t = bm_train(cfg)
    sd_e, sd_t = m_e.state_dict(), m_t.state_dict()
    assert list(sd_e) == list(sd_t) and all(torch.equal(sd_e[k], sd_t[k]) for k in sd_e), tag
    models[tag] = (m_e, sd_e)
    del m_t, sd_t
(m_b, sd_b), (m_n, sd_n) = models["nolpu"], models["nosasf"]
assert m_b.state_fusion == "sasf" and m_n.state_fusion == "none"
assert all(blk.mixer.state_fusion is None for blk in m_n.blocks)
assert n_params(m_b) == BASE_PARAMS and n_params(m_n) == NEW_PARAMS == BASE_PARAMS - SASF_PARAMS, \
    (n_params(m_b), n_params(m_n))
assert SASF_PARAMS == 12 * (3 * 384 * 9 + 3)
assert [k for k in sd_b if not is_sasf_key(k)] == list(sd_n)
assert all(torch.equal(sd_b[k], sd_n[k]) for k in sd_n)
del models, m_b, m_n, sd_b, sd_n

sig_b, sig_n = model_signature(cfg_base), model_signature(cfg_new)
assert sig_b["state_fusion"] == "sasf" and sig_n["state_fusion"] == "none"
assert {k for k in sig_b if sig_b[k] != sig_n[k]} == {"state_fusion"}
assert not refused(sig_b, cfg_base) and not refused(sig_n, cfg_new)
assert refused(sig_b, cfg_new) and refused(sig_n, cfg_base)
legacy = {k: v for k, v in sig_b.items() if k != "state_fusion"}
assert not refused(legacy, cfg_base) and refused(legacy, cfg_new)
print(f"E  both build_models agree on nolpu / nosasf at seed 42; {BASE_PARAMS:,} - {SASF_PARAMS:,} "
      f"= {NEW_PARAMS:,} params, every shared tensor equal; YAML = nolpu + name + output_dir + "
      "state_fusion; signatures refuse each other, legacy nolpu matches nolpu only")


# ═══ F. finite forward + backward, every param gets a .grad ═════════════════
for extra in (dict(), TOKENS):
    for live in (False, True):
        m = build(state_fusion="none", **extra)
        if live:
            perturb(m, 0.1)
        out = m(x, t, y)
        assert torch.isfinite(out).all()
        out.square().mean().backward()
        for name, p in m.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and torch.isfinite(p.grad).all(), (extra, name)
        if live:
            assert m.blocks[-1].mixer.A_logs.grad.abs().max() > 0
            assert m.blocks[-1].mixer.x_proj_weight.grad.abs().max() > 0
print("F  none: finite forward + backward, a finite .grad on every parameter (with and without "
      "class tokens), the scan's A_logs / x_proj non-zero when live")

print("\nALL CHECKS PASSED")
