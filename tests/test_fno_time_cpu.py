"""
tests/test_fno_time_cpu.py
==========================
CPU-only verification of time_embed: fno on JiT-S2-Spatial-Mamba: MPDiT's FNO
time embedding (Dao & Metaxas, arXiv 2603.26357; official quandao10/MPDiT at
258ebda7a2e15dc99f3f3948520e3098f348dd9f, models/mpdit.py), ported verbatim
into src/primitives.py (SpectralConv1d, FNOTimestepEmbedder) and run in fp32
with autocast off.

Runs WITHOUT a GPU and WITHOUT mamba_ssm (reference selective scan stub).

Checks:
  A.  time_embed sinusoidal (the default) is bit-identical to the commit
      before this feature (pinned 73c8c58; FNO_TIME_REFERENCE=<rev>
      overrides): same keys, init and RNG, strict loading both ways, max|diff|
      == 0 with every weight perturbed (gate off / on).
      A2. time_embed fno at the same seed: every tensor outside t_embedder.*
      == the sinusoidal model's, the keys in the same order (the t_embedder.*
      block in the sinusoidal one's place), the RNG state after construction
      equal; fc0 / fc1 biases zero, spectral weights unscaled randn.
  B.  FNOTimestepEmbedder == the official class (pasted verbatim below) with
      the same weights: max|diff| == 0 in fp32; the same seed builds the same
      weights (same construction order).
  C.  under bf16 autocast: the embedder returns fp32 and == the official class
      without autocast (autocast really off); the full model runs a finite
      forward + backward, c's time part reaches the model in fp32, every
      trainable parameter has a .grad, and the FNO grads are finite, non-zero
      on every live entry and exactly 0 on the 33,792 entries MPDiT's design
      leaves inert (the official class gives the same zeros): each spectral
      layer's DC imaginary weights, and conv2 beyond its real DC mode (the
      grid mean after it keeps only its DC output).
  D.  PRINT ONLY: at init (Tiny-IN config, seed 42), ||t_emb|| over 101 t in
      [0, 1] and ||y_emb|| over the 200 classes, FNO vs sinusoidal
      (scripts/fno_time_norms.py::time_norm_stats, also run by the notebook
      on the trained model).
  E.  both build_models on jit-s2-spatial-nogate-fno-time.yaml: same keys
      and tensors, 29,553,796 params; a baseline state_dict is refused by a
      strict load; model_signature: fno <-> baseline refused both ways (also a
      baseline signature saved before the key), a legacy baseline signature
      still matches its own config; spatial_global passes time_embed through.

fno_init (time_embed fno only): "mpdit" (default) = MPDiT's init verbatim;
"matched" = the same, then fc1.weight (bias 0) rescaled once by
s = mean_t ||t_emb_sin|| / mean_t ||t_emb_fno||, t = linspace(0, 1, 101).
  F1. fno_init mpdit (and sinusoidal) is bit-identical to the commit before
      the key (pinned 0562769; FNO_INIT_REFERENCE=<rev> overrides): same
      keys, init and RNG, strict both ways, max|diff| == 0 perturbed, gate
      off / on.
  F2. matched at the same seed: RNG after construction == the sinusoidal and
      mpdit models'; mean_t ||t_emb|| == the sinusoidal model's (rel 1e-6);
      spectral / Conv1d / fc0 weights and fc1.bias == mpdit's; fc1.weight ==
      mpdit's x s (s recomputed here from the two built models); every tensor
      outside t_embedder.* == the sinusoidal model's. Small model and Tiny-IN.
  F3. PRINT ONLY: check D's numbers for matched (Tiny-IN, seed 42), and s.
  F4. both build_models on jit-s2-spatial-nogate-fno-time-matched.yaml: same
      tensors, 29,553,796 params; signatures matched <-> fno-time refused
      both ways, a fno-time signature saved before the key matches fno-time
      and is refused by matched; matched with time_embed sinusoidal raises;
      spatial_global passes fno_init through.

G.  configs/tiny_imagenet/jit-s2-spatial-nogate-offset-class-fno-time.yaml
    (spatial_global, global_source linear_class + time_embed fno, fno_init
    mpdit):
  G1. the YAML is offset-class's plus time_embed: fno (name / output_dir
      aside, no fno_init key); train == eval build_model, 30,733,444 params
      (30,865,764 - 246,528 + 114,208); FNO t_embedder, blocks 4-11
      SpatialOffsetSSM, no tokens.
  G2. at init it IS the fno-time spatial_mamba model at the same seed: same
      RNG after construction, the fno-time keys in order then offset_proj.*,
      every shared tensor equal, offset_proj zero, max|diff| == 0 (also with
      every shared weight perturbed and offset_proj kept at zero).
  G3. s_l does not depend on t: same y, two t, capture_sources max|diff| == 0
      (non-zero s; the FNO t_emb does move).
  G4. signatures: offset-class (current, and legacy without offset_bias /
      time_embed / fno_init) and fno-time (current, and legacy without
      fno_init) refused by this config, and this one refused by theirs; it
      differs from offset-class in time_embed only.

H.  configs/tiny_imagenet/jit-s2-spatial-nogate-ca-read-scan-write-m8-w128-fno-time.yaml
    (spatial_mamba, register CA read_scan_write at width 128 + time_embed fno,
    fno_init mpdit):
  H1. the YAML is the w128 config's plus time_embed: fno (name / output_dir
      aside, no fno_init key); train == eval build_model, 32,529,988 params
      (32,662,308 - 246,528 + 114,208); FNO t_embedder, 8 read + 7 write CA
      modules of width 128, 4 heads, head_dim 32.
  H2. at init, at the same seed: same RNG after construction as the
      sinusoidal w128 model, the same keys outside t_embedder.* in the same
      order (t_embedder.* in its place), every one max|diff| == 0.
  H3. signatures: the w128 one is refused by this config and this one by the
      w128 config; they differ in time_embed only.

Run from the repo root:
    PYTHONPATH=. python tests/test_fno_time_cpu.py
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
    import torch.nn as nn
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

from src.models.spatial_mamba import JiTSpatialMamba                         # noqa: E402
from src.primitives import FNOTimestepEmbedder, TimestepEmbedder              # noqa: E402
from src.utils import model_signature, check_model_signature                 # noqa: E402
from scripts.fno_time_norms import time_norm_stats, format_stats             # noqa: E402

KW = dict(input_size=16, patch_size=4, hidden_size=32, depth=4, num_classes=5,
          bottleneck_dim=16, gate=False, lpu="zero", sasf_dilations=(1, 2))
CONFIG = "configs/tiny_imagenet/jit-s2-spatial-nogate-fno-time.yaml"
BASE = "configs/tiny_imagenet/jit-s2-spatial-nogate.yaml"
EXPECTED_PARAMS, BASE_PARAMS = 29_553_796, 29_686_116
FNO_PARAMS = 64 + 3 * 2 * 32 * 32 * 16 + 3 * (32 * 32 + 32) + (32 * 384 + 384)   # 114,208


def n_params(m):
    return sum(p.numel() for p in m.parameters())


def maxdiff(a, b):
    return (a - b).abs().max().item()


def perturb(module, scale=0.05):
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale * torch.randn_like(p))
    return module


def inputs(seed=7, B=3):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, 3, KW["input_size"], KW["input_size"], generator=g)
    t = torch.rand(B, generator=g)
    y = torch.randint(0, KW["num_classes"] + 1, (B,), generator=g)   # null class included
    return x, t, y


def build(cls=JiTSpatialMamba, seed=0, **extra):
    torch.manual_seed(seed)
    return cls(**dict(KW, **extra))


# ═══ A. sinusoidal == the reference commit; A2. fno shares every other weight ═
REF = os.environ.get("FNO_TIME_REFERENCE", "73c8c58")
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
    for gate in (False, True):
        ref = build(ref_mod.JiTSpatialMamba, gate=gate)
        rng_ref = torch.get_rng_state()
        new = build(time_embed="sinusoidal", gate=gate)
        assert torch.equal(rng_ref, torch.get_rng_state()), gate
        sd_r, sd_n = ref.state_dict(), new.state_dict()
        assert list(sd_r) == list(sd_n) and all(torch.equal(sd_r[k], sd_n[k]) for k in sd_r)
        perturb(ref, 0.1)
        new.load_state_dict(ref.state_dict(), strict=True)
        ref.load_state_dict(new.state_dict(), strict=True)
        with torch.no_grad():
            assert maxdiff(ref(x, t, y), new(x, t, y)) == 0, gate
    print(f"A  time_embed sinusoidal == {REF}: same keys, init and RNG, strict both ways, "
          "max|diff| == 0 perturbed (gate off / on)")

for gate in (False, True):
    base = build(gate=gate)
    rng_base = torch.get_rng_state()
    fno = build(time_embed="fno", gate=gate)
    assert torch.equal(rng_base, torch.get_rng_state()), "the FNO build moved the RNG"
    assert isinstance(fno.t_embedder, FNOTimestepEmbedder)
    sd_b, sd_f = base.state_dict(), fno.state_dict()
    rest_b = [k for k in sd_b if not k.startswith("t_embedder.")]
    rest_f = [k for k in sd_f if not k.startswith("t_embedder.")]
    # The t_embedder.* block sits where the sinusoidal one does (same _modules slot).
    pos = lambda sd: [i for i, k in enumerate(sd) if k.startswith("t_embedder.")]
    pf, pb = pos(sd_f), pos(sd_b)
    assert pf == list(range(pb[0], pb[0] + len(pf))), "t_embedder.* moved in the key order"
    assert rest_b == rest_f and all(torch.equal(sd_b[k], sd_f[k]) for k in rest_b)
    te = fno.t_embedder
    assert torch.count_nonzero(te.fc0.bias) == 0 and torch.count_nonzero(te.fc1.bias) == 0
    spec = torch.cat([p.flatten() for n, p in te.named_parameters() if "weights_" in n])
    assert 0.95 < spec.std().item() < 1.05, spec.std()       # unscaled randn, no std 0.02
    assert all(p.dtype == torch.float32 for p in te.parameters())
print("A2 time_embed fno: same RNG after construction, every tensor outside t_embedder.* == "
      "the sinusoidal model's (keys in order, t_embedder.* in its place), fc0 / fc1 bias 0, "
      "spectral weights randn (std ~ 1)")


# ═══ B. == the official class, verbatim ═════════════════════════════════════
# quandao10/MPDiT@258ebda7a2e15dc99f3f3948520e3098f348dd9f, models/mpdit.py
OFFICIAL_SRC = r'''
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
'''
official_ns = {"torch": torch, "nn": nn, "F": F}
exec(compile(OFFICIAL_SRC, "MPDiT@258ebda7:models/mpdit.py", "exec"), official_ns)
Official = official_ns["FNOTimestepEmbedder"]

torch.manual_seed(1)
official = Official(384)
torch.manual_seed(1)
ours = FNOTimestepEmbedder(384)
sd_o, sd_u = official.state_dict(), ours.state_dict()
assert list(sd_o) == list(sd_u) and all(torch.equal(sd_o[k], sd_u[k]) for k in sd_o)
assert n_params(ours) == FNO_PARAMS == 114_208, n_params(ours)
perturb(ours, 0.1)
official.load_state_dict(ours.state_dict(), strict=True)
g = torch.Generator().manual_seed(3)
t_all = torch.cat([torch.linspace(0, 1, 101), torch.rand(64, generator=g)])
with torch.no_grad():
    ref_out = official(t_all)
    assert maxdiff(ours(t_all), ref_out) == 0
print(f"B  FNOTimestepEmbedder == official MPDiT class (verbatim copy): same weights from the "
      f"same seed, {FNO_PARAMS:,} params, max|diff| == 0 in fp32 on 165 values of t")


# ═══ C. bf16 autocast: fp32 embedder, finite fwd + bwd, every FNO grad ══════
with torch.no_grad(), torch.autocast("cpu", dtype=torch.bfloat16):
    out_ac = ours(t_all)
assert out_ac.dtype == torch.float32 and maxdiff(out_ac, ref_out) == 0

model = perturb(build(time_embed="fno"), 0.05).train()    # adaLN-Zero: c gets no grad at init
x, t, y = inputs(B=4)
seen = {}
h = model.t_embedder.register_forward_hook(lambda m, i, o: seen.__setitem__("t_emb", o.dtype))
with torch.autocast("cpu", dtype=torch.bfloat16):
    out = model(x, t, y)
h.remove()
out.float().square().mean().backward()
assert seen["t_emb"] == torch.float32 and torch.isfinite(out.float()).all()
assert all(p.grad is not None for p in model.parameters() if p.requires_grad), \
    "a trainable parameter has no .grad (DDP)"

# MPDiT's own structure (the official class gives the same zeros): the real
# input's DC mode is real and irfft ignores the DC mode's imaginary part, so
# weights_imag[..., 0] of every spectral layer gets no gradient; the grid mean
# after conv2 keeps only conv2's DC output, so conv2 also gets none on
# weights_real[..., 1:] and weights_imag. 2*1024 + 15*1024 + 16*1024 = 33,792
# of the 114,208 FNO parameters are inert. Every other FNO entry is live.
def dead_mask(name, p):
    m = torch.zeros_like(p, dtype=torch.bool)
    if name.endswith("weights_imag"):
        m[..., 0] = True
    if name.startswith("conv2."):
        m[..., 1:] = True
        if name.endswith("weights_imag"):
            m[...] = True
    return m


n_dead = 0
for n, p in model.t_embedder.named_parameters():
    dead = dead_mask(n, p)
    n_dead += int(dead.sum())
    assert torch.isfinite(p.grad).all(), n
    assert torch.count_nonzero(p.grad[dead]) == 0, n
    live = p.grad[~dead]
    assert live.numel() == 0 or live.abs().sum() > 0, n
    if "weights_" in n and not n.startswith("conv2."):       # every live mode moves
        assert (p.grad.abs().amax(dim=(0, 1))[1 if n.endswith("imag") else 0:] > 0).all(), n
assert n_dead == 33_792, n_dead
assert (model.t_embedder.conv2.weights_real.grad[..., 0] != 0).any()
print(f"C  bf16 autocast: embedder output fp32 and == the official fp32 output (autocast off); "
      f"full model finite fwd + bwd (out {out.dtype}), every trainable parameter has .grad; "
      f"FNO grads finite, non-zero on every live entry and exactly 0 on MPDiT's {n_dead:,} "
      f"inert ones (DC imag of each spectral layer, conv2 beyond its real DC mode)")


# ═══ D (print only) / E. the Tiny-IN config ═════════════════════════════════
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


bm_train = load_build_model("scripts/run_experiment.py")
bm_eval = load_build_model("scripts/evaluate.py")
cfg_f = yaml.safe_load(open(os.path.join(REPO_ROOT, CONFIG), encoding="utf-8"))
cfg_b = yaml.safe_load(open(os.path.join(REPO_ROOT, BASE), encoding="utf-8"))
seed = cfg_f["experiment"]["seed"]
NC = cfg_f["model"]["num_classes"]

torch.manual_seed(seed)
m_eval = bm_eval(cfg_f).eval()
torch.manual_seed(seed)
m_base = bm_eval(cfg_b).eval()
s_f, s_b = time_norm_stats(m_eval, NC), time_norm_stats(m_base, NC)
print("D  (print only) at init, Tiny-IN config, seed %d, 101 t in [0, 1], %d classes:" % (seed, NC))
print("     " + format_stats("fno       ", s_f))
print("     " + format_stats("sinusoidal", s_b))
print("     ||t_emb|| fno / sinusoidal: %.2f" % (s_f["t_mean"] / s_b["t_mean"]))

torch.manual_seed(seed)
m_train = bm_train(cfg_f).eval()
sd_t, sd_e = m_train.state_dict(), m_eval.state_dict()
assert list(sd_t) == list(sd_e) and all(torch.equal(sd_t[k], sd_e[k]) for k in sd_t)
assert isinstance(m_eval.t_embedder, FNOTimestepEmbedder)
assert n_params(m_eval) == EXPECTED_PARAMS, n_params(m_eval)
assert n_params(m_base) == BASE_PARAMS, n_params(m_base)
assert BASE_PARAMS - 246_528 + FNO_PARAMS == EXPECTED_PARAMS
try:
    m_eval.load_state_dict(m_base.state_dict(), strict=True)
    raise AssertionError("a baseline state_dict loaded strictly into the FNO model")
except RuntimeError:
    pass
sig_f, sig_b = model_signature(cfg_f), model_signature(cfg_b)
assert sig_f["time_embed"] == "fno" and sig_b["time_embed"] == "sinusoidal"
legacy_b = {k: v for k, v in sig_b.items() if k != "time_embed"}
assert refused(sig_b, cfg_f) and refused(legacy_b, cfg_f) and refused(sig_f, cfg_b)
assert check_model_signature({"model_signature": legacy_b}, cfg_b) is True
assert check_model_signature({"model_signature": sig_f}, cfg_f) is True

small = dict(input_size=16, patch_size=4, hidden_size=32, depth=4, num_classes=5,
             bottleneck_dim=16, global_start=1, time_embed="fno")
cfg_g = yaml.safe_load(open(os.path.join(
    REPO_ROOT, "configs/tiny_imagenet/jit-s2-spatial-nogate-offset-linear.yaml"), encoding="utf-8"))
cfg_g["model"].update(small)
for bm in (bm_train, bm_eval):
    mg = bm(cfg_g)
    assert type(mg).__name__ == "JiTSpatialGlobal" and isinstance(mg.t_embedder, FNOTimestepEmbedder)
print(f"E  {os.path.basename(CONFIG)}: train == eval build_model, {EXPECTED_PARAMS:,} params "
      f"(base {BASE_PARAMS:,} - 246,528 + {FNO_PARAMS:,}); a baseline state_dict is refused "
      "strictly; signatures fno <-> baseline refused both ways (legacy baseline too), legacy "
      "baseline matches its config; spatial_global passes time_embed through")


# ═══ F. fno_init: mpdit (verbatim) | matched (fc1 rescaled) ════════════════
MATCHED = "configs/tiny_imagenet/jit-s2-spatial-nogate-fno-time-matched.yaml"
REF_F = os.environ.get("FNO_INIT_REFERENCE", "0562769")
try:
    ref_f_src = subprocess.run(["git", "show", f"{REF_F}:src/models/spatial_mamba.py"],
                               cwd=REPO_ROOT, capture_output=True, check=True).stdout.decode("utf-8")
except Exception as e:                                      # pragma: no cover
    print(f"F1 SKIPPED (git show {REF_F} failed: {e})")
    ref_f_src = None
if ref_f_src is not None:
    ref_f = types.ModuleType("ref_spatial_mamba_fno")
    exec(compile(ref_f_src, f"{REF_F}:src/models/spatial_mamba.py", "exec"), ref_f.__dict__)
    x, t, y = inputs()
    for te in ("fno", "sinusoidal"):
        for gate in (False, True):
            ref = build(ref_f.JiTSpatialMamba, time_embed=te, gate=gate)
            rng_ref = torch.get_rng_state()
            new = build(time_embed=te, fno_init="mpdit", gate=gate)
            assert torch.equal(rng_ref, torch.get_rng_state()), (te, gate)
            sd_r, sd_n = ref.state_dict(), new.state_dict()
            assert list(sd_r) == list(sd_n) and all(torch.equal(sd_r[k], sd_n[k]) for k in sd_r)
            perturb(ref, 0.1)
            new.load_state_dict(ref.state_dict(), strict=True)
            ref.load_state_dict(new.state_dict(), strict=True)
            with torch.no_grad():
                assert maxdiff(ref(x, t, y), new(x, t, y)) == 0, (te, gate)
    print(f"F1 fno_init mpdit (and sinusoidal) == {REF_F}: same keys, init and RNG, strict both "
          "ways, max|diff| == 0 perturbed (gate off / on)")


T101 = torch.linspace(0, 1, 101)


@torch.no_grad()
def mean_t_norm(net):
    return net.t_embedder(T101).float().norm(dim=-1).mean()


def check_matched(sin, mp, ma, what):
    """F2's equalities; returns s (recomputed from the sinusoidal and mpdit models)."""
    s = (mean_t_norm(sin) / mean_t_norm(mp)).item()
    rel = abs(mean_t_norm(ma).item() / mean_t_norm(sin).item() - 1)
    assert rel < 1e-6, (what, rel)
    sd_s, sd_p, sd_a = sin.state_dict(), mp.state_dict(), ma.state_dict()
    assert list(sd_p) == list(sd_a)
    for k in sd_p:
        if k == "t_embedder.fc1.weight":
            assert torch.equal(sd_a[k], sd_p[k] * s), (what, k)
        else:
            assert torch.equal(sd_a[k], sd_p[k]), (what, k)          # incl. fc1.bias (0)
    rest = [k for k in sd_s if not k.startswith("t_embedder.")]
    assert rest == [k for k in sd_a if not k.startswith("t_embedder.")]
    assert all(torch.equal(sd_s[k], sd_a[k]) for k in rest), what
    assert torch.count_nonzero(ma.t_embedder.fc1.bias) == 0
    return s, rel


for gate in (False, True):
    sin = build(gate=gate)
    rng_sin = torch.get_rng_state()
    mp = build(time_embed="fno", gate=gate)
    assert torch.equal(rng_sin, torch.get_rng_state())
    ma = build(time_embed="fno", fno_init="matched", gate=gate)
    assert torch.equal(rng_sin, torch.get_rng_state()), "matched moved the RNG"
    check_matched(sin, mp, ma, f"small gate={gate}")

cfg_m = yaml.safe_load(open(os.path.join(REPO_ROOT, MATCHED), encoding="utf-8"))
assert cfg_m["model"]["fno_init"] == "matched" and cfg_m["experiment"]["seed"] == seed
torch.manual_seed(seed)
m_matched = bm_eval(cfg_m).eval()
s_tiny, rel_tiny = check_matched(m_base, m_eval, m_matched, "Tiny-IN")
print(f"F2 matched: same RNG as the sinusoidal / mpdit builds; mean_t ||t_emb|| == the sinusoidal "
      f"model's (rel {rel_tiny:.1e} on Tiny-IN); spectral / Conv1d / fc0 and fc1.bias == mpdit's, "
      f"fc1.weight == mpdit's x s; every tensor outside t_embedder.* == the sinusoidal model's "
      f"(small model gate off / on, and Tiny-IN)")

s_m = time_norm_stats(m_matched, NC)
print("F3 (print only) at init, Tiny-IN config, seed %d, 101 t in [0, 1], %d classes:" % (seed, NC))
print("     " + format_stats("fno matched", s_m))
print("     " + format_stats("fno mpdit  ", s_f))
print("     " + format_stats("sinusoidal ", s_b))
print("     s = %.6g (fc1.weight scale)" % s_tiny)

torch.manual_seed(seed)
m_train_m = bm_train(cfg_m).eval()
sd_t, sd_e = m_train_m.state_dict(), m_matched.state_dict()
assert list(sd_t) == list(sd_e) and all(torch.equal(sd_t[k], sd_e[k]) for k in sd_t)
assert n_params(m_matched) == EXPECTED_PARAMS and m_matched.fno_init == "matched"
sig_m = model_signature(cfg_m)
assert sig_m["fno_init"] == "matched" and sig_f["fno_init"] == "mpdit"
legacy_f = {k: v for k, v in sig_f.items() if k != "fno_init"}       # as 0562769 saved it
assert refused(sig_m, cfg_f) and refused(sig_f, cfg_m) and refused(legacy_f, cfg_m)
assert check_model_signature({"model_signature": legacy_f}, cfg_f) is True
assert check_model_signature({"model_signature": sig_m}, cfg_m) is True
try:
    build(time_embed="sinusoidal", fno_init="matched")
    raise RuntimeError("fno_init matched accepted with time_embed sinusoidal")
except AssertionError:
    pass
cfg_g["model"]["fno_init"] = "matched"
for bm in (bm_train, bm_eval):
    assert bm(cfg_g).fno_init == "matched"
print(f"F4 {os.path.basename(MATCHED)}: train == eval build_model, {EXPECTED_PARAMS:,} params; "
      "signatures matched <-> fno-time refused both ways, a fno-time signature without fno_init "
      "matches fno-time and is refused by matched; matched + sinusoidal raises; spatial_global "
      "passes fno_init through")


# ═══ G. offset-class + fno-time in one run ══════════════════════════════════
from src.models.spatial_global import SpatialOffsetSSM                       # noqa: E402

COMBO = "configs/tiny_imagenet/jit-s2-spatial-nogate-offset-class-fno-time.yaml"
OC = "configs/tiny_imagenet/jit-s2-spatial-nogate-offset-class.yaml"
OC_PARAMS = 30_865_764
COMBO_PARAMS = OC_PARAMS - 246_528 + FNO_PARAMS
assert COMBO_PARAMS == 30_733_444


def load_yaml(rel):
    return yaml.safe_load(open(os.path.join(REPO_ROOT, rel), encoding="utf-8"))


cfg_c, cfg_oc = load_yaml(COMBO), load_yaml(OC)
expect = load_yaml(OC)
expect["experiment"]["name"] = "jit-s2-spatial-tinyin-nogate-offset-class-fno-time"
expect["checkpoint"]["output_dir"] = "experiments/tiny_imagenet/jit-s2-spatial-nogate-offset-class-fno-time"
expect["model"]["time_embed"] = "fno"
assert cfg_c == expect and "fno_init" not in cfg_c["model"]
assert cfg_c["experiment"]["seed"] == seed

# G1. both build_models, count, structure
torch.manual_seed(seed)
m_f0 = bm_eval(cfg_f).eval()                      # fresh fno-time model
rng_f0 = torch.get_rng_state()
torch.manual_seed(seed)
m_c = bm_eval(cfg_c).eval()
assert torch.equal(rng_f0, torch.get_rng_state()), "the combined build moved the RNG"
torch.manual_seed(seed)
m_ct = bm_train(cfg_c).eval()
sd_c, sd_ct = m_c.state_dict(), m_ct.state_dict()
assert list(sd_c) == list(sd_ct) and all(torch.equal(sd_c[k], sd_ct[k]) for k in sd_c)
del m_ct, sd_ct
assert n_params(m_c) == COMBO_PARAMS, n_params(m_c)
assert type(m_c).__name__ == "JiTSpatialGlobal" and m_c.global_source == "linear_class"
assert isinstance(m_c.t_embedder, FNOTimestepEmbedder) and m_c.fno_init == "mpdit"
assert m_c.global_len == m_c.in_context_len == 0 and not any("incontext" in k for k in sd_c)
assert [type(b.mixer).__name__ for b in m_c.blocks] == \
    ["StructureAwareSSM"] * 4 + ["SpatialOffsetSSM"] * 8
assert all(isinstance(b.mixer, SpatialOffsetSSM) for b in m_c.blocks[4:])
print(f"G1 {os.path.basename(COMBO)}: offset-class + time_embed fno only; train == eval "
      f"build_model, {COMBO_PARAMS:,} params ({OC_PARAMS:,} - 246,528 + {FNO_PARAMS:,}); FNO "
      "t_embedder (mpdit), blocks 4-11 SpatialOffsetSSM, no tokens")

# G2. at init == the fno-time model
sd_f0 = m_f0.state_dict()
new_keys = [f"offset_proj.{k}.weight" for k in range(8)]
assert list(sd_c) == list(sd_f0) + new_keys, "key order differs from fno-time + offset_proj"
assert all(torch.equal(sd_f0[k], sd_c[k]) for k in sd_f0)
assert all(torch.count_nonzero(g.weight) == 0 for g in m_c.offset_proj)
g = torch.Generator().manual_seed(11)
NCls = cfg_c["model"]["num_classes"]
xg = torch.randn(3, 3, 64, 64, generator=g)
tg = torch.rand(3, generator=g)
yg = torch.tensor([0, 57, NCls])                            # null class included
with torch.no_grad():
    assert maxdiff(m_f0(xg, tg, yg), m_c(xg, tg, yg)) == 0
    perturb(m_f0, 0.05)
    missing, unexpected = m_c.load_state_dict(m_f0.state_dict(), strict=False)
    assert not unexpected and sorted(missing) == sorted(new_keys), (missing, unexpected)
    assert all(torch.count_nonzero(g_.weight) == 0 for g_ in m_c.offset_proj)
    out_c = m_c(xg, tg, yg)
    assert out_c.abs().sum() > 0 and maxdiff(m_f0(xg, tg, yg), out_c) == 0
print("G2 at init == fno-time (spatial_mamba) at the same seed: same RNG, its keys in order + "
      "offset_proj.*, every shared tensor equal, offset_proj zero, max|diff| == 0 (also with "
      "every shared weight perturbed)")

# G3. s_l independent of t
with torch.no_grad():
    for gen in m_c.offset_proj:
        gen.weight.add_(0.05 * torch.randn_like(gen.weight))
t1 = torch.tensor([0.10, 0.45, 0.80])
t2 = torch.tensor([0.70, 0.95, 0.20])
s1, s2 = m_c.capture_sources(t1, yg), m_c.capture_sources(t2, yg)
assert s1.shape == (3, 8, 384) and s1.abs().sum() > 0
assert maxdiff(s1, s2) == 0
with torch.no_grad():
    assert maxdiff(m_c.t_embedder(t1), m_c.t_embedder(t2)) > 1e-3
print("G3 s_l: same y at another t, capture_sources max|diff| == 0 in every block (non-zero s; "
      "the FNO t_emb moves)")

# G4. signatures
sig_c, sig_oc = model_signature(cfg_c), model_signature(cfg_oc)
assert set(sig_c) == set(sig_oc) and {k for k in sig_c if sig_c[k] != sig_oc[k]} == {"time_embed"}
legacy_oc = {k: v for k, v in sig_oc.items() if k not in ("offset_bias", "time_embed", "fno_init")}
assert check_model_signature({"model_signature": sig_c}, cfg_c) is True
assert check_model_signature({"model_signature": legacy_oc}, cfg_oc) is True
for saved in (sig_oc, legacy_oc, sig_f, legacy_f):
    assert refused(saved, cfg_c), saved.get("model")
assert refused(sig_c, cfg_oc) and refused(sig_c, cfg_f)
print("G4 signatures: offset-class (current / legacy) and fno-time (current / legacy) refused by "
      "this config and vice versa; it differs from offset-class in time_embed only")


# ═══ H. register CA read_scan_write w128 + fno-time in one run ═══════════════
from src.register_attention import RegisterCrossAttention                     # noqa: E402

CA_FNO = "configs/tiny_imagenet/jit-s2-spatial-nogate-ca-read-scan-write-m8-w128-fno-time.yaml"
W128 = "configs/tiny_imagenet/jit-s2-spatial-nogate-ca-read-scan-write-m8-w128.yaml"
W128_PARAMS = 32_662_308
CA_FNO_PARAMS = W128_PARAMS - 246_528 + FNO_PARAMS
assert CA_FNO_PARAMS == 32_529_988

cfg_h, cfg_w = load_yaml(CA_FNO), load_yaml(W128)
expect = load_yaml(W128)
expect["experiment"]["name"] = "jit-s2-spatial-tinyin-nogate-ca-read-scan-write-m8-w128-h4-lpuskip-fno"
expect["checkpoint"]["output_dir"] = \
    "experiments/tiny_imagenet/jit-s2-spatial-tinyin-nogate-ca-read-scan-write-m8-w128-h4-lpuskip-fno"
expect["model"]["time_embed"] = "fno"
assert cfg_h == expect and "fno_init" not in cfg_h["model"]
assert cfg_h["experiment"]["seed"] == seed

# H1. both build_models, count, structure
torch.manual_seed(seed)
m_w = bm_eval(cfg_w).eval()                       # sinusoidal w128 model
rng_w = torch.get_rng_state()
torch.manual_seed(seed)
m_h = bm_eval(cfg_h).eval()
rng_h = torch.get_rng_state()
torch.manual_seed(seed)
m_ht = bm_train(cfg_h).eval()
sd_h, sd_ht = m_h.state_dict(), m_ht.state_dict()
assert list(sd_h) == list(sd_ht) and all(torch.equal(sd_h[k], sd_ht[k]) for k in sd_h)
del m_ht, sd_ht
assert n_params(m_h) == CA_FNO_PARAMS, n_params(m_h)
assert n_params(m_w) == W128_PARAMS, n_params(m_w)
assert type(m_h).__name__ == "JiTSpatialMamba" and m_h.register_ca_mode == "read_scan_write"
assert isinstance(m_h.t_embedder, FNOTimestepEmbedder) and m_h.fno_init == "mpdit"
assert isinstance(m_w.t_embedder, TimestepEmbedder)
n_r = sum(hasattr(b, "ca_read") for b in m_h.blocks)
n_w = sum(hasattr(b, "ca_write") for b in m_h.blocks)
assert (n_r, n_w) == (8, 7), (n_r, n_w)
cas = [mod for mod in m_h.modules() if isinstance(mod, RegisterCrossAttention)]
assert len(cas) == 15 and all((c.width, c.heads, c.head_dim) == (128, 4, 32) for c in cas)
print(f"H1 {os.path.basename(CA_FNO)}: w128 + time_embed fno only; train == eval build_model, "
      f"{CA_FNO_PARAMS:,} params ({W128_PARAMS:,} - 246,528 + {FNO_PARAMS:,}); FNO t_embedder "
      "(mpdit), CA 8 read + 7 write, width 128, 4 heads, head_dim 32")

# H2. at init == the sinusoidal w128 model outside t_embedder.*
sd_w = m_w.state_dict()
assert torch.equal(rng_w, rng_h), "the FNO build moved the RNG"
shared_w = [k for k in sd_w if not k.startswith("t_embedder.")]
shared_h = [k for k in sd_h if not k.startswith("t_embedder.")]
assert shared_w == shared_h, "keys outside t_embedder.* differ (or are in another order)"
first = lambda keys: next(i for i, k in enumerate(keys) if k.startswith("t_embedder."))  # noqa: E731
assert first(list(sd_w)) == first(list(sd_h)), "t_embedder.* moved in the key order"
assert all(maxdiff(sd_w[k], sd_h[k]) == 0 and sd_w[k].dtype == sd_h[k].dtype for k in shared_w)
print(f"H2 at init == w128 (sinusoidal) at the same seed: same RNG, {len(shared_w)} keys outside "
      "t_embedder.* in the same order, every one max|diff| == 0")

# H3. signatures
sig_h, sig_w = model_signature(cfg_h), model_signature(cfg_w)
assert set(sig_h) == set(sig_w) and {k for k in sig_h if sig_h[k] != sig_w[k]} == {"time_embed"}
assert sig_h["time_embed"] == "fno" and sig_w["time_embed"] == "sinusoidal"
assert check_model_signature({"model_signature": sig_h}, cfg_h) is True
assert check_model_signature({"model_signature": sig_w}, cfg_w) is True
assert refused(sig_w, cfg_h) and refused(sig_h, cfg_w)
print("H3 signatures: w128 refused by this config and vice versa; they differ in time_embed only")
del m_w, m_h

print("PASS")
