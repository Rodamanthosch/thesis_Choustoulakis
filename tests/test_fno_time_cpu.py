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

print("PASS")
