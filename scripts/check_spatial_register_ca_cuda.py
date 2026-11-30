"""
scripts/check_spatial_register_ca_cuda.py
=========================================
GPU check for the register <-> patch cross-attention of JiT-S2-Spatial-Mamba
(register_ca_mode; src/register_attention.py). Run it once at the start of a
run's first Kaggle session (the Tiny-IN notebooks call it with their resolved
config).

  1. RegisterCrossAttention on CUDA (fp32 and bf16 autocast) vs a CPU float64
     copy of the same weights, for (64 <- 8) READ and (8 <- 64) WRITE.
  2. Each config's model on CUDA in fp32 with the REAL selective-scan kernel vs
     the same weights on CPU through mamba_ssm's pure-PyTorch
     selective_scan_ref (every weight perturbed so the CA, adaLN and head paths
     are open), with the expected scan lengths per block.
  3. bf16 autocast forward + backward: finite output, finite non-zero
     gradients into every CA parameter and the register slots.
  4. Training-step speed (fwd + bwd + AdamW, bf16) and peak memory at the
     given batch size, for every config next to the matched skip control.

Run (on GPU, from the repo root):
    python scripts/check_spatial_register_ca_cuda.py \\
        --config configs/tiny_imagenet/jit-s2-spatial-nogate-ca-read-scan-m8.yaml
    (--config may be given several times; default: the three CA configs)
"""
import argparse
import copy
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref

import src.models.spatial_mamba as spatial_mod
from src.register_attention import RegisterCrossAttention
from scripts.evaluate import build_model

TINY = "configs/tiny_imagenet/"
DEFAULT_CONFIGS = [TINY + f"jit-s2-spatial-nogate-ca-{m}-m8.yaml"
                   for m in ("read-scan-write", "read-scan", "write-scan")]
CONTROL = TINY + "jit-s2-spatial-nogate-incontext-m8-lpuskip.yaml"

parser = argparse.ArgumentParser()
parser.add_argument("--config", action="append", default=None)
parser.add_argument("--batch_size", type=int, default=128)
parser.add_argument("--skip_speed", action="store_true")
args = parser.parse_args()
configs = args.config or DEFAULT_CONFIGS

assert torch.cuda.is_available(), "This check needs a GPU."
dev = "cuda"
ok = True


def perturb(module, scale, seed):
    torch.manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.add_(scale * torch.randn_like(p))
    return module


# ── 1. the CA module ─────────────────────────────────────────────────────────
for (nq, ns, what) in ((64, 8, "READ  (64 <- 8)"), (8, 64, "WRITE (8 <- 64)")):
    cpu = perturb(RegisterCrossAttention(384, 256, 4), 0.05, seed=1).double()
    gpu = copy.deepcopy(cpu).float().to(dev)
    torch.manual_seed(2)
    q, s = torch.randn(4, nq, 384, dtype=torch.float64), torch.randn(4, ns, 384, dtype=torch.float64)
    with torch.no_grad():
        ref = cpu(q, s)
        y32 = gpu(q.float().to(dev), s.float().to(dev)).double().cpu()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ybf = gpu(q.float().to(dev), s.float().to(dev)).double().cpu()
    e32 = ((y32 - ref).abs().max() / ref.abs().max()).item()
    ebf = ((ybf - ref).norm() / ref.norm()).item()
    good = e32 < 1e-4 and ebf < 3e-2 and torch.isfinite(ybf).all().item()
    ok &= good
    print(f"1. CA {what}: fp32 max rel {e32:.2e}, bf16 rel {ebf:.2e}  {'OK' if good else 'FAIL'}")


# ── 2-3. each config end to end ──────────────────────────────────────────────
def expected_lengths(m):
    hw = (m["input_size"] // m["patch_size"]) ** 2
    st, depth, M = m["in_context_start"], m["depth"], m["in_context_len"]
    if m.get("register_ca_mode", "none") == "read_scan_write":
        return [hw] * depth
    return [hw] * st + [hw + M] * (depth - st)


for path in configs:
    cfg = yaml.safe_load(open(path, encoding="utf-8"))
    mc = cfg["model"]
    name = os.path.basename(path)
    torch.manual_seed(0)
    cpu = perturb(build_model(cfg), 0.02, seed=3).eval()
    gpu = copy.deepcopy(cpu).to(dev).eval()
    xi = torch.randn(2, 3, mc["input_size"], mc["input_size"])
    t = torch.rand(2)
    y = torch.randint(0, mc["num_classes"], (2,))
    seen = []

    def spy(u, *a, **k):
        seen.append(u.shape[-1])
        return selective_scan_fn(u, *a, **k)
    spatial_mod.selective_scan_fn = spy
    try:
        with torch.no_grad():
            y_gpu = gpu(xi.to(dev), t.to(dev), y.to(dev)).cpu()
    finally:
        spatial_mod.selective_scan_fn = selective_scan_fn
    spatial_mod.selective_scan_fn = selective_scan_ref
    try:
        with torch.no_grad():
            y_cpu = cpu(xi, t, y)
    finally:
        spatial_mod.selective_scan_fn = selective_scan_fn
    e = ((y_gpu - y_cpu).abs().max() / y_cpu.abs().max()).item()
    lens_ok = seen == expected_lengths(mc)
    good = e < 1e-3 and lens_ok
    ok &= good
    print(f"2. {name}: CUDA kernel vs CPU ref max rel {e:.2e}; scan lengths "
          f"{seen[0]} .. {seen[-1]} {'as expected' if lens_ok else 'UNEXPECTED ' + str(seen)}  "
          f"{'OK' if good else 'FAIL'}")
    del cpu

    gpu.train()
    gpu.zero_grad()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = gpu(xi.to(dev), t.to(dev), y.to(dev))
    out.float().square().mean().backward()
    bad = [n for n, p in gpu.named_parameters()
           if (".ca_" in n or n == "incontext_pos_embed")
           and (p.grad is None or not torch.isfinite(p.grad).all() or p.grad.abs().max() == 0)]
    good = torch.isfinite(out).all().item() and not bad
    ok &= good
    n_ca = sum(p.numel() for n, p in gpu.named_parameters() if ".ca_" in n)
    print(f"3. {name}: bf16 fwd+bwd finite, grads into {n_ca:,} CA params + slots  "
          f"{'OK' if good else 'FAIL ' + str(bad[:5])}")
    del gpu, out
    torch.cuda.empty_cache()


# ── 4. training-step speed and peak memory ───────────────────────────────────
def step_rate(cfg, bs, warmup=5, iters=20):
    mc = cfg["model"]
    torch.manual_seed(0)
    torch.cuda.reset_peak_memory_stats()
    m = build_model(cfg).to(dev).train()
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    xi = torch.randn(bs, 3, mc["input_size"], mc["input_size"], device=dev)
    t = torch.rand(bs, device=dev)
    y = torch.randint(0, mc["num_classes"], (bs,), device=dev)
    for i in range(warmup + iters):
        if i == warmup:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = m(xi, t, y).float().square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    rate = iters / (time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 2**30
    del m, opt
    torch.cuda.empty_cache()
    return rate, peak


if not args.skip_speed:
    r_ref = None
    for path in [CONTROL] + [c for c in configs if c != CONTROL]:
        name = os.path.basename(path)
        try:
            r, peak = step_rate(yaml.safe_load(open(path, encoding="utf-8")), args.batch_size)
        except torch.cuda.OutOfMemoryError:
            ok = False
            print(f"4. {name:<52} OUT OF MEMORY at batch {args.batch_size}  FAIL")
            torch.cuda.empty_cache()
            continue
        r_ref = r_ref or r
        print(f"4. {name:<52} {r:6.2f} it/s ({r / r_ref:.3f}x skip control)  "
              f"peak {peak:5.2f} GiB  (batch {args.batch_size}, bf16)")

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
