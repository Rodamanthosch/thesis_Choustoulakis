"""
scripts/check_fno_time_cuda.py
==============================
GPU check for JiT-S2-Spatial-Mamba with MPDiT's FNO time embedding
(configs/tiny_imagenet/jit-s2-spatial-nogate-fno-time.yaml: time_embed fno;
--config picks another FNO config, e.g. ...-fno-time-matched.yaml).
Run it once at the start of the run's first Kaggle session, after
tests/test_fno_time_cpu.py.

  1. The embedder on CUDA (cuFFT) under bf16 autocast returns fp32 and
     matches a CPU fp32 copy (rel < 1e-5).
  2. The config through evaluate.build_model, weights perturbed (adaLN-Zero
     gives c no gradient at init), batch 128, bf16 fwd + bwd: finite output
     and finite grads; non-zero on every t_embedder tensor except
     conv2.weights_imag, which MPDiT's design leaves inert (see the CPU test).
  3. Training-step speed (fwd+bwd+AdamW, bf16, batch 128) and peak memory for
     jit-s2-spatial-nogate and the FNO config.

Run (on GPU, from the repo root):
    python scripts/check_fno_time_cuda.py [--config configs/tiny_imagenet/<fno config>.yaml]
"""
import argparse
import copy
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import yaml

from src.primitives import FNOTimestepEmbedder
from scripts.evaluate import build_model

assert torch.cuda.is_available(), "This check needs a GPU."
dev = "cuda"
ok = True
_ap = argparse.ArgumentParser()
_ap.add_argument("--config", default="configs/tiny_imagenet/jit-s2-spatial-nogate-fno-time.yaml")
CONFIG = _ap.parse_args().config
BASE = "configs/tiny_imagenet/jit-s2-spatial-nogate.yaml"
BS = 128


def rel(a, b):
    return ((a - b).abs().max() / b.abs().max()).item()


# ── 1. the embedder on CUDA, bf16 autocast ───────────────────────────────────
torch.manual_seed(1)
cpu = FNOTimestepEmbedder(384)
gpu = copy.deepcopy(cpu).to(dev)
t = torch.cat([torch.linspace(0, 1, 101), torch.rand(BS)])
with torch.no_grad():
    y_cpu = cpu(t)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        y_gpu = gpu(t.to(dev))
e = rel(y_gpu.cpu(), y_cpu)
g = y_gpu.dtype == torch.float32 and y_gpu.is_cuda and e < 1e-5
ok &= g
print(f"1. FNO embedder on CUDA under bf16 autocast: out {y_gpu.dtype}, vs CPU fp32 {e:.2e}  "
      f"{'OK' if g else 'FAIL'}")

# ── 2. the config end to end at batch 128 under bf16 ─────────────────────────
cfg = yaml.safe_load(open(CONFIG))
mc = cfg["model"]
torch.manual_seed(0)
m = build_model(cfg).to(dev).train()
with torch.no_grad():
    for p in m.parameters():
        p.add_(0.02 * torch.randn_like(p))
xi = torch.randn(BS, 3, mc["input_size"], mc["input_size"], device=dev)
ti = torch.rand(BS, device=dev)
yi = torch.randint(0, mc["num_classes"], (BS,), device=dev)
seen = {}
h = m.t_embedder.register_forward_hook(lambda mod, i, o: seen.__setitem__("t", o.dtype))
with torch.autocast("cuda", dtype=torch.bfloat16):
    out = m(xi, ti, yi)
h.remove()
out.float().square().mean().backward()
te_grads = {n: p.grad for n, p in m.t_embedder.named_parameters()}
good = (isinstance(m.t_embedder, FNOTimestepEmbedder) and seen["t"] == torch.float32
        and torch.isfinite(out.float()).all().item()
        and all(p.grad is not None and torch.isfinite(p.grad).all().item()
                for p in m.parameters() if p.requires_grad)
        and all(gr.abs().sum().item() > 0 for n, gr in te_grads.items()
                if n != "conv2.weights_imag")
        and te_grads["conv2.weights_imag"].abs().sum().item() == 0)
ok &= good
n = sum(p.numel() for p in m.parameters())
print(f"2. {os.path.basename(CONFIG)}: {n:,} params, batch {BS} bf16 fwd+bwd, t_emb {seen['t']}, "
      f"finite; grads into every FNO tensor (conv2.weights_imag inert)  "
      f"{'OK' if good else 'FAIL'}")
del m, out
torch.cuda.empty_cache()


# ── 3. training-step speed and peak memory ───────────────────────────────────
def step_rate(cfg, bs=BS, warmup=5, iters=20):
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


r_ref = None
for name, path in (("spatial no gate (reference)", BASE), (f"+ FNO ({os.path.basename(CONFIG)})", CONFIG)):
    try:
        r, peak = step_rate(yaml.safe_load(open(path)))
    except torch.cuda.OutOfMemoryError:
        ok = False
        print(f"3. {name:<30} OUT OF MEMORY at batch {BS}  FAIL")
        torch.cuda.empty_cache()
        continue
    r_ref = r_ref or r
    print(f"3. {name:<30} {r:6.2f} it/s ({r / r_ref:.3f}x reference)  peak {peak:5.2f} GiB")

print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
