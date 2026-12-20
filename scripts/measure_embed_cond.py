"""
scripts/measure_embed_cond.py
=============================
Diagnostic for the time-conditioned patch embeddings of JiT-S2-Spatial-Mamba
(model.embed_tgate / model.embed_mix_k; src/models/spatial_mamba.py::
TimeCondPatchEmbed). Inference only; refuses a model with both flags off.

Loads the checkpoint exactly as scripts/evaluate.py does (build_model,
Denoiser, load_checkpoint, check_model_signature) and measures the chosen EMA
copy inside denoiser.swap_ema, in fp32 without autocast. Notation: B0 =
proj1.weight.view(b, -1), U = proj2.weight.view(D, b), t_emb = the model's own
t_embedder (time_embed respected, fno included), on the t grid
linspace(0, 1, 52)[1:-1] (50 uniform values, endpoints excluded).

embed_tgate (no data):
  g[c, t]       1 + t_gate(SiLU(t_emb)), (b, 50)
  rel_gain      g[c, t] / mean_t g[c, t]
  power         P[c, t] = g[c, t] * ||B0[c]|| * ||U[:, c]|| (signed, as defined)
  var_g, var_P  population variance across the b channels, per t
  centroid      per proj1 filter (3, p, p): A = sum over colours of |DFT2|;
                centroid = sum_{k != DC} A_k r_k / sum_{k != DC} A_k, r the
                radial frequency sqrt(fy^2 + fx^2) in cycles / pixel (fftfreq)
  spearman      rho(t) between centroid and P[:, t] (average ranks for ties)

embed_mix_k (data): N = --n_images Tiny-IN val images (ImageFolder(data_dir/val),
evaluate.py's CenterCropArr + ToTensor, then the training map to [-1, 1]),
picked by randperm with a generator seeded --seed; at each t_i the noise is
randn from a generator seeded seed + 1 + i, and z = t x + (1 - t) e with
e = randn * noise_scale, written inline in Denoiser.forward's order (the test
proves it equals the z the training denoiser feeds the net, bit for bit). alpha
per patch (N, H*W, K) is computed with the module's own layers. Per t:
  usage         E[alpha] over every patch, (K,)
  entropy_patch E[H(alpha)] (nats)
  entropy_usage H(E[alpha]) (nats); log K is the uniform reference
  alpha_var     population variance of alpha across patches, per expert
Static: cosine (K, K) of the flattened dB_k (NaN where a norm is 0), and
norm_ratio ||dB_k||_F / ||B0||_F.

Outputs in --out_dir: embed_diag.json (meta + every array above) and PNGs:
  tgate_relgain_heatmap.png, tgate_power_heatmap.png (channels sorted by
  centroid), tgate_variance.png, tgate_spearman.png | mix_usage.png,
  mix_entropy.png, mix_cosine.png

Run (from the repo root):
  PYTHONPATH=. python scripts/measure_embed_cond.py \
      --config configs/tiny_imagenet/jit-s2-spatial-nogate-bneck32-mix4.yaml \
      --checkpoint OUT/checkpoint-last.pt --ema 1 --data_dir DATA --out_dir OUT/embed_diag
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

T_GRID = torch.linspace(0, 1, 52, dtype=torch.float64)[1:-1].float()   # 50 values in (0, 1)


# ── shared ───────────────────────────────────────────────────────────────────

def noisy(x, t, e, noise_scale):
    """z_t as Denoiser.forward builds it (same op order): e is the unit noise."""
    e = e * noise_scale
    return t * x + (1 - t) * e


def spearman(a, b):
    """Spearman rho: Pearson correlation of average ranks (ties averaged).
    NaN when either input is constant."""
    def ranks(v):
        v = v.double().flatten()
        order = torch.argsort(v, stable=True)
        sv = v[order]
        r = torch.empty_like(v)
        i, n = 0, v.numel()
        while i < n:
            j = i
            while j + 1 < n and sv[j + 1] == sv[i]:
                j += 1
            r[order[i:j + 1]] = (i + j) / 2.0 + 1.0
            i = j + 1
        return r
    ra, rb = ranks(a), ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = ra.norm() * rb.norm()
    return float("nan") if den == 0 else float((ra @ rb) / den)


# ── embed_tgate ──────────────────────────────────────────────────────────────

def tgate_gains(emb, t_emb):
    """g (b, T) = 1 + t_gate(SiLU(t_emb)) with the module's own layer."""
    return (1 + emb.t_gate(F.silu(t_emb))).transpose(0, 1)


def channel_norms(emb):
    """(||B0[c]||, ||U[:, c]||), each (b,)."""
    b = emb.proj1.out_channels
    B0 = emb.proj1.weight.reshape(b, -1)
    U = emb.proj2.weight.reshape(emb.proj2.out_channels, b)
    return B0.norm(dim=1), U.norm(dim=0)


def freq_centroid(w):
    """w: proj1 weight (b, C, p, q) -> (b,) energy-weighted mean radial
    frequency of sum_colour |DFT2|, DC excluded from the weight."""
    A = torch.fft.fft2(w.double()).abs().sum(dim=1)                     # (b, p, q)
    fy = torch.fft.fftfreq(w.shape[-2], dtype=torch.float64, device=w.device)
    fx = torch.fft.fftfreq(w.shape[-1], dtype=torch.float64, device=w.device)
    r = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    keep = torch.ones_like(r, dtype=torch.bool)
    keep[0, 0] = False                                                   # DC
    return (A[:, keep] * r[keep]).sum(-1) / A[:, keep].sum(-1)


def tgate_metrics(emb, t_emb):
    g = tgate_gains(emb, t_emb).double()                                 # (b, T)
    nb0, nu = channel_norms(emb)
    P = g * (nb0.double() * nu.double())[:, None]
    cen = freq_centroid(emb.proj1.weight)
    return {
        "g": g, "rel_gain": g / g.mean(dim=1, keepdim=True), "power": P,
        "b0_norm": nb0.double(), "u_norm": nu.double(),
        "var_g": g.var(dim=0, unbiased=False), "var_P": P.var(dim=0, unbiased=False),
        "centroid": cen,
        "spearman": torch.tensor([spearman(cen, P[:, i]) for i in range(P.shape[1])],
                                 dtype=torch.float64),
    }


# ── embed_mix_k ──────────────────────────────────────────────────────────────

def mix_alpha(emb, z, t_emb):
    """Routing weights (B, H*W, K) of TimeCondPatchEmbed's mix branch, from the
    module's own layers (the same lines as its forward). t_emb: (B, D)."""
    u = emb.proj1(z)                                                     # (B, b, h, w)
    st = F.silu(t_emb)
    a = u.square().permute(0, 2, 3, 1)                                   # (B, h, w, b)
    s = 1 + emb.mix_scale(st)                                            # (B, 1)
    logits = (s[:, None, None, :] * emb.mix_router(a)
              + emb.mix_bias(st)[:, None, None, :])                      # (B, h, w, K)
    alpha = logits.softmax(dim=-1)
    return alpha.reshape(alpha.shape[0], -1, alpha.shape[-1])


def alpha_stats(alpha):
    """alpha (..., K) over every patch -> usage, E[H], H(E), variance."""
    a = alpha.double().reshape(-1, alpha.shape[-1])
    usage = a.mean(dim=0)
    return {
        "usage": usage,
        "entropy_patch": -torch.special.xlogy(a, a).sum(-1).mean(),
        "entropy_usage": -torch.special.xlogy(usage, usage).sum(),
        "alpha_var": a.var(dim=0, unbiased=False),
    }


def delta_stats(emb):
    """Cosine (K, K) of the flattened dB_k and ||dB_k||_F / ||B0||_F."""
    flat = emb.mix_delta.double().reshape(emb.mix_delta.shape[0], -1)
    n = flat.norm(dim=1)
    cos = (flat @ flat.T) / (n[:, None] * n[None, :])
    cos[(n[:, None] * n[None, :]) == 0] = float("nan")
    return {"cosine": cos, "norm_ratio": n / emb.proj1.weight.double().norm()}


def mix_metrics(emb, t_emb, images, t_grid, noise_scale, seed, batch_size, device):
    out = {"usage": [], "entropy_patch": [], "entropy_usage": [], "alpha_var": []}
    for i, t in enumerate(t_grid.tolist()):
        gen = torch.Generator().manual_seed(seed + 1 + i)
        e = torch.randn(images.shape, generator=gen)
        tt = torch.tensor(t, device=device)
        alpha = []
        for s in range(0, images.shape[0], batch_size):
            x = images[s:s + batch_size].to(device)
            z = noisy(x, tt, e[s:s + batch_size].to(device), noise_scale)
            alpha.append(mix_alpha(emb, z, t_emb[i].expand(x.shape[0], -1)).cpu())
        st = alpha_stats(torch.cat(alpha))
        for k in out:
            out[k].append(st[k])
    res = {k: torch.stack(v) for k, v in out.items()}       # (T, K) or (T,)
    res.update(delta_stats(emb))
    res["log_k"] = torch.tensor(math.log(emb.mix_k), dtype=torch.float64)
    return res


def load_val_images(data_dir, input_size, n_images, seed):
    """(N, 3, H, W) in [-1, 1]: evaluate.py's val crop, the training mapping."""
    import torchvision
    import torchvision.transforms as T
    from src.utils import CenterCropArr
    ds = torchvision.datasets.ImageFolder(os.path.join(data_dir, "val"), transform=T.Compose([
        CenterCropArr(input_size), T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)]))
    n = min(int(n_images), len(ds))
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n]
    return torch.stack([ds[int(i)][0] for i in idx])


# ── outputs ──────────────────────────────────────────────────────────────────

def _jsonable(d):
    return {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in d.items()}


def plot_tgate(res, t, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order = torch.argsort(res["centroid"])
    ext = [float(t[0]), float(t[-1]), len(order) - 0.5, -0.5]
    for key, name, cmap, title in (
            ("rel_gain", "tgate_relgain_heatmap.png", "coolwarm",
             "relative gain g[c, t] / mean_t g[c, t]"),
            ("power", "tgate_power_heatmap.png", "viridis",
             "effective power g[c, t] ||B0[c]|| ||U[:, c]||")):
        m = res[key][order].numpy()
        kw = {}
        if key == "rel_gain":
            dev = max(abs(m.max() - 1), abs(m.min() - 1), 1e-12)
            kw = dict(vmin=1 - dev, vmax=1 + dev)
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(m, aspect="auto", cmap=cmap, extent=ext, **kw)
        ax.set_xlabel("t (1 = clean)")
        ax.set_ylabel("channel, sorted by frequency centroid (low -> high)")
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, name), dpi=120)
        plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, lab in zip(axes, ("var_g", "var_P"), ("g", "P")):
        ax.plot(t, res[key].numpy())
        ax.set_xlabel("t")
        ax.set_title(f"across-channel variance of {lab}")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "tgate_variance.png"), dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(t, res["spearman"].numpy())
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_ylim(-1, 1)
    ax.set_xlabel("t")
    ax.set_title("Spearman rho(centroid, P[:, t])")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "tgate_spearman.png"), dpi=120)
    plt.close(fig)


def plot_mix(res, t, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    K = res["usage"].shape[1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.stackplot(t, res["usage"].numpy().T, labels=[f"expert {k}" for k in range(K)])
    ax.set_xlim(float(t[0]), float(t[-1]))
    ax.set_ylim(0, 1)
    ax.set_xlabel("t (1 = clean)")
    ax.set_ylabel("mean usage E[alpha_k]")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mix_usage.png"), dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, res["entropy_patch"].numpy(), label="E[H(alpha)] (per patch)")
    ax.plot(t, res["entropy_usage"].numpy(), label="H(E[alpha]) (mean usage)")
    ax.axhline(float(res["log_k"]), color="grey", ls="--", label=f"log K = {float(res['log_k']):.3f}")
    ax.set_xlabel("t")
    ax.set_ylabel("nats")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mix_entropy.png"), dpi=120)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(res["cosine"].numpy(), vmin=-1, vmax=1, cmap="coolwarm")
    for i in range(K):
        for j in range(K):
            ax.text(j, i, f"{float(res['cosine'][i, j]):.2f}", ha="center", va="center", fontsize=8)
    ax.set_xticks(range(K))
    ax.set_yticks(range(K))
    ax.set_title("cosine of flattened dB_k")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mix_cosine.png"), dpi=120)
    plt.close(fig)


def print_summary(mode, res, t):
    if mode == "tgate":
        g, rho = res["g"], res["spearman"]
        print(f"  g            : min {g.min():.4f}  max {g.max():.4f}  mean {g.mean():.4f}")
        print(f"  rel gain     : min {res['rel_gain'].min():.4f}  max {res['rel_gain'].max():.4f}")
        print(f"  var_g over t : {res['var_g'].min():.3e} .. {res['var_g'].max():.3e}")
        print(f"  var_P over t : {res['var_P'].min():.3e} .. {res['var_P'].max():.3e}")
        print(f"  centroid     : {res['centroid'].min():.4f} .. {res['centroid'].max():.4f} cycles/px")
        ok = rho[~torch.isnan(rho)]
        rng = f"mean {ok.mean():+.3f}, [{ok.min():+.3f}, {ok.max():+.3f}]" if ok.numel() else "all NaN"
        print(f"  spearman rho : t={t[0]:.3f} {rho[0]:+.3f}  t={t[-1]:.3f} {rho[-1]:+.3f}  ({rng})")
    else:
        u = res["usage"]
        fmt = lambda v: " ".join(f"{float(x):.3f}" for x in v)
        print(f"  usage t={t[0]:.3f}  : {fmt(u[0])}")
        print(f"  usage t={t[-1]:.3f}  : {fmt(u[-1])}")
        print(f"  E[H(alpha)]  : {res['entropy_patch'].min():.4f} .. {res['entropy_patch'].max():.4f} "
              f"(log K = {float(res['log_k']):.4f})")
        print(f"  H(E[alpha])  : {res['entropy_usage'].min():.4f} .. {res['entropy_usage'].max():.4f}")
        K = res["cosine"].shape[0]
        off = res["cosine"][~torch.eye(K, dtype=torch.bool)]
        print(f"  cos(dB_k)    : off-diagonal {fmt(off)}")
        print(f"  ||dB||/||B0||: {fmt(res['norm_ratio'])}")


# ── main ─────────────────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--ema", type=int, default=1, choices=[1, 2])
    ap.add_argument("--data_dir", default=None, help="default: the config's experiment.data_dir")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_images", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    from scripts.evaluate import build_model
    from src.models.spatial_mamba import TimeCondPatchEmbed
    from src.train import Denoiser
    from src.utils import load_config, load_checkpoint, check_model_signature

    cfg = load_config(args.config)
    m_cfg = cfg["model"]
    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    net = build_model(cfg).to(dev)
    emb = net.x_embedder
    if not isinstance(emb, TimeCondPatchEmbed):
        raise SystemExit(f"{args.config}: embed_tgate and embed_mix_k are both off; "
                         "nothing to measure")
    mode = "tgate" if emb.tgate else "mix"
    denoiser = Denoiser(
        net=net, img_size=m_cfg["input_size"], num_classes=m_cfg["num_classes"],
        P_mean=cfg["diffusion"]["P_mean"], P_std=cfg["diffusion"]["P_std"],
        t_eps=cfg["diffusion"]["t_eps"], noise_scale=cfg["diffusion"]["noise_scale"],
        sampling_method=cfg["sampling"]["method"], num_sampling_steps=cfg["sampling"]["steps"],
        cfg_scale=cfg["cfg"]["cfg_scale"], cfg_interval=tuple(cfg["cfg"]["cfg_interval"]),
    )
    denoiser.init_ema()
    payload = load_checkpoint(args.checkpoint, denoiser, map_location=dev)
    check_model_signature(payload, cfg, what=f"checkpoint {args.checkpoint}")
    epoch = payload.get("epoch")
    del payload
    denoiser.eval()
    print(f"checkpoint {args.checkpoint} (epoch {epoch}), EMA{args.ema}, mode {mode}"
          + (f" K={emb.mix_k}" if mode == "mix" else ""))

    images = None
    if mode == "mix":
        data_dir = args.data_dir or cfg["experiment"].get("data_dir", "./data")
        images = load_val_images(data_dir, m_cfg["input_size"], args.n_images, args.seed)
        print(f"images: {images.shape[0]} from {os.path.join(data_dir, 'val')} (seed {args.seed})")

    t = T_GRID.to(dev)
    with torch.no_grad(), denoiser.swap_ema(args.ema):
        t_emb = net.t_embedder(t).float()
        if mode == "tgate":
            res = tgate_metrics(emb, t_emb)
        else:
            res = mix_metrics(emb, t_emb, images, t, denoiser.noise_scale,
                              args.seed, args.batch_size, dev)
    res = {k: v.detach().cpu() for k, v in res.items()}

    os.makedirs(args.out_dir, exist_ok=True)
    t_list = T_GRID.tolist()
    meta = {"config": args.config, "checkpoint": args.checkpoint, "ema": args.ema,
            "epoch": epoch, "mode": mode, "K": emb.mix_k if mode == "mix" else None,
            "time_embed": getattr(net, "time_embed", "sinusoidal"),
            "bottleneck_dim": emb.proj1.out_channels, "t": t_list,
            "n_images": None if images is None else int(images.shape[0]),
            "seed": args.seed, "noise_scale": denoiser.noise_scale}
    path = os.path.join(args.out_dir, "embed_diag.json")
    with open(path, "w") as f:
        json.dump({"meta": meta, mode: _jsonable(res)}, f, indent=1)
    (plot_tgate if mode == "tgate" else plot_mix)(res, T_GRID, args.out_dir)
    print(f"wrote {path} and the {mode} PNGs to {args.out_dir}")
    print_summary(mode, res, t_list)
    return res


if __name__ == "__main__":
    main()
