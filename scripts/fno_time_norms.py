"""
scripts/fno_time_norms.py
=========================
How large is the time embedding next to the class embedding in the adaLN
vector c = t_emb + y_emb? Print only, for either time_embed (sinusoidal | fno):

    t_emb  : mean / min / max of ||t_embedder(t)|| over n_t values of t in [0, 1]
    y_emb  : mean ||y_embedder(y)|| over the num_classes real classes (null excluded)
    ratio  : mean ||t_emb|| / mean ||y_emb||

time_norm_stats() is shared by tests/test_fno_time_cpu.py (check D, the models
at init) and the FNO-time notebook (the trained model). The CLI loads a
checkpoint exactly as scripts/evaluate.py does (Denoiser, load_checkpoint,
check_model_signature, swap_ema) and measures the chosen EMA's weights.

Run from the repo root:
    PYTHONPATH=. python scripts/fno_time_norms.py --config <yaml> [--checkpoint <pt>] [--ema 1|2]
Without --checkpoint it measures the model at init (seed from the config).
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch


@torch.no_grad()
def time_norm_stats(net, num_classes, n_t=101):
    """dict of t_mean, t_min, t_max, y_mean, ratio (floats) for net's embedders,
    computed in fp32 on net's device."""
    dev = next(net.parameters()).device
    t = torch.linspace(0, 1, n_t, device=dev)
    tn = net.t_embedder(t).float().norm(dim=-1)
    yn = net.y_embedder(torch.arange(num_classes, device=dev)).float().norm(dim=-1)
    out = dict(t_mean=tn.mean().item(), t_min=tn.min().item(), t_max=tn.max().item(),
               y_mean=yn.mean().item())
    out["ratio"] = out["t_mean"] / out["y_mean"]
    return out


def format_stats(name, s):
    return (f"{name}: ||t_emb|| mean {s['t_mean']:.4f} (min {s['t_min']:.4f}, "
            f"max {s['t_max']:.4f}) | ||y_emb|| mean {s['y_mean']:.4f} | "
            f"ratio ||t_emb|| / ||y_emb|| {s['ratio']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None, help="omit: the model at init")
    ap.add_argument("--ema", type=int, default=1, choices=[1, 2])
    ap.add_argument("--n_t", type=int, default=101)
    args = ap.parse_args()

    from scripts.evaluate import build_model
    from src.utils import load_config, load_checkpoint, check_model_signature

    cfg = load_config(args.config)
    m_cfg = cfg["model"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(cfg["experiment"].get("seed", 0))
    net = build_model(cfg).to(dev).eval()
    te = getattr(net, "time_embed", "sinusoidal")
    if args.checkpoint is None:
        print(format_stats(f"{te}, at init", time_norm_stats(net, m_cfg["num_classes"], args.n_t)))
        return

    from src.train import Denoiser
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
    print(f"checkpoint {args.checkpoint} (epoch {payload.get('epoch')})")
    del payload
    with denoiser.swap_ema(args.ema):
        s = time_norm_stats(net, m_cfg["num_classes"], args.n_t)
    print(format_stats(f"{te}, trained, EMA{args.ema}", s))


if __name__ == "__main__":
    main()
