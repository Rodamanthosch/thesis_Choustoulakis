"""
scripts/evaluate.py
===================
Evaluate a trained checkpoint: FID, IS, MACs, params, throughput.

Usage:
    python scripts/evaluate.py \\
        --config  configs/cifar10/jit-s-baseline.yaml \\
        --checkpoint experiments/cifar10/jit-s-baseline/checkpoint-best.pt \\
        --n_samples 10000 \\
        --ema 1

    # Use 50000 samples for official FID (slower):
    python scripts/evaluate.py \\
        --config  configs/cifar10/jit-s-baseline.yaml \\
        --checkpoint experiments/cifar10/jit-s-baseline/checkpoint-best.pt \\
        --n_samples 50000

    # CFG sweep (paper Fig. 6):
    python scripts/evaluate.py --config ... --checkpoint ... \\
        --cfg_scale 2.5 --cfg_interval 0.1 1.0 --ode_steps 50 --seed 42

PATCHES:
  BUG #3  — Real reference uses the FULL 50K CIFAR-10 training set
            (was: truncated to n_samples). Required for canonical FID protocol.
  BUG #7  — CLI overrides for --cfg_scale, --cfg_interval, --ode_steps, --seed
            for paper-faithful CFG sweep ablations.
  BUG #8  — Equal-per-class label distribution (was: random uniform labels).
            Matches LTH14/JiT engine_jit.py line 87-91.
  BUG #9  — Seeded torch RNG at start of main() for reproducible generation.
  BUG #20 — FLOPs/MACs/params now computed via src/flops_counter.py
            (was: thop, which silently misses nn.Embedding params AND the
            SDPA attention matmuls). Replaces the thop call in section 1.
  JiT-SAMPLING-AMP — sampling.amp: true (config) samples under bf16 autocast,
            as LTH14/JiT engine_jit.py evaluate() does (line 109). Default off
            (fp32 sampling, every earlier result); the ImageNet-256 configs
            turn it on. --sampling_amp 0|1 overrides the config.
  JiT-FID — ImageNet-1k at 256/512 (src/utils.py uses_jit_fid) is scored as
            LTH14/JiT engine_jit.py does: 50K samples by default, against the
            precomputed train-set stats fid_stats/jit_in{256,512}_stats.npz,
            with LTH14's torch-fidelity fork (both pinned, stats sha256-checked),
            no fallback. No real-image folder is written. Tiny-ImageNet and
            CIFAR-10 are unchanged (10K default, folder reference).
  STALE-SAMPLES — eval/generated/ is shared by every checkpoint and CFG value
            of a run and files were only overwritten, so a smaller --n_samples
            after a larger one scored the leftovers too. Its PNGs are now
            cleared before sampling, and scoring refuses to run unless the
            folder holds exactly n_samples images.
"""

import argparse, os, sys, json, math
import torch
import torchvision
import torchvision.transforms as T
from torchvision.utils import save_image
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.train import Denoiser
from src.utils import (
    load_config, load_checkpoint, evaluate_fid_is, measure_throughput, CenterCropArr,
    uses_jit_fid, jit_fid_stats_path, ensure_jit_torch_fidelity, evaluate_fid_is_jit,
    check_model_signature,
)


def build_model(cfg):
    arch = cfg["experiment"]["model"]
    m    = cfg["model"]
    if arch == "jit":
        from src.models.jit import JiT
        return JiT(
            input_size=m["input_size"], patch_size=m["patch_size"],
            in_channels=m["in_channels"], hidden_size=m["hidden_size"],
            depth=m["depth"], num_heads=m["num_heads"], mlp_ratio=m["mlp_ratio"],
            attn_drop=m["attn_drop"], proj_drop=m["proj_drop"],
            num_classes=m["num_classes"], bottleneck_dim=m["bottleneck_dim"],
            in_context_len=m.get("in_context_len", 0),
            in_context_start=m.get("in_context_start", 0),
        )
    elif arch == "vim":
        from src.models.vim import JiTViM
        return JiTViM(
            input_size=m["input_size"], patch_size=m["patch_size"],
            in_channels=m["in_channels"], hidden_size=m["hidden_size"],
            depth=m["depth"], num_heads=m["num_heads"], mlp_ratio=m["mlp_ratio"],
            attn_drop=m["attn_drop"], proj_drop=m["proj_drop"],
            num_classes=m["num_classes"], bottleneck_dim=m["bottleneck_dim"],
            d_state=m.get("d_state", 16), d_conv=m.get("d_conv", 4),
            expand=m.get("expand", 1),
            in_context_len=m.get("in_context_len", 0),
            in_context_start=m.get("in_context_start", 0),
            cond_init=m.get("cond_init", "none"),
        )
    elif arch == "vmamba":
        from src.models.vmamba import JiTVMamba
        return JiTVMamba(
            input_size=m["input_size"], patch_size=m["patch_size"],
            in_channels=m["in_channels"], hidden_size=m["hidden_size"],
            depth=m["depth"], num_heads=m["num_heads"], mlp_ratio=m["mlp_ratio"],
            attn_drop=m["attn_drop"], proj_drop=m["proj_drop"],
            num_classes=m["num_classes"], bottleneck_dim=m["bottleneck_dim"],
            d_state=m.get("d_state", 16), d_conv=m.get("d_conv", 3),
            expand=m.get("expand", 1), K=m.get("K", 4),
            in_context_len=m.get("in_context_len", 0),
            in_context_start=m.get("in_context_start", 0),
            in_context_content=m.get("in_context_content", "time_class"),
            in_context_layout=m.get("in_context_layout", "prefix"),
            state_init=m.get("state_init", "none"),
            ssc=m.get("ssc", "none"),
            adaln_cond=m.get("adaln_cond", "full"),
            ssc_z_mlp=m.get("ssc_z_mlp", False),
            ffn=m.get("ffn", "swiglu"),
            norm=m.get("norm", "rmsnorm"),
            derf_alpha_init=m.get("derf_alpha_init", 0.5),
            ssm_norm=m.get("ssm_norm", "none"),
            feature_rope=m.get("feature_rope", "none"),
            feature_rope_theta=m.get("feature_rope_theta", 10000.0),
            a_tie=m.get("a_tie", "none"),
            bc_rope=m.get("bc_rope", "none"),
            bc_rope_theta=m.get("bc_rope_theta", 10.0),
            scan_paths=tuple(m.get("scan_paths", [0, 1, 2, 3])),
            aux_tokens=m.get("aux_tokens", "none"),
            aux_tokens_start=m.get("aux_tokens_start", 0),
        )
    elif arch == "spatial_mamba":
        from src.models.spatial_mamba import JiTSpatialMamba
        return JiTSpatialMamba(
            input_size=m["input_size"], patch_size=m["patch_size"],
            in_channels=m["in_channels"], hidden_size=m["hidden_size"],
            depth=m["depth"], num_heads=m["num_heads"], mlp_ratio=m["mlp_ratio"],
            attn_drop=m["attn_drop"], proj_drop=m["proj_drop"],
            num_classes=m["num_classes"], bottleneck_dim=m["bottleneck_dim"],
            d_state=m.get("d_state", 1), d_conv=m.get("d_conv", 3),
            expand=m.get("expand", 1), gate=m.get("gate", True),
            sasf_dilations=tuple(m.get("sasf_dilations", (1, 3, 5))),
            lpu=m.get("lpu", "none"),
            sasf_state_kernels=m.get("sasf_state_kernels", "shared"),
            grad_checkpoint=m.get("grad_checkpoint", False),
            ffn=m.get("ffn", "swiglu"),
            norm=m.get("norm", "rmsnorm"),
            derf_alpha_init=m.get("derf_alpha_init", 0.5),
            in_context_len=m.get("in_context_len", 0),
            in_context_start=m.get("in_context_start", 0),
            in_context_content=m.get("in_context_content", "class"),
            in_context_positions=m.get("in_context_positions", None),
            aux_tokens=m.get("aux_tokens", "none"),
            aux_tokens_start=m.get("aux_tokens_start", 0),
            dwconv_can=m.get("dwconv_can", False),
            sasf_can=m.get("sasf_can", False),
            ssm_norm=m.get("ssm_norm", "none"),
            feature_rope=m.get("feature_rope", "none"),
            feature_rope_theta=m.get("feature_rope_theta", 10000.0),
            register_ca_mode=m.get("register_ca_mode", "none"),
            register_ca_width=m.get("register_ca_width", 256),
            register_ca_heads=m.get("register_ca_heads", 4),
            register_lpu=m.get("register_lpu", "legacy"),
            time_embed=m.get("time_embed", "sinusoidal"),
            fno_init=m.get("fno_init", "mpdit"),
            embed_tgate=m.get("embed_tgate", False),
            embed_mix_k=m.get("embed_mix_k", 0),
            state_fusion=m.get("state_fusion", "sasf"),
        )
    elif arch == "vmamba2":
        from src.models.vmamba2 import JiTVMamba2
        return JiTVMamba2(
            input_size=m["input_size"], patch_size=m["patch_size"],
            in_channels=m["in_channels"], hidden_size=m["hidden_size"],
            depth=m["depth"], num_heads=m["num_heads"], mlp_ratio=m["mlp_ratio"],
            attn_drop=m["attn_drop"], proj_drop=m["proj_drop"],
            num_classes=m["num_classes"], bottleneck_dim=m["bottleneck_dim"],
            d_state=m.get("d_state", 16), d_conv=m.get("d_conv", 3),
            expand=m.get("expand", 1), K=m.get("K", 4),
            nheads=m.get("nheads", None),
            chunk_size=m.get("chunk_size", 64),
            force_fp32=m.get("force_fp32", False),
            ffn=m.get("ffn", "swiglu"),
            norm=m.get("norm", "rmsnorm"),
            derf_alpha_init=m.get("derf_alpha_init", 0.5),
        )
    elif arch == "vmamba_sasf":
        from src.models.vmamba_sasf import JiTVMambaSASF
        return JiTVMambaSASF(
            input_size=m["input_size"], patch_size=m["patch_size"],
            in_channels=m["in_channels"], hidden_size=m["hidden_size"],
            depth=m["depth"], num_heads=m["num_heads"], mlp_ratio=m["mlp_ratio"],
            attn_drop=m["attn_drop"], proj_drop=m["proj_drop"],
            num_classes=m["num_classes"], bottleneck_dim=m["bottleneck_dim"],
            d_state=m.get("d_state", 1), d_conv=m.get("d_conv", 3),
            expand=m.get("expand", 1), K=m.get("K", 4),
            sasf_dilations=tuple(m.get("sasf_dilations", (1, 3, 5))),
            ffn=m.get("ffn", "swiglu"),
            norm=m.get("norm", "rmsnorm"),
            derf_alpha_init=m.get("derf_alpha_init", 0.5),
        )
    elif arch == "spatial_global":
        from src.models.spatial_global import JiTSpatialGlobal
        return JiTSpatialGlobal(
            input_size=m["input_size"], patch_size=m["patch_size"],
            in_channels=m["in_channels"], hidden_size=m["hidden_size"],
            depth=m["depth"], num_heads=m["num_heads"], mlp_ratio=m["mlp_ratio"],
            attn_drop=m["attn_drop"], proj_drop=m["proj_drop"],
            num_classes=m["num_classes"], bottleneck_dim=m["bottleneck_dim"],
            d_state=m.get("d_state", 1), d_conv=m.get("d_conv", 3),
            expand=m.get("expand", 1), gate=m.get("gate", True),
            sasf_dilations=tuple(m.get("sasf_dilations", (1, 3, 5))),
            lpu=m.get("lpu", "none"),
            grad_checkpoint=m.get("grad_checkpoint", False),
            ffn=m.get("ffn", "swiglu"),
            norm=m.get("norm", "rmsnorm"),
            derf_alpha_init=m.get("derf_alpha_init", 0.5),
            global_len=m.get("global_len", 8),
            global_start=m.get("global_start", 4),
            global_readback=m.get("global_readback", True),
            global_source=m.get("global_source", "tokens"),
            offset_bias=m.get("offset_bias", False),
            time_embed=m.get("time_embed", "sinusoidal"),
            fno_init=m.get("fno_init", "mpdit"),
            # in-context class tokens in the scan (offset sources only; asserted off otherwise)
            in_context_len=m.get("in_context_len", 0),
            in_context_start=m.get("in_context_start", 0),
            in_context_positions=m.get("in_context_positions", None),
            in_context_content=m.get("in_context_content", "class"),
            # spatial_mamba options: passed only so JiTSpatialGlobal can assert them off
            aux_tokens=m.get("aux_tokens", "none"),
            dwconv_can=m.get("dwconv_can", False),
            sasf_can=m.get("sasf_can", False),
            ssm_norm=m.get("ssm_norm", "none"),
            feature_rope=m.get("feature_rope", "none"),
            sasf_state_kernels=m.get("sasf_state_kernels", "shared"),
            register_ca_mode=m.get("register_ca_mode", "none"),
            register_lpu=m.get("register_lpu", "legacy"),
        )
    else:
        raise ValueError(f"Unknown model: {arch}. Choose jit | vim | vmamba | spatial_mamba | vmamba2 | vmamba_sasf | spatial_global")


# torch-fidelity scores every file with these extensions in the folder.
IMAGE_EXTS = (".png", ".jpg", ".jpeg")


def clear_generated(gen_dir):
    """Delete the PNGs an earlier evaluation left in gen_dir (this script is
    the folder's only writer). Returns how many were removed."""
    stale = [f for f in os.listdir(gen_dir) if f.lower().endswith(".png")]
    for f in stale:
        os.remove(os.path.join(gen_dir, f))
    return len(stale)


def check_generated(gen_dir, n_samples):
    """FID/IS read the whole folder: it must hold exactly this run's images."""
    n = sum(f.lower().endswith(IMAGE_EXTS) for f in os.listdir(gen_dir))
    if n != n_samples:
        raise RuntimeError(f"{gen_dir} holds {n} images, expected {n_samples}: "
                           f"FID/IS would score images from another run.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",     required=True,  help="Path to YAML config")
    parser.add_argument("--checkpoint", required=True,  help="Path to .pt checkpoint")
    parser.add_argument("--n_samples",  type=int, default=None,
                        help="Samples for FID/IS (default: config sampling.n_samples, else "
                             "50000 for ImageNet-1k, as JiT; 10000 otherwise)")
    parser.add_argument("--batch_size", type=int, default=200,   help="Generation batch size")
    parser.add_argument("--ema",        type=int, default=1,     choices=[1, 2], help="Which EMA to use (1 or 2)")
    parser.add_argument("--out_dir",    default=None, help="Where to save results (default: next to checkpoint)")
    parser.add_argument("--skip_fid",   action="store_true", help="Skip FID/IS (only run complexity)")
    # ─── BUG #7 FIX: CLI overrides for paper-faithful CFG sweep ablations ───
    parser.add_argument("--cfg_scale",    type=float, default=None,
                        help="Override cfg.cfg_scale from config (for CFG sweeps).")
    parser.add_argument("--cfg_interval", nargs=2, type=float, default=None,
                        metavar=("LOW", "HIGH"),
                        help="Override cfg.cfg_interval from config (e.g. --cfg_interval 0.1 1.0).")
    parser.add_argument("--ode_steps",    type=int, default=None,
                        help="Override sampling.steps from config.")
    parser.add_argument("--seed",         type=int, default=42,
                        help="Seed for reproducible generation (BUG #9 fix).")
    # ────────────────────────────────────────────────────────────────────────
    parser.add_argument("--sampling_amp", type=int, default=None, choices=[0, 1],
                        help="Override sampling.amp from config: 1 = bf16 autocast "
                             "sampling (JiT engine_jit.py), 0 = fp32.")
    parser.add_argument("--can_zero", nargs="*", default=[], choices=["dwconv", "sasf"],
                        help="spatial_mamba with dwconv_can / sasf_can: drop the "
                             "conditional kernel delta at these sites (static "
                             "kernels only) on the same checkpoint -- eval ablation.")
    parser.add_argument("--can_freeze", default=None, choices=["all", "class", "time"],
                        help="spatial_mamba with dwconv_can / sasf_can: replace dK at "
                             "--can_freeze_sites by an average of G(c(t, y)) on the same "
                             "checkpoint -- all: over t (training density) and the real "
                             "classes; class: over the real classes at the sample's t; "
                             "time: over t for the sample's class. Eval ablation.")
    parser.add_argument("--can_freeze_sites", nargs="+", default=["dwconv", "sasf"],
                        choices=["dwconv", "sasf"],
                        help="Sites --can_freeze applies to (default: both).")
    parser.add_argument("--global_freeze", default=None, choices=["all", "class", "time"],
                        help="spatial_global (global_source linear, or tokens in write-only "
                             "mode): replace each global block's image anchor source "
                             "S_l(t, y) by an average on the same checkpoint -- all: over t "
                             "(training density) and the real classes; class: over the real "
                             "classes at the sample's t; time: over t for the sample's class. "
                             "global_source linear_class (s_l has no t): time is the identity "
                             "and is refused, class == all. Eval ablation.")
    parser.add_argument("--grid", type=int, default=64,
                        help="Also save grid.png in out_dir: this many of the generated "
                             "samples, evenly spaced over the label order (0 = off). The "
                             "sampler is deterministic given its starting noise, so two evals "
                             "with the same --seed / --batch_size / --n_samples (e.g. plain vs "
                             "--can_freeze) draw the same noise for every index: their grids "
                             "compare image for image.")
    parser.add_argument("--allow_arch_mismatch", action="store_true",
                        help="Load a checkpoint whose stored model_signature differs from "
                             "the config's architecture (refused by default).")
    args = parser.parse_args()
    assert not (args.can_zero and args.can_freeze), "--can_zero and --can_freeze are exclusive"
    assert not (args.global_freeze and (args.can_zero or args.can_freeze)), \
        "--global_freeze is exclusive with --can_zero / --can_freeze"
    args.can_freeze_sites = sorted(set(args.can_freeze_sites))

    # ─── BUG #9 FIX: deterministic generation ──────────────────────────────
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    # ───────────────────────────────────────────────────────────────────────

    cfg    = load_config(args.config)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    m_cfg  = cfg["model"]
    s_cfg  = cfg["sampling"]
    c_cfg  = cfg["cfg"]

    # ─── BUG #7 FIX: apply CLI overrides before constructing Denoiser ───────
    if args.cfg_scale    is not None: c_cfg["cfg_scale"]    = args.cfg_scale
    if args.cfg_interval is not None: c_cfg["cfg_interval"] = list(args.cfg_interval)
    if args.ode_steps    is not None: s_cfg["steps"]        = args.ode_steps
    # ────────────────────────────────────────────────────────────────────────
    sampling_amp = bool(s_cfg.get("amp", False)) if args.sampling_amp is None \
        else bool(args.sampling_amp)

    # ImageNet-1k 256/512: JiT's FID protocol (see JiT-FID above).
    jit_fid = uses_jit_fid(cfg)
    # --n_samples > config sampling.n_samples > protocol default
    if args.n_samples is None:
        args.n_samples = s_cfg.get("n_samples") or (50000 if jit_fid else 10000)

    default_eval = "eval"                       # ablations never overwrite the plain eval
    if args.can_zero:
        default_eval += "_canzero_" + "_".join(sorted(args.can_zero))
    if args.can_freeze:
        default_eval += f"_canfreeze_{args.can_freeze}_" + "_".join(args.can_freeze_sites)
    if args.global_freeze:
        default_eval += f"_globalfreeze_{args.global_freeze}"
    out_dir = args.out_dir or os.path.join(os.path.dirname(args.checkpoint), default_eval)
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Evaluating  : {cfg['experiment']['name']}")
    print(f"  Checkpoint  : {args.checkpoint}")
    print(f"  EMA copy    : {args.ema}")
    print(f"  Samples     : {args.n_samples}")
    print(f"  FID ref     : {'LTH14/JiT train-set stats (official)' if jit_fid else 'image folder'}")
    print(f"  CFG scale   : {c_cfg['cfg_scale']}")
    print(f"  CFG interval: {c_cfg['cfg_interval']}")
    print(f"  ODE steps   : {s_cfg['steps']}")
    print(f"  Sampling    : {'bf16 autocast (JiT)' if sampling_amp else 'fp32'}")
    print(f"  Seed        : {args.seed}")
    if args.can_zero:
        print(f"  CAN zeroed  : {', '.join(args.can_zero)} (static kernels only)")
    if args.can_freeze:
        print(f"  CAN frozen  : {args.can_freeze} at {', '.join(args.can_freeze_sites)} "
              f"(dK averaged over {'t and class' if args.can_freeze == 'all' else args.can_freeze}"
              f"; generation only)")
    if args.global_freeze:
        over = {"all": "t and class", "class": "class", "time": "t"}[args.global_freeze]
        print(f"  Global frozen: {args.global_freeze} (S_l averaged over {over}; "
              f"generation only)")
    print(f"  Device      : {device}")
    print(f"{'='*60}\n")

    # Fetch the stats and the torch-fidelity fork BEFORE sampling 50K images,
    # so a download / install problem fails in seconds, not after hours.
    if jit_fid and not args.skip_fid:
        jit_stats = jit_fid_stats_path(m_cfg["input_size"])
        ensure_jit_torch_fidelity()
        print(f"✅ FID reference: {jit_stats} (sha256 ok)\n")

    # ── Build model + load checkpoint ────────────────────────────────────────
    net = build_model(cfg).to(device)
    denoiser = Denoiser(
        net=net, img_size=m_cfg["input_size"], num_classes=m_cfg["num_classes"],
        P_mean=cfg["diffusion"]["P_mean"], P_std=cfg["diffusion"]["P_std"],
        t_eps=cfg["diffusion"]["t_eps"], noise_scale=cfg["diffusion"]["noise_scale"],
        sampling_method=s_cfg["method"], num_sampling_steps=s_cfg["steps"],
        cfg_scale=c_cfg["cfg_scale"], cfg_interval=tuple(c_cfg["cfg_interval"]),
    )
    denoiser.init_ema()
    payload = load_checkpoint(args.checkpoint, denoiser, map_location=device)
    # The checkpoint's stored architecture must be the config's (shapes alone
    # cannot tell e.g. register_ca_mode or scan positions apart).
    check_model_signature(payload, cfg, allow_mismatch=args.allow_arch_mismatch,
                          what=f"checkpoint {args.checkpoint}")
    del payload
    print(f"✅ Checkpoint loaded\n")
    if args.can_zero:   # a module flag, not a weight: survives the EMA swap
        assert hasattr(net, "set_can_zero"), "--can_zero needs a spatial_mamba CAN model"
        net.set_can_zero(dwconv="dwconv" in args.can_zero, sasf="sasf" in args.can_zero)

    if args.can_freeze:
        assert hasattr(net, "set_can_freeze"), "--can_freeze needs a spatial_mamba CAN model"
    results = {"can_zero": sorted(args.can_zero)} if args.can_zero else {}
    if args.can_freeze:   # applied inside the EMA swap below (tables read the weights)
        results["can_freeze"] = {"mode": args.can_freeze, "sites": args.can_freeze_sites}
    if args.global_freeze:   # applied inside the EMA swap below (tables read the weights)
        assert hasattr(net, "set_global_freeze"), "--global_freeze needs a spatial_global model"
        assert not (args.global_freeze == "time"
                    and getattr(net, "global_source", None) == "linear_class"), (
            "global_source linear_class: s_l does not depend on t, so --global_freeze time "
            "is the identity; evaluate without --global_freeze")
        results["global_freeze"] = {"mode": args.global_freeze}

    # ── 1. Complexity (MACs, params, throughput) ──────────────────────────────
    # ─── BUG #20 FIX: use src/flops_counter.py instead of thop. ─────────────
    # thop silently misses nn.Embedding params (≈0.7M for 1000 classes) AND
    # the SDPA attention matmuls (≈5% of total for JiT-B/16). The new counter
    # uses fvcore with custom hooks for: scaled_dot_product_attention,
    # selective_scan_fn (ViM + VMamba), and causal_conv1d_fn (ViM).
    # ────────────────────────────────────────────────────────────────────────
    print("── Complexity ──────────────────────────────────────────────")
    try:
        from src.flops_counter import count_complexity, print_report
        complexity = count_complexity(
            net,
            img_size=m_cfg["input_size"],
            in_channels=m_cfg["in_channels"],
            num_classes=m_cfg["num_classes"],
            device=device,
        )
        # Print the full validity-checking report so we can verify the count.
        print_report(complexity, model_name=cfg["experiment"]["name"])

        results["params_M"]      = round(complexity["params_total"] / 1e6, 4)
        results["gmacs"]         = round(complexity["macs_total"] / 1e9, 4)
        results["gflops_strict"] = round(complexity["flops_strict_total"] / 1e9, 4)
        # Keep the old 'gflops' key as an alias for backward compatibility
        # (we report MACs there since that's the paper "Gflops" convention).
        results["gflops"]        = results["gmacs"]
    except Exception as e:
        print(f"  Complexity : skipped ({e})")
        # Minimal fallback so 'params_M' still gets logged.
        n_params = sum(p.numel() for p in net.parameters()) / 1e6
        print(f"  Parameters : {n_params:.2f} M")
        results["params_M"] = round(n_params, 2)

    if device == "cuda":
        tput = measure_throughput(net,
            input_shape=(128, 3, m_cfg["input_size"], m_cfg["input_size"]),
            device=device, num_classes=m_cfg["num_classes"])
        print(f"  Throughput : {tput:.0f} img/s  (batch=128, single forward)")
        results["throughput_img_per_sec"] = round(tput, 1)

    if args.skip_fid:
        print("\nSkipping FID/IS (--skip_fid set)")
        _save_results(results, out_dir)
        return

    # ── 2. Generate samples ───────────────────────────────────────────────────
    print(f"\n── Generating {args.n_samples} samples ─────────────────────────────")
    gen_dir  = os.path.join(out_dir, "generated")
    real_dir = os.path.join(out_dir, "real")
    os.makedirs(gen_dir, exist_ok=True)
    os.makedirs(real_dir, exist_ok=True)
    n_stale = clear_generated(gen_dir)
    if n_stale:
        print(f"  Removed {n_stale} images left in {gen_dir} by an earlier evaluation")

    # ─── BUG #8 FIX: equal-per-class labels (matches engine_jit.py) ──────────
    num_classes = m_cfg["num_classes"]
    assert args.n_samples % num_classes == 0, \
        f"n_samples ({args.n_samples}) must be divisible by num_classes ({num_classes}) " \
        f"for equal-per-class generation."
    per_class = args.n_samples // num_classes
    all_labels = torch.arange(num_classes).repeat_interleave(per_class).to(device)
    # ────────────────────────────────────────────────────────────────────────

    n_grid = min(max(args.grid, 0), args.n_samples)
    grid_idx = {k * args.n_samples // n_grid for k in range(n_grid)} if n_grid else set()
    grid_imgs = {}

    denoiser.eval()
    count = 0
    with torch.no_grad(), denoiser.swap_ema(args.ema):
        if args.can_freeze:   # after the swap: the averages read the EMA weights
            net.set_can_freeze(args.can_freeze, sites=args.can_freeze_sites,
                               P_mean=cfg["diffusion"]["P_mean"],
                               P_std=cfg["diffusion"]["P_std"])
        if args.global_freeze:   # after the swap: the averages read the EMA weights
            net.set_global_freeze(args.global_freeze, P_mean=cfg["diffusion"]["P_mean"],
                                  P_std=cfg["diffusion"]["P_std"])
        pbar = tqdm(total=args.n_samples, desc="Generating")
        while count < args.n_samples:
            bs = min(args.batch_size, args.n_samples - count)
            # ─── BUG #8 FIX: slice deterministic labels instead of random ───
            y  = all_labels[count:count + bs]
            # ────────────────────────────────────────────────────────────────
            # JiT samples under bf16 autocast (engine_jit.py evaluate()).
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=sampling_amp and device == "cuda"):
                imgs = denoiser.generate(y)
            imgs = ((imgs.float().clamp(-1, 1) + 1) / 2).cpu()
            for j in range(bs):
                save_image(imgs[j], f"{gen_dir}/{count+j:05d}.png")
                if count + j in grid_idx:
                    grid_imgs[count + j] = imgs[j]
            count += bs
            pbar.update(bs)
        pbar.close()
    print(f"✅ {count} images saved to {gen_dir}\n")
    check_generated(gen_dir, args.n_samples)
    if grid_imgs:   # same seed / batch size / n_samples -> same noise at every index
        save_image(torch.stack([grid_imgs[i] for i in sorted(grid_imgs)]),
                   os.path.join(out_dir, "grid.png"), nrow=math.ceil(math.sqrt(len(grid_imgs))))
        print(f"✅ grid.png: samples {min(grid_imgs)}, ..., {max(grid_imgs)} "
              f"(every {args.n_samples // n_grid}th, label order)\n")

    # ── 3–4. ImageNet-1k: FID / IS against JiT's precomputed stats ───────────
    if jit_fid:
        print("── FID / IS (LTH14/JiT protocol) ───────────────────────────")
        metrics = evaluate_fid_is_jit(gen_dir, jit_stats, device=device)
        k = args.n_samples // 1000
        print(f"  FID-{k}K  : {metrics['fid']:.2f}")
        print(f"  IS-{k}K   : {metrics['is_mean']:.2f} ± {metrics['is_std']:.2f}")
        results.update({
            f"fid_{k}k":     round(metrics["fid"], 2),
            f"is_mean_{k}k": round(metrics["is_mean"], 2),
            f"is_std_{k}k":  round(metrics["is_std"], 2),
            "fid_reference": os.path.basename(jit_stats),
        })
        _save_results(results, out_dir)
        return

    # ── 3. Save real images ───────────────────────────────────────────────────
    # ─── BUG #3 FIX: save the FULL training set as FID reference, not a subset.
    # Matches the canonical DDPM/EDM/Score-SDE CIFAR-10 FID protocol where the
    # reference distribution is estimated from all 50 000 training images.
    # ────────────────────────────────────────────────────────────────────────
    dataset = cfg["experiment"]["dataset"]
    data_dir = cfg["experiment"].get("data_dir", "./data")

    if dataset == "cifar10":
        real_ds = torchvision.datasets.CIFAR10(
            root=data_dir, train=True, download=True, transform=T.ToTensor()
        )
    elif dataset == "imagenet":
        real_ds = torchvision.datasets.ImageFolder(
            root=os.path.join(data_dir, "val"),
            # Same ADM crop as training (run_experiment.py / LTH14/JiT).
            transform=T.Compose([
                CenterCropArr(m_cfg["input_size"]),
                T.ToTensor(),
            ])
        )

    # If the real directory is already fully populated from a previous run,
    # skip regeneration (this folder is identical for every model so it can
    # be cached and shared across all evaluations).
    expected_real = len(real_ds)
    existing_real = len(os.listdir(real_dir)) if os.path.exists(real_dir) else 0
    if existing_real >= expected_real:
        print(f"── Real images already cached ({existing_real} files) ─────────")
    else:
        print(f"── Saving {expected_real} real images (full reference set) ────")
        for written, (img, _) in enumerate(real_ds):
            save_image(img, f"{real_dir}/{written:05d}.png")
        print(f"✅ {expected_real} real images saved to {real_dir}\n")

    # ── 4. FID + IS ───────────────────────────────────────────────────────────
    print("── FID / IS ────────────────────────────────────────────────")
    metrics = evaluate_fid_is(gen_dir, real_dir, device=device, n_samples=args.n_samples)
    k = args.n_samples // 1000
    print(f"  FID-{k}K  : {metrics['fid']:.2f}")
    print(f"  IS-{k}K   : {metrics['is_mean']:.2f} ± {metrics['is_std']:.2f}")
    results.update({
        f"fid_{k}k":    round(metrics["fid"], 2),
        f"is_mean_{k}k": round(metrics["is_mean"], 2),
        f"is_std_{k}k":  round(metrics["is_std"], 2),
    })

    _save_results(results, out_dir)


def _save_results(results, out_dir):
    path = os.path.join(out_dir, "eval_results.json")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n{'='*60}")
    print(f"  Results saved → {path}")
    print(f"  Summary:")
    for k, v in results.items():
        print(f"    {k}: {v}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
