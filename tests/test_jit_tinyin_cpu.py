"""
tests/test_jit_tinyin_cpu.py
============================
CPU-only checks of the two Tiny-ImageNet JiT-S/8 attention runs
(model: jit, src/models/jit.py):

  configs/tiny_imagenet/jit-s2-attn.yaml              adaLN only     32,728,896 params
  configs/tiny_imagenet/jit-s2-attn-incontext-m8.yaml 8 class tokens 32,731,968 params
                                                      from block 4

Checks:
  A. configs: the model section is exactly the expected keys and values; the
     experiment section equals jit-s2-spatial-nogate.yaml's except name and
     model; training / diffusion / cfg / sampling / checkpoint equal it
     except checkpoint.output_dir, both as parsed YAML and as raw text.
  B. scripts/run_experiment.py and scripts/evaluate.py build_model give the
     same keys (in order) and the same tensors at the same seed, with the
     exact param counts above.
  C. CPU forward at batch 2 returns (2, 3, 64, 64), finite, for both.
  D. token flow (block hooks, every weight perturbed so no block is the
     identity): m8 has 64 tokens in blocks 0-3 and 64 + 8
     in blocks 4-11, block 4's first 8 input rows are exactly
     y_emb + incontext_pos_embed, the RoPE passed skips 0 tokens before block
     4 and 8 from it, and final_layer receives block 11's output without the
     8 tokens (64 rows); m0 has 64 tokens and a RoPE skipping 0 everywhere.
  E. model_signature: the two configs differ in in_context_len and
     in_context_start only; check_model_signature accepts each config's own
     signature and refuses the other's, both ways.

build_model is taken out of the two scripts with ast (as in
tests/test_spatial_embed_cond_cpu.py), so torchvision, which both scripts
import at the top, is not needed.

Run from the repo root:
    PYTHONPATH=. python tests/test_jit_tinyin_cpu.py
"""
import ast
import copy
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

try:
    import torch
    import yaml
except ImportError as e:                                    # pragma: no cover
    print(f"SKIP (torch / yaml not importable here): {e}")
    sys.exit(0)

from src.utils import model_signature, signature_diff, check_model_signature  # noqa: E402

BASE_CFG = "configs/tiny_imagenet/jit-s2-spatial-nogate.yaml"
CFGS = {"m0": "configs/tiny_imagenet/jit-s2-attn.yaml",
        "m8": "configs/tiny_imagenet/jit-s2-attn-incontext-m8.yaml"}
EXPECTED_PARAMS = {"m0": 32_728_896, "m8": 32_731_968}
MODEL_KEYS = dict(input_size=64, patch_size=8, in_channels=3, hidden_size=384, depth=12,
                  num_heads=6, mlp_ratio=4.0, bottleneck_dim=128, num_classes=200,
                  attn_drop=0.0, proj_drop=0.0)
EXPECTED_MODEL = {"m0": dict(MODEL_KEYS, in_context_len=0, in_context_start=0),
                  "m8": dict(MODEL_KEYS, in_context_len=8, in_context_start=4)}
EXPECTED_NAME = {"m0": ("jit-s2-attn-tinyin", "experiments/tiny_imagenet/jit-s2-attn"),
                 "m8": ("jit-s2-attn-tinyin-incontext-m8",
                        "experiments/tiny_imagenet/jit-s2-attn-incontext-m8")}
RECIPE = ("training", "diffusion", "cfg", "sampling", "checkpoint")
N_IMG, M = 64, 8


def read(rel):
    return open(os.path.join(REPO_ROOT, rel), encoding="utf-8").read()


def load_build_model(rel):
    path = os.path.join(REPO_ROOT, rel)
    fn = next(n for n in ast.parse(read(rel)).body
              if isinstance(n, ast.FunctionDef) and n.name == "build_model")
    ns = {}
    exec(compile(ast.Module([fn], []), path, "exec"), ns)
    return ns["build_model"]


def recipe_text(rel):
    """Raw text from 'training:' to the end, the output_dir line dropped."""
    s = read(rel)
    s = s[s.index("\ntraining:"):]
    return "\n".join(l for l in s.splitlines() if not l.strip().startswith("output_dir:"))


def n_params(net):
    return sum(p.numel() for p in net.parameters())


base = yaml.safe_load(read(BASE_CFG))
cfgs = {k: yaml.safe_load(read(v)) for k, v in CFGS.items()}


# ═══ A. configs ══════════════════════════════════════════════════════════════
for k, cfg in cfgs.items():
    assert cfg["model"] == EXPECTED_MODEL[k], (k, cfg["model"])
    assert list(cfg["model"]) == list(EXPECTED_MODEL[k]), k
    exp = dict(cfg["experiment"])
    assert (exp.pop("name"), exp.pop("model")) == (EXPECTED_NAME[k][0], "jit"), k
    bexp = dict(base["experiment"])
    bexp.pop("name"), bexp.pop("model")
    assert exp == bexp and exp["seed"] == 42, (k, exp)
    assert list(cfg) == list(base), (k, list(cfg))
    for sec in RECIPE:
        a, b = dict(cfg[sec]), dict(base[sec])
        if sec == "checkpoint":
            assert a.pop("output_dir") == EXPECTED_NAME[k][1], k
            b.pop("output_dir")
        assert a == b, (k, sec)
    assert recipe_text(CFGS[k]) == recipe_text(BASE_CFG), k
print("A  configs: model keys exact; experiment / training / diffusion / cfg / sampling / "
      "checkpoint == jit-s2-spatial-nogate.yaml except name, model and output_dir "
      "(parsed and raw text)")


# ═══ B. both build_models ════════════════════════════════════════════════════
bm_train = load_build_model("scripts/run_experiment.py")
bm_eval = load_build_model("scripts/evaluate.py")
nets = {}
for k, cfg in cfgs.items():
    torch.manual_seed(0)
    a = bm_train(copy.deepcopy(cfg))
    torch.manual_seed(0)
    b = bm_eval(copy.deepcopy(cfg))
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb), k
    for name in sa:
        assert torch.equal(sa[name], sb[name]), (k, name)
    assert type(a).__name__ == "JiT", k
    assert n_params(a) == n_params(b) == EXPECTED_PARAMS[k], (k, n_params(a))
    assert (a.in_context_len, a.in_context_start) == \
        (cfg["model"]["in_context_len"], cfg["model"]["in_context_start"]), k
    nets[k] = a.eval()
assert EXPECTED_PARAMS["m8"] - EXPECTED_PARAMS["m0"] == M * 384
print(f"B  train build_model == eval build_model (same keys, tensors equal); "
      f"m0 {EXPECTED_PARAMS['m0']:,} / m8 {EXPECTED_PARAMS['m8']:,} params")


# ═══ C + D. forward, token flow ══════════════════════════════════════════════
torch.manual_seed(1)
x = torch.randn(2, 3, 64, 64)
t = torch.rand(2)
y = torch.tensor([0, 5])
for k, net0 in nets.items():
    # adaLN-Zero makes every block the identity at init; perturb every weight so
    # the strip / no-re-prepend checks below see blocks that change the tokens
    net = copy.deepcopy(net0)
    g = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for p in net.parameters():
            p.add_(0.02 * torch.randn(p.shape, generator=g))
    L_in, rope_cls, blk_in, blk_out, fl_in = [], [], {}, {}, []
    hooks = []
    for i, blk in enumerate(net.blocks):
        def pre(mod, args, kwargs, i=i):
            L_in.append(args[0].shape[1])
            rope_cls.append(kwargs["feat_rope"].num_cls_token)
            blk_in[i] = args[0].detach().clone()
        def post(mod, args, kwargs, out, i=i):
            blk_out[i] = out.detach().clone()
        hooks.append(blk.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(blk.register_forward_hook(post, with_kwargs=True))
    hooks.append(net.final_layer.register_forward_pre_hook(
        lambda mod, args: fl_in.append(args[0].detach().clone())))
    with torch.no_grad():
        out = net(x, t, y)
        y_emb = net.y_embedder(y)
    for h in hooks:
        h.remove()

    assert out.shape == (2, 3, 64, 64) and torch.isfinite(out).all(), k
    depth = len(net.blocks)
    start, m = net.in_context_start, net.in_context_len
    assert all(not torch.equal(blk_in[i], blk_out[i]) for i in range(depth)), k
    assert len(fl_in) == 1 and fl_in[0].shape == (2, N_IMG, 384), k
    if m == 0:
        assert L_in == [N_IMG] * depth, (k, L_in)
        assert rope_cls == [0] * depth, (k, rope_cls)
        assert torch.equal(fl_in[0], blk_out[depth - 1]), k
    else:
        assert L_in == [N_IMG] * start + [N_IMG + m] * (depth - start), (k, L_in)
        assert rope_cls == [0] * start + [m] * (depth - start), (k, rope_cls)
        # prepended once, at block `start`: y_emb + slot embedding, then the image tokens
        ctx = y_emb[:, None, :].expand(-1, m, -1) + net.incontext_pos_embed
        assert torch.equal(blk_in[start][:, :m], ctx), k
        assert torch.equal(blk_in[start][:, m:], blk_out[start - 1]), k
        for i in range(start + 1, depth):        # never re-prepended
            assert torch.equal(blk_in[i], blk_out[i - 1]), (k, i)
        # stripped once, before the final layer
        assert torch.equal(fl_in[0], blk_out[depth - 1][:, m:]), k
    print(f"   {k}: out {tuple(out.shape)}, tokens per block {L_in}, "
          f"RoPE skip {rope_cls}, final layer {fl_in[0].shape[1]}")
assert (nets["m8"].in_context_start, nets["m8"].in_context_len) == (4, M)
print("C  CPU forward at batch 2 -> (2, 3, 64, 64), finite, both configs")
print("D  m8: 64 tokens in blocks 0-3, 72 in blocks 4-11, prepended once at block 4 as "
      "y_emb + incontext_pos_embed, RoPE num_cls_token 0 then 8, stripped before "
      "final_layer; m0: 64 everywhere")


# ═══ E. signatures ═══════════════════════════════════════════════════════════
sigs = {k: model_signature(cfg) for k, cfg in cfgs.items()}
assert sigs["m0"]["model"] == sigs["m8"]["model"] == "jit"
diff = signature_diff(sigs["m0"], sigs["m8"])
assert diff == {"in_context_len": (0, 8), "in_context_start": (0, 4)}, diff


def refused(saved, cfg):
    try:
        check_model_signature({"model_signature": saved}, cfg)
    except ValueError:
        return True
    return False


for k, cfg in cfgs.items():
    assert check_model_signature({"model_signature": sigs[k]}, cfg) is True, k
assert refused(sigs["m0"], cfgs["m8"]) and refused(sigs["m8"], cfgs["m0"])
print(f"E  signatures differ in {sorted(diff)} only; each config accepts its own and "
      f"refuses the other's, both ways")

print("\nALL CHECKS PASSED")
