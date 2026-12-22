# CLAUDE.md

Project conventions for Claude Code sessions in this repository.

## Git conventions

- Do **not** add `Co-Authored-By: Claude ...` trailers to commit messages.
- Do **not** add the "Generated with Claude Code" footer to pull request descriptions.

Commits are authored by Rodamanthos Choustoulakis only. GitHub reads
`Co-Authored-By` trailers and lists the co-author on the repository's
contributors page, which is not wanted here.

## Conditioning arms (JiT-S2-VMamba)

Every conditioning route is selected purely by config flags and the arms are
**mutually exclusive** (asserted in `JiTVMamba.__init__`): enable at most one of
`in_context_len > 0`, `state_init != "none"`, `ssc != "none"` per run. All
defaults reproduce the adaLN-Zero baseline byte-for-byte.

| Arm | Flags under `model:` |
|---|---|
| baseline (adaLN-Zero only) | all defaults |
| state-init | `state_init: dimsum` \| `learned` |
| SSC | `ssc: static` \| `bc` \| `abc` |
| in-context prefix | `in_context_len: K`, `in_context_content: class` \| `time_class`, `in_context_start: 4` |
| in-context row | the above **plus** `in_context_layout: row` |
| in-context diagonal | `in_context_len: K`, `in_context_content: class`, `in_context_start: 4`, `in_context_layout: diagonal` |

`in_context_layout` defaults to `prefix`; `row` requires `in_context_len` to be a
multiple of `grid_size` (and exactly `2 * grid_size` for `time_class`).

`diagonal` ties token e to grid cell (e·s, e·s), s = `grid_size // in_context_len`
(so `in_context_len` must divide `grid_size`; `class` content only). Unlike
`prefix` / `row`, which insert after `cross_scan` and are never flipped, its
position is permuted **with the image** (one gather per path,
`vmamba.py::diagonal_scan_index`): just before its cell in paths 0/2, just after
it in the reversed paths 1/3. Same params as `prefix` at the same length; model
token layout, persist & update and the strip are unchanged.

| 8×8, 8 tokens, per block (DWConv aside) | cells each token reads | cells each token writes to |
|---|---|---|
| `prefix` | 0 | 64 |
| `row` | 0, 28, 48, 60, 64, 64, 64, 64 | 64, 64, 64, 64, 64, 60, 48, 28 |
| `diagonal` | 64 | 64 |

The diagonal is our own placement: Mamba-R (arXiv 2405.14858) spaces registers
evenly in the flattened 1-D sequence only, and its 2-D shape depends on the grid
and register count (diagonal only for 14×14 with 12). What is taken from it is
the flip of the registers with the sequence. Tiny-IN
`jit-s2-vmamba-incontext-diagonal-class`: 31,034,688 params, blocks 4–11.
`tests/test_incontext_diagonal_cpu.py` proves `prefix` / `row` are bit-identical
to HEAD, the gather with 0 tokens is `cross_scan` / `cross_merge` bit for bit, the
placement against an independent derivation from `cross_scan`'s orders, the
round trip, and the read/write table per cell (row and prefix included);
`scripts/check_incontext_diagonal_cuda.py` is the GPU check.

`adaln_cond` is a **modifier of the SSC arm**, not an arm of its own (it does not
enter the `n_arms` count): it selects which residual branches adaLN still carries
`(t, y)` into. SSC can only modulate `B`/`C`(/`A`) *inside* the mixer, so
`mlp` is the honest "SSC replaces adaLN" comparison and `none` additionally
strips the FFN and the output head.

| `adaln_cond` | mixer branch | FFN branch + `FinalLayer` | S/12 params |
|---|---|---|---|
| `full` (default, `true`) | adaLN-Zero | adaLN-Zero | 31.62M (ssc-bc) |
| `mlp` | zero-init static bias | adaLN-Zero | 26.61M |
| `none` (`false`) | zero-init static bias | zero-init static bias | 21.01M |

Anything but `full` requires `ssc != "none"` and forbids the in-context prefix.
`ssc_z_mlp: true` (legal only when `adaln_cond != "full"`) gives SSC DiM-2's
dedicated `z = MLP(t, c)`; `z` goes to the **SSC path only**, while any surviving
adaLN keeps consuming the raw `c`. `none` keeps the parameter names the
notebooks' `install_noadaln.sh` used (`blocks.*.adaLN_bias`,
`final_layer.adaLN_bias`), so checkpoints from those runs still load.

## FFN variant (`ffn`)

`ffn` swaps the block FFN and is **orthogonal** to every conditioning arm (it
does not enter `n_arms`; combine it with any arm by adding one config key).
Both conv FFNs keep SwiGLU's param-matched width `int(mlp_ratio * D * 2/3)`
and use SiLU; `u` is the modulated `norm2(x)`, DW a depthwise 3×3 over the
H×W token grid.

| `ffn` | maths | per block (D=384) | Tiny-IN S/12 |
|---|---|---|---|
| `swiglu` (default) | `W2(SiLU(g)·v)`, `[g,v]=W1 u` | 1,182,080 | 31.03M |
| `convglu` (TransNeXt, GELU→SiLU) | `W2(SiLU(DW(g))·v)` | +10,240 | 31.15M |
| `glumbconv` (SANA Mix-FFN) | `s=DW(SiLU(W1 u))`, `[a,g]=s`, `W3(a·SiLU(g))`, no out bias | +20,096 | 31.27M |

In-context prefix tokens (the first `N - H·W` of `x`, for both layouts) are
not on the grid: they see only the conv's centre tap, so the FFN never mixes
prefix and image tokens. `tests/test_ffn_cpu.py` proves `swiglu` is
bit-identical to HEAD and that both conv FFNs match verbatim transcriptions of
the TransNeXt / SANA modules; `scripts/check_ffn_cuda.py` is the GPU check.

## Norm layer (`norm`)

`norm: derf` replaces every block's `norm1` / `norm2` and the head's
`norm_final` RMSNorm with Dynamic erf (Chen et al., "Stronger
Normalization-Free Transformers", CVPR 2026),
`Derf(x) = weight · erf(alpha·x + shift) + bias`: `alpha`, `shift` scalars
(init `derf_alpha_init` = 0.5, 0), `weight`, `bias` per channel (init 1, 0), computed
in fp32 like RMSNorm. These are the paper's pre-attention, pre-FFN and final
positions; SS2D's post-scan `out_norm` and Spatial-Mamba's `LN(y)` are not
pre-norms, are untested in the paper and stay LayerNorm. Like `ffn` it is
**orthogonal** to every arm (not in `n_arms`) and exists for `vmamba`,
`vmamba_sasf`, `spatial_mamba` and `vmamba2`. The swap
(`src/primitives.py::convert_rmsnorm_to_derf`) runs after `initialize_weights`
and draws no random numbers, so every other weight equals the RMSNorm model's
at the same seed; adaLN-Zero is kept (the paper's DiT recipe drops it for
point-wise norms, but its released code keeps it on DiT-B's blocks).

| `norm` | per swapped norm | Tiny-IN `jit-s2-vmamba-derf` |
|---|---|---|
| `rmsnorm` (default) | `weight` | 31,031,616 (baseline) |
| `derf` | + `bias`, `alpha`, `shift` (D + 2) | 31,041,266 (+25 × 386) |

`tests/test_derf_cpu.py` proves `rmsnorm` is bit-identical to HEAD for all four
models, that `Derf` matches a verbatim copy of the official `Dynamic_erf`, and
that exactly 2·depth + 1 norms are swapped with every baseline weight kept.

## Feature-level RoPE (`feature_rope`)

`src/feature_rope.py`, for `vmamba` and `spatial_mamba` only. A fixed rotation of
the mixer's **image features**, `rotated_features[position] = R(position) @
features[position]`, turning each adjacent channel pair by its own angle:
`[x0, x1] -> [x0 cos a - x1 sin a, x0 sin a + x1 cos a]`. No parameters, buffers
or RNG. It is a positional modifier (not in `n_arms`) added on top of the
additive sin-cos embedding, which stays.

| `model:` key | values | meaning |
|---|---|---|
| `feature_rope` | `none` (default) \| `1d` \| `2d_axial` | off \| row-major index \| row / column axes |
| `feature_rope_theta` | default `10000.0` | finite, positive; only read when active |

With D = `d_inner`, cell (r, c) of an H×W grid, integer coordinates from 0 and no
normalisation or interpolation:

| mode | needs | frequencies | angle of pair j |
|---|---|---|---|
| `1d` | D even | `omega[j] = theta ** (-2j/D)`, j < D/2 | `(r*W + c) * omega[j]` |
| `2d_axial` | 4 divides D | `omega[j] = theta ** (-4j/D)`, j < D/4 | first D/2 channels `r * omega[j]`, last D/2 `c * omega[j]` |

`2d_axial` is JiT's `VisionRotaryEmbeddingFast` construction taken over D feature
channels instead of head dimensions (bit-identical on an 8×8 grid). Angles and
tables are computed in fp32 and cached per (mode, theta, D, H, W, device, dtype)
at module level, outside inference mode and outside every `state_dict`.

Insertion point: `in_proj → DWConv2D → SiLU → FEATURE RoPE`, on the canonical
grid, in both mixers. In SS2D that is before `cross_scan`, so positions are never
recomputed per path; the rotated features feed x_proj (Δ, B, C), the scan and the
D skip term. In Spatial-Mamba they feed x_proj, the scan and `y = C·h + D·u`; the
gate branch `z` is not rotated. Condition tokens (prefix, row, diagonal, Spatial
positions) join after the rotation, so they are not rotated and do not shift an
image coordinate.

**This is an adaptation inspired by RRG-Mamba (Hou et al., IJCAI 2025), not a
reproduction.** Its Figure 2 places RoPE after DWConv + SiLU and before SS2D, but
Eq. (10) writes a query-key inner product without saying how that becomes the
sequence SS2D consumes, and the GDLM code was unavailable. Rotating the features
is our reading: there is no Q/K projection or similarity matrix, and the SSM
state, B and C are not rotated directly. RoFormer's relative-position guarantee
is a property of attention's Q-K product; do not claim it for the Mamba block.
DPB, the paper's extra gates and convolutions and its report generator are not
included. `vmamba_sasf`, `vmamba2` and `vim` are not ported.

| Tiny-IN config under `configs/tiny_imagenet/` | params (same as its source) |
|---|---|
| `jit-s2-vmamba-feature-rope-{1d,2d-axial}` (d_state 16) | 31,031,616 |
| `jit-s2-spatial-nogate-feature-rope-{1d,2d-axial}` (d_state 1) | 29,686,116 |

`tests/test_feature_rope_cpu.py` proves `none` is bit-identical to the pre-edit
models (mixers directly, and the full model with every weight perturbed), both
rotations against an independent loop-based reference on a rectangular grid, the
placement (pre-edit mixer + rotation spliced after its SiLU == new mixer; rotated
cells at their exact position in all four paths; tokens untouched), finite
forward + backward, strict loading both ways and the train / eval / profile
builders on the four configs. It uses the stubbed scan, so it does not exercise
the CUDA kernel; `scripts/check_feature_rope_cuda.py --pair vmamba|spatial --mode 1d|2d_axial`
is the GPU check, run by the four `notebooks/tiny_imagenet/*-feature-rope-*.ipynb`. Set `FEATURE_ROPE_REFERENCE_DIR` to compare against a saved copy
of the pre-edit tree; otherwise it uses the last commit before the feature.

## B/C RoPE (`bc_rope`) and A tied in pairs (`a_tie`)

`vmamba` only. RoPE on the scan's **key B and query C**, where it is actually
relative (unlike `feature_rope`). The scan reads
`y_i = Σ_j C_iᵀ(Π decay)B_j Δ_j x_j`; rotating B and C in adjacent d_state pairs
by their cell's 2-D position gives `(R_i C_i)ᵀ decay R_j B_j = C_iᵀ decay R(φ_j − φ_i) B_j`
**only if both states of every pair share A**. Mamba-1's A is free per
(channel, state), so `bc_rope` requires `a_tie: pairs`, which needs its own
control run. Both are modifiers (not in `n_arms`).

| `model:` key | values | meaning |
|---|---|---|
| `a_tie` | `none` (default) \| `pairs` | `A_logs` (K, d_inner, N/2), `repeat_interleave(2)` in forward; init = the baseline's even states, A = −[1,1,3,3,…,N−1,N−1]; needs even d_state |
| `bc_rope` | `none` (default) \| `2d_axial` | rotate B, C after x_proj's split (and after `ssm_norm`); pairs j < N/4 by row, the rest by column, `omega[j] = theta ** (-4j/N)` (feature_rope's 2d_axial over d_state); tables permuted by `cross_scan`, so a cell keeps its angle in all four paths |
| `bc_rope_theta` | default `10.0` | at d_state 16: 1, .56, .32, .18 rad/cell (θ = 1e4 would leave half the frequencies near zero on 8×8) |

`bc_rope` needs `a_tie: pairs`, d_state divisible by 4, K = 4, and is asserted
off with in-context tokens, `state_init` and SSC (no angle is defined for a
token / the virtual position; SSC offsets B, C). It combines with `ssm_norm`
and `feature_rope`. Δ, B and C still come from unrotated features, the stock
kernel is unchanged, angles are computed in the work dtype (≥ fp32), and B, C
reach the scan in their original dtype. Exactness is for the B/C product only:
the model still sees absolute position (sin-cos, DWConv padding, scan order).
`vmamba2` would need no tying (scalar A per head) but is not ported;
`spatial_mamba` (SASF fuses states across cells before C reads them) and
`vmamba_sasf` (d_state 1) are not either. `src/internals.py` reads `A_logs`
directly and does not expand a tied one.

| Tiny-IN config under `configs/tiny_imagenet/` | params |
|---|---|
| `jit-s2-vmamba-atie` (control) | 30,884,160 (−147,456) |
| `jit-s2-vmamba-bc-rope-2d-axial` | 30,884,160 (same as the control) |

`tests/test_bc_rope_cpu.py` proves both flags off are bit-identical to commit
`118940d` (pinned; `BC_ROPE_REFERENCE=<rev>` overrides) for every arm and
`vmamba_sasf`, the tables against an independent float64 derivation, the mixer
against a naive float64 transcription (also with `ssm_norm: bcdt`), that a
constant coordinate shift leaves the output unchanged with A tied (~1e-16) and
moves it with A free, the params / init / dtypes / guards, and the three
builders on both configs. `scripts/check_bc_rope_cuda.py --config atie|bc-rope`
is the GPU check, run by `notebooks/tiny_imagenet/jit-s2-vmamba-tinyin-{atie,bc-rope-2d-axial}.ipynb`.

## SSM-parameter norm (`ssm_norm`)

Jamba's RMSNorm on the input-dependent SSM parameters (Lieber et al., arXiv
2403.19887, §6.4; transformers' `JambaMambaMixer` `dt/b/c_layernorm`), applied
right after `x_proj`'s split: `dt_r` (dt_rank wide, **before** `dt_proj`; bias +
softplus stay in the scan) and B, C (d_state wide). Each is `JambaRMSNorm`:
learnable per-channel gain init 1, eps 1e-6, statistic in at least fp32
(`src/primitives.py::ssm_rms_norm`; float64 stays float64, a bf16 input stays
bf16 so the CUDA scan sees u's dtype). B and C are the scan's key and query
(`y_i = Σ_j C_iᵀ(Π decay)B_j Δ_j x_j`), so `bcdt` is QK-norm's Mamba analogue.
Like `ffn` / `norm` it is **orthogonal** (not in `n_arms`), but asserted off
with `ssc` (offsets B/C after the split) and `state_init` (`B0` bypasses
`x_proj`): untested pairings. Plain `selective_scan_fn` + autograd, so the
backward is exact (unlike Falcon Mamba's fused `mamba_inner_fn` route, which
treats the norm as identity in the backward pass).

| model | `ssm_norm` | gains per block | Tiny-IN config, params |
|---|---|---|---|
| `vmamba` | `none` (default) \| `dt` \| `bcdt` (needs d_state ≥ 2) | `dt` K·R, `bcdt` K·(R + 2N), one set per direction, `blocks.*.mixer.{dt,B,C}_norm_weight` (flat 1-D → no weight decay) | `jit-s2-vmamba-ssmnorm-bcdt` 31,034,304 (+2,688) |
| `spatial_mamba` | `none` (default) \| `dt` | R, `blocks.*.mixer.dt_norm_weight` | `jit-s2-spatial-nogate-ssmnorm-dt` 29,686,404 (+288) |

`bcdt` is rejected at d_state 1 and on `spatial_mamba`: an RMSNorm over one
B / C value is its sign. `vmamba_sasf` / `vmamba2` are not ported.
`tests/test_ssm_norm_cpu.py` proves `none` is bit-identical to HEAD for both
models and the arms next to it, `ssm_rms_norm` == a verbatim `JambaRMSNorm`,
the SS2D (`bcdt`, `dt`) and Spatial (`dt`) mixers == naive float64
transcriptions, scale invariance in the normalised x_proj rows, the gains
(1-D, ones, no decay, gradients), unchanged scan dtypes under bf16, the guards
and the wiring; `scripts/check_ssm_norm_cuda.py --pair vmamba|spatial` is the
GPU check (kernel vs `selective_scan_ref`, bf16 fwd+bwd, it/s, peak memory).

## 2-path SS2D (`scan_paths`) and aux tokens (`vmamba`)

`scan_paths: [0, 2]` keeps SS2D's two **forward** paths: row-major and column-major, both from cell (0, 0) to (H−1, W−1). The reversed paths 1 / 3 are dropped together with their per-direction parameters: `x_proj`, `dt_proj`, `A_logs` and `Ds` stay K-stacked, with slot k = `scan_paths[k]`. On top of it, `aux_tokens` is SF-Mamba's auxiliary patch swapping, with the same semantics as the `spatial_mamba` version below. That setting is what SF-Mamba targets: with no reversed scan, no cell reads the cells after it.

Both are modifiers, not arms (not in `n_arms`).
- **Defaults.** `scan_paths: [0, 1, 2, 3]` calls `cross_scan` / `cross_merge` verbatim, and `aux_tokens: none` is off. Both are byte-identical to the previous model.
- **Guards.** `aux_tokens` requires `scan_paths: [0, 2]`. Both `[0, 2]` and the tokens are asserted off with every arm and modifier: `in_context_*`, `state_init`, `ssc`, `adaln_cond` ≠ full, `ssc_z_mlp`, `ssm_norm`, `feature_rope`, `a_tie`, `bc_rope`, conv FFNs and `norm: derf`.

| `model:` key | values | meaning |
|---|---|---|
| `scan_paths` | `[0, 1, 2, 3]` (default) \| `[0, 2]` | needs `K` = `len(scan_paths)`, so the 2-path configs set `K: 2`; `cross_scan_paths` / `cross_merge_paths` |
| `aux_tokens` | `none` (default) \| `swap` \| `noswap` | at `aux_tokens_start`, `[head, tail]` = the grid mean join as `[head, tail, grid]`; `swap` exchanges them after blocks start … depth−2; stripped before `final_layer` |
| `aux_tokens_start` | default 0 (config: 4) | |

In the mixer (`SS2D(aux_tokens=True)`, exactly 2 extra rows):
- the tokens' input is `in_proj` → DWConv **centre tap + bias** → SiLU;
- in both paths the head is scanned before cell (0, 0) and the tail after the last cell. So the tail reads every cell and is read by none, and the head is read by every cell;
- the token outputs are summed over the two paths (D skip once per path, as for the prefix), and the grid goes through `cross_merge_paths`.

adaLN-Zero and the token-wise SwiGLU are unchanged. Per path and block: (dt_rank + 2N)·d + d·dt_rank + 2d + d·N = 37,632 params.

| Tiny-IN config under `configs/tiny_imagenet/` | params | GMACs (expected) |
|---|---|---|
| `jit-s2-vmamba-2path` (control, no notebook yet) | 30,128,448 (−903,168) | ≈ 1.290 |
| `jit-s2-vmamba-2path-auxswap` (swap from block 4: 7 swaps) | 30,128,448 (+0) | ≈ 1.317 |

The tokens have 0 params, so the control and the swap / no-swap models load into each other strictly. The notebook `notebooks/tiny_imagenet/jit-s2-vmamba-tinyin-2path-auxswap.ipynb` resumes only from paths containing `2path-auxswap`; a control notebook needs a tag that is not a substring of it (e.g. `2path-plain`).

`tests/test_vmamba_2path_auxswap_cpu.py` proves:
- the defaults are bit-identical to commit `fe955ad` (pinned; `SCAN_PATHS_REFERENCE=<rev>` overrides) for 17 JiTVMamba arm / modifier builds and `vmamba_sasf`;
- the helpers against `cross_scan` / `cross_merge`;
- the `[0, 2]` mixer, with and without tokens, against a naive float64 transcription on a rectangular grid;
- causality on the mixer and on a whole `JiTBlock`;
- swap / noswap against hand-written block loops;
- the param counts, strict loading, the guards and the three builders.

`scripts/check_vmamba_2path_cuda.py --config 2path|auxswap` is the GPU check: kernel vs `selective_scan_ref`, bf16 fwd+bwd, it/s and memory vs the 4-path baseline, and fvcore GMACs of all three configs, each within 2 % of the expectation.

## JiT-S2-Spatial-Mamba (`model: spatial_mamba`)

`src/models/spatial_mamba.py` is a **separate model** (`vmamba.py` untouched):
the JiT scaffold with Spatial-Mamba's Structure-aware SSM (Xiao et al., ICLR
2025) as the mixer — ONE row-major scan, the hidden states fused over the H×W
grid by dilated depthwise 3×3 convs (SASF), then `y = C·h + D·u`. The states
come out of the **stock** kernel: with `d_state = 1`, calling
`selective_scan_fn` with `C = 1, D = None` returns `x_t` exactly, so no forked
CUDA op is needed. `d_state > 1` (an extension; the paper defines N = 1) runs
the scan over `N·d_inner` single-state channels (u, Δ repeated; `A[c, n]`;
B-group n carries `B_t[n]`), which is the N-state Mamba-1 recurrence exactly;
SASF fuses all N·d_inner state maps and `y[c] = Σ_n C[n]·h[c, n] + D[c]·u[c]`.
The d_state 1 forward is the original code path, unchanged. Conditioning:
adaLN-Zero, plus optional **in-context class tokens placed inside the scan**
(below); the state-init / SSC arms and `adaln_cond` are not ported.

In-context class tokens follow the VMamba arm's persist & update scheme
(`y_emb + slot`, prepended once at `in_context_start`, stripped after the last
block), but `in_context_positions` puts token e **just before grid cell
(row, col)** of the one row-major scan instead of all at its head (`null` =
all before (0, 0), the DiM prefix). Tokens share `in_proj`, skip the mixer's
DWConv, get only the centre tap of the LPU / conv FFNs, and are **not fused**
by SASF (grid states only); their output is `C·h + D·u` of their own state.
Because SASF reads states up to max(dilation) rows/columns away in every
direction, tokens mid-row reach the cells on both sides: on 8×8 with
`[1, 2, 3]`, cells (0,3), (3,3), (7,3) put every image token within 2 scan
steps (mean 1.19) of a class token, vs 37 / 12.25 for one head token.

| key | values | meaning |
|---|---|---|
| `gate` | `true` (default) \| `false` | `LN(y)·SiLU(z)` as in the paper \| no z branch (VMamba `v05_noz`) |
| `sasf_dilations` | list, default `[1, 3, 5]` | paper's at 16×16; Tiny-ImageNet (8×8) configs use `[1, 2, 3]` |
| `lpu` | `none` (default) \| `zero` \| `paper` | residual DWConv3×3 before mixer and FFN; `zero` keeps blocks identity at init |
| `d_state` | default 1 | >1: N states per channel (see above) |
| `sasf_state_kernels` | `shared` (default) \| `per_state` | d_state > 1 only: one kernel set per channel for all its N maps \| one per (channel, state) map (+27·d_inner·(N−1) params per block); same compute |
| `grad_checkpoint` | `false` (default) \| `true` | recompute each mixer in the backward pass (same maths, bit-identical); on in the d_state-16 configs: ≈24 → 2.5 GiB activations at batch 128 |
| `in_context_len` | default 0 | number of class tokens; 0 = adaLN-Zero only, byte-for-byte the baseline |
| `in_context_start`, `in_context_content` | default 0, `class` | block the tokens enter at; only `class` is ported |
| `in_context_positions` | `null` (default) \| `[[row, col], ...]` | one cell per token, scanned just before it; `null` = head prefix |
| `state_fusion` | `sasf` (default) \| `none` | SASF as above, byte-for-byte \| no `StateFusion` (no params, `mixer.state_fusion` is `None`, `sasf_dilations` unused): h = the raw scan states, so the mixer is ONE row-major Mamba-1 scan, `y = C·x + D·u`; asserted off with `sasf_can`, needs `sasf_state_kernels: shared`; StateFusion draws no RNG, so every other weight equals the `sasf` model's at the same seed |
| `expand`, `ffn` | as `vmamba` | |

| Tiny-IN config | params |
|---|---|
| `jit-s2-vmamba-dstate1` (SS2D, `d_state: 1`, config only) | 30.20M |
| `jit-s2-spatial-gate` (expand 1, gate, lpu zero) | 31.46M |
| `jit-s2-spatial-nogate` (expand 1, no gate, lpu zero) | 29.69M |
| `jit-s2-spatial-nogate-nolpu` (as above, `lpu: none`: LPU ablation vs `jit-s2-vmamba-sasf`) | 29,593,956 |
| `jit-s2-spatial-nogate-nolpu-nosasf` (nolpu + `state_fusion: none`: one Mamba-1 scan, d_state 1; SASF ablation vs nolpu; notebook `…-tinyin-nogate-nolpu-nosasf.ipynb`, RUN `spatial-nogate-nolpu-nosasf-s{SEED}-b{BATCH_SIZE}`) | 29,469,504 (−12 × 10,371) |
| `jit-s2-spatial-nogate-dstate16-shared` (no gate, d_state 16, shared kernels, lpu zero) | 29.89M |
| `jit-s2-spatial-nogate-dstate16-perstate` (no gate, d_state 16, per-state kernels, lpu zero) | 31.76M |
| `jit-s2-spatial-nogate-dstate4-shared` (no gate, d_state 4, shared kernels, lpu zero, no checkpointing: ≈8.3 GiB activations fits a T4) | 29.73M |
| `jit-s2-spatial-nogate-dstate4-perstate` (no gate, d_state 4, per-state kernels, lpu zero, no checkpointing) | 30.10M |
| `jit-s2-spatial-nogate-incontext-class3` (no gate, lpu zero, 3 class tokens before (0,3) (3,3) (7,3) from block 4) | 29,687,268 |

`tests/test_spatial_mamba_cpu.py` proves the mixer against a naive transcription
of the paper's Eq. (2)–(3), `StateFusion` against the official module, and (check
J) that the copied block/model scaffold is bit-identical to `JiTVMamba`'s;
`scripts/check_spatial_cuda.py` is the GPU check. `tests/test_spatial_dstate16_cpu.py`
proves d_state 1 is bit-identical to HEAD, the N·d_inner-channel scan equals the
N-state recurrence, the N = 16 mixer equals a naive transcription for both
`sasf_state_kernels`, and `shared` == `per_state` with tied kernels.
`tests/test_spatial_incontext_cpu.py` proves tokens-off is bit-identical to HEAD,
the mixer with tokens equals a naive float64 transcription, the placement is
causal, and recomputes the distance figures from the module's scan order;
`scripts/check_spatial_incontext_cuda.py` is the GPU check (exactness, bf16
fwd+bwd, it/s and peak memory vs the no-gate run).
`tests/test_spatial_nosasf_cpu.py` proves `state_fusion: sasf` is bit-identical to
commit `bd207b6` (pinned; `NOSASF_REFERENCE=<rev>` overrides), that `none` keeps
every other tensor, key order and the RNG at the same seed, the `none` mixer
against a naive float64 one-scan Mamba-1 transcription (d_state 1 and 2), the
guards, both builders on the nolpu / nosasf configs, and that their signatures
refuse each other. The internals diagnostics (`src/internals_spatial.py`,
`scripts/measure_internals_spatial.py`) read `mixer.state_fusion` and do not
support `state_fusion: none`.

## Auxiliary tokens (`aux_tokens`, `spatial_mamba`; for `vmamba` see the 2-path section)

SF-Mamba's auxiliary patch swapping (Yoshimura et al., ICML 2026, arXiv
2603.16423; official `sony/SF-Mamba` `HybridStage.forward`) on the one
row-major Spatial-Mamba scan. At block `aux_tokens_start` two tokens, both the
**mean of the grid tokens** (no parameters), join as `[head, tail, grid]`: head
scanned before cell 0, tail after the last cell (`_scan_order` position
`H*W`). The tail's state has read the whole grid; `swap` exchanges head and
tail after every block but the last, so that summary is scanned first in the
next block (future → past flow from one forward scan). Stripped after the last
block. A modifier, not an arm (not in `n_arms`); asserted off with in-context
class tokens.

| `model:` key | values | meaning |
|---|---|---|
| `aux_tokens` | `none` (default) \| `swap` \| `noswap` | off, byte-for-byte \| SF-Mamba \| control: same tokens, never swapped (paper Table 3) |
| `aux_tokens_start` | default 0 (configs: 4) | block the tokens join at; swaps after blocks start … depth−2 |

| SF-Mamba | here |
|---|---|
| tokens pass the 1-D conv + SiLU with the adjacent patch | mixer DWConv **centre tap** + bias, then SiLU (`StructureAwareSSM(token_conv=True)`); LPU / conv FFN centre tap |
| first Mamba block of a stage → stripped after the first attention block | `aux_tokens_start` → stripped after the last block |
| — | tokens' states not fused by SASF; output `C·h + D·u` of their own state |
| batch folding (eval-time speed trick) | not ported |

| Tiny-IN config under `configs/tiny_imagenet/` | params |
|---|---|
| `jit-s2-spatial-nogate-auxswap` (`swap`, from block 4: 7 swaps) | 29,686,116 (+0) |
| `jit-s2-spatial-nogate-auxnoswap` (`noswap`, control) | 29,686,116 (+0) |

Both are the plain no-gate run plus the two keys; combinations with
`feature_rope`, `ssm_norm`, `norm: derf`, conv FFNs or d_state > 1 are not
tested. 0 parameters, so a baseline checkpoint and the other mode's load
strictly: the notebooks
(`notebooks/tiny_imagenet/jit-s2-spatial-tinyin-nogate-aux{swap,noswap}.ipynb`)
resume only from paths containing `aux-swap` / `aux-noswap`.
`tests/test_spatial_auxswap_cpu.py` proves `none` is bit-identical to commit
`af4de45` (pinned; `AUX_TOKENS_REFERENCE=<rev>` overrides), also with class
tokens, the scan order, the mixer against a naive float64 transcription,
causality (tail reads every cell, head is read by every cell), both modes
against hand-written block loops (mean init, swaps, strip), strict loading
across modes, grad checkpointing and both builders;
`scripts/check_spatial_auxswap_cuda.py --mode swap|noswap` is the GPU check.

## Register cross-attention (`register_ca_mode`, `spatial_mamba` only)

The in-context class tokens are the **registers** R (`y_emb + slot`, created
once at `in_context_start`, persistent, stripped after the last block); X are
the patches.
- **READ** = patches read registers: Q = X, K = V = R, X updated.
- **WRITE** = registers read patches: Q = R, K = V = X, R updated.

The module is `src/register_attention.py::RegisterCrossAttention`, which does not
depend on the mixer. Its pieces:
- separate pre-RMSNorms for the query and the source;
- Q/K/V into width A, split into H heads (`head_dim = A / H`, validated);
- per-head QK RMSNorm and `F.scaled_dot_product_attention`, unmasked, scale `head_dim^-½`;
- an output projection A → D;
- the residual **inside** `forward`: callers write `X = ca(X, R)`, never `X + ca(...)`.

Q/K/V get xavier, and only the output projection is zeroed, after the model-wide
init. There is no gate or LayerScale, so each CA starts as the identity. Every
block and direction has its own weights. The CA Linears are built under
`fork_rng` and initialised last, so every other weight equals the matched
control's at the same seed.

Per block from `in_context_start` (`JiTSpatialBlock._forward_registers`, tensors kept as `[R, X]`):

| `register_ca_mode` | before the mixer (after LPU1) | mixer residual | after the mixer (before LPU2) |
|---|---|---|---|
| `read_scan_write` (A) | `X = ca_read(X, R)` | on **X only**: R is never scanned (L = H·W); `in_context_positions` is slot-order metadata | `R = ca_write(R, X)`, not built in the last block |
| `read_scan` (B) | `X = ca_read(X, R)` | on `[R, X]`, registers interleaved at `in_context_positions` | — |
| `write_scan` (C) | `R = ca_write(R, X)` | as B | — |
| `none` + `register_lpu: skip` | — | as B | — (the matched no-CA control) |

Rules shared by every mode on the register path:
- LPU1 / LPU2 act on X only, and SASF on grid states only.
- One shared SwiGLU per block runs on `[R, X]`, with its norm, adaLN and gate. The last block runs it on X only; that is output-identical, because its R is stripped.
- `register_lpu: legacy` is the default and is the old path byte-for-byte: R gets the LPU centre tap.
- Every CA mode requires `skip`. `skip` is also allowed with `lpu: none`.
- Both `skip` and the CA modes need `in_context_len > 0`, `ffn: swiglu` and `norm: rmsnorm`.
- `spatial_global` and the internals diagnostics assert these flags off.
- Defaults: `register_ca_width` 256, `register_ca_heads` 4. They are read only when a mode is active.

| Tiny-IN config under `configs/tiny_imagenet/` (M = 8 at (r, 0), start 4, A 256, H 4) | params | scan L (blocks 0–3 / 4–11) | CA calls |
|---|---|---|---|
| `jit-s2-spatial-nogate-incontext-m8-lpulegacy` (control, existing path) | 29,689,188 | 64 / 72 | 0 |
| `jit-s2-spatial-nogate-incontext-m8-lpuskip` (matched control) | 29,689,188 | 64 / 72 | 0 |
| `jit-s2-spatial-nogate-ca-read-scan-write-m8` (A) | 35,618,148 | 64 / 64 | 8 read + 7 write |
| `jit-s2-spatial-nogate-ca-read-scan-write-m8-w128` (A, width 128 = D/3 as B/16 CA-32, head_dim 32; 198,208 params, 7,208,960 MACs per CA) | 32,662,308 | 64 / 64 | 8 read + 7 write |
| `jit-s2-spatial-nogate-ca-read-scan-m8` (B) | 32,851,300 | 64 / 72 | 8 read |
| `jit-s2-spatial-nogate-ca-read-scan-m8-w128` (B, width 128 = D/3 as B/16 CA-32, head_dim 32; 198,208 params, 7,208,960 MACs per CA) | 31,274,852 | 64 / 72 | 8 read |
| `jit-s2-spatial-nogate-ca-write-scan-m8` (C) | 32,851,300 | 64 / 72 | 8 write |
| `jit-s2-spatial-nogate-ca-write-scan-m8-w128` (C, width 128 = D/3 as B/16 CA-32, head_dim 32; 198,208 params, 7,208,960 MACs per CA) | 31,274,852 | 64 / 72 | 8 write |

One CA module has 395,264 params. Per call and image it costs
`2(N+M)·D·A + 2·N·M·A` = 14,155,776 + 262,144 = 14,417,920 MACs; norms and
softmax are elementwise and not counted. `src/flops_counter.py`'s SDPA hook
counts `B·H·Nq·Nk·(d + dv)`, which gives the old `2·B·H·N²·d` for self-attention.

**Checkpoint identity.** `src/utils.py::model_signature(cfg)` holds the
constructor arguments, resolved against the class defaults and canonicalised,
without `grad_checkpoint`. `run_experiment.py` stores it in every checkpoint,
together with the resolved `run_config`. A resume refuses a mismatch; the
override is `checkpoint.allow_arch_mismatch=true`. `evaluate.py` refuses one
too; the override is `--allow_arch_mismatch`. Legacy checkpoints without a
signature still load, with a note.

Notebooks: `notebooks/tiny_imagenet/jit-s2-spatial-tinyin-nogate-{ca-read-scan-write,ca-read-scan,ca-write-scan}-m8.ipynb`,
`…-incontext-m8-control.ipynb` (`REGISTER_LPU` skip | legacy) and
`…-ca-m8-complexity.ipynb`. How they handle the run:
- each writes one `config_resolved.yaml` per run name (mode, M, width, heads,
  LPU policy, seed, batch) and uses it for both training and evaluation;
- a checkpoint is resumed only when its signature, seed, batch size and tensors
  all match;
- checkpoints without a signature are never picked automatically.

`tests/test_spatial_register_ca_cpu.py` proves:
- the defaults are bit-identical to `e7edb3f` (pinned; `REGISTER_CA_REFERENCE=<rev>` overrides), with strict loading both ways;
- the module equals an explicit reference with Nq ≠ Ns, and a zero out_proj is the exact identity;
- the init;
- every mode against an unoptimised hand-written loop: `[R, X]` before the last block, X and the image after it;
- the call order and the READ / WRITE direction;
- the register lifecycle;
- the scan lengths and the (r, 0) order, also for the ImageNet 16×16 / 32-register case;
- the LPU bypass and SASF on the grid only;
- builder parity and that the signature defaults equal `build_model`'s;
- separated gradient tests (isolated module, then the whole model with the downstream paths opened);
- the guards and the SDPA hook.

`scripts/check_spatial_register_ca_cuda.py --config <yaml>` is the GPU check.

## CAN conditional kernels (`dwconv_can`, `sasf_can`, `spatial_mamba` only)

After CAN (Cai et al., CVPR 2024, arXiv 2404.01143: `W + W_c(c)`, per sample
via one grouped conv; its Table 1 found the depthwise convs the most useful
layers to condition). **Our adaptation, not a reproduction**: CAN's code was
never released and the paper does not specify the generator. Two sites, two
independent flags (modifiers, not arms; not in `n_arms`), each default off and
byte-identical to the previous model:

| key | generator, shared by ALL blocks | block l convolves sample b with |
|---|---|---|
| `dwconv_can` | `can_dwconv.weight`: (9·d_inner, D) | mixer DWConv `K_l + dK_dw(c_b)`, bias unchanged |
| `sasf_can` | `can_sasf.weight`: (n_dil·9·d_inner, D) | each SASF dilation `K_l,j + dK_sasf(c_b)[j]`, `alpha` unchanged |

- **Generator.** `dK = W SiLU(c)`, with `c = t_emb + y_emb` (the adaLN vector). It has no bias, `W` is zero-init (a raw Parameter, `CANGenerator`) and it runs in at least fp32 with autocast off.
  - It is computed **once** per forward (`JiTSpatialMamba.can_deltas`) and the same dK is passed to every block.
  - There is no per-block conditional parameter.
- **CAN vs ours.** CAN gives each depthwise conv its own generator and shares one generator, with per-layer static weights, only across its output projections. We use that shared device for both sites.
- **Per-sample conv.** `can_dwconv` computes the kernel sum and a grouped conv over B·C channels (SASF replicate-pads first, one call per dilation). It runs in at least fp32 with autocast off: the input is cast up and the output cast back to the input's dtype.
- **Zero init.** The generators draw no random numbers, so every other weight equals the flags-off model's at the same seed, and a zero-init model computes the flags-off function.
- **Guards.** Asserted off with class / aux tokens, `d_state > 1`, `feature_rope`, `ssm_norm`, `norm: derf` and conv FFNs.
- **Eval switches** (same checkpoint, generation only, mutually exclusive):
  - `set_can_zero(dwconv=, sasf=)` / `evaluate.py --can_zero dwconv sasf` drops a site's dK, and that site then runs the static path exactly. The trained dK is mostly a large *shared* kernel, so zeroing it is not a valid test of the conditioning.
  - `set_can_freeze(mode, sites, P_mean, P_std)` / `evaluate.py --can_freeze all|class|time [--can_freeze_sites dwconv sasf]` replaces dK by an average of G(c(t, y)):
    - `all`: `E_t mean_y G`, one fixed kernel per site;
    - `class`: `mean_y' G(c(t, y'))` at the sample's own t, computed per forward for each distinct t;
    - `time`: `E_t' G(c(t', y))` for the sample's own y, the null class keeping its own average.
  - `E_t` is the training density t = sigmoid(N(P_mean, P_std)) from the config's `diffusion`, by 64-node Gauss–Hermite quadrature (`logit_normal_nodes`). `mean_y` is over the real classes, null excluded.
  - The `all` / `time` tables read the weights when the freeze is set, so `evaluate.py` sets it **inside** `swap_ema`. A forward after any in-place weight change refuses to run (`_version` counters).
  - Each ablation writes to its own default out dir (`eval_canzero_*`, `eval_canfreeze_<mode>_<sites>`), and `results` records it.

| Tiny-IN config under `configs/tiny_imagenet/` | params | MACs |
|---|---|---|
| `jit-s2-spatial-nogate-can` (both flags) | 34,994,532 (+5,308,416 = 9·D² + 27·D²) | +0.0053 G (the generators) |

`tests/test_spatial_can_cpu.py` proves:
- flags off are bit-identical to commit `9b454ff` (pinned; `CAN_REFERENCE=<rev>` overrides);
- the batched mixer equals a per-sample loop of static copies, and the whole model equals a loop over static models with `K_l + G(c_b)` (both float64);
- a zero-init model equals the flags-off model, and `set_can_zero` equals the static path exactly;
- G(c) runs once per forward, with the same dK in every block;
- the parameter counts, the fp32 CAN convs under bf16 autocast, the guards and both builders;
- the diagnostic: the quadrature integrates the training density, and the energy shares match a direct two-way decomposition of the full grid;
- the time analyses against naive loops. Also, a rank-1 generator along `K_l` gives one direction and share 1, with the same s(t) in every block, and a centre-only generator gives centre share 1;
- the freeze: `all` at both sites equals ONE flags-off model with `K_l + E_t mean_y G`, and every other case equals a per-sample loop of static models with the naive averages. Also `None` restores the normal output, the `all` table's energy equals the constant part, and stale weights are refused.

`scripts/check_spatial_can_cuda.py` is the GPU check: kernel exactness, bf16 fwd+bwd, it/s and memory vs `jit-s2-spatial-nogate`, and fvcore ΔMACs.

`scripts/measure_can.py` is the diagnostic, run on the same quadrature times the real classes (null excluded):
- per site, the two-way **energy decomposition** of dK(t, y): constant `m`, time `mean_y dK − m`, class `E_t dK − m` and interaction shares of `E_t mean_y ‖dK‖²`, summing to 1;
- per block, the RMS `‖dK‖/‖K_l‖` and `‖m‖/‖K_l‖`.

On the same nodes, `--can_freeze all` keeps exactly the constant part, `class` keeps constant + time, and `time` keeps constant + class.

It also analyses the **time component** `T(t) = mean_y dK(t, ·) − m` per site and SASF dilation, against `M_l = K_l + m` (the `all` kernel), one CSV each:
- `can_time_rank.csv`: the singular values of `sqrt(w_t) T(t)` over the nodes, with their energy fractions and the directions reaching 90 / 99 %;
- `can_time_alpha.csv`: per block and t, the share of `‖T‖²` along `M_l`, both per channel (9 taps) and with one signed scale `a_l(t) = ⟨T, M_l⟩/‖M_l‖²` (a time-dependent alpha);
- `can_time_centre.csv`: the centre-tap vs ring share of `‖T(t)‖²`;
- `can_time_ratio.csv`: `‖T(t)‖/‖M_l‖`.

Means over t are ratios of `E_t` energies. The script is self-contained. `evaluate.py --grid N` (default 64) saves `grid.png`: every (n_samples/N)-th sample. The sampler is deterministic given its starting noise, so two evals with the same seed, batch size and n_samples (plain vs `--can_freeze`) compare image for image. The notebook `notebooks/tiny_imagenet/jit-s2-spatial-tinyin-nogate-can.ipynb` runs it after eval, followed by the three `--can_freeze` FID evals.

## FNO time embedding (`time_embed`, `spatial_mamba`)

MPDiT's FNO time embedding (Dao & Metaxas, arXiv 2603.26357). The source is the official `quandao10/MPDiT@258ebda7`, `models/mpdit.py` (= Algorithms 1–2 of the appendix).

**Port.** `SpectralConv1d` and `FNOTimestepEmbedder` are copied **verbatim** into `src/primitives.py`.
- **Forward.** `grid = linspace(-1, 1, 32) + t` (the 32 is hard-coded), then `fc0` Linear(1, 32), then three pairs of `SpectralConv1d(32, 32, modes 16)` + `Conv1d(32, 32, 1)` with GELU after the first two, then the mean over the grid, then `fc1` Linear(32, hidden_size).
- **The one change.** `forward` wraps their forward (`_forward_mpdit`, unchanged) with **autocast off**, in the weights' dtype. So under bf16 training the whole embedder runs in fp32 and returns fp32, as MPDiT trains. In fp32 the wrapper is a no-op.
- **t.** Passed unchanged. Ours has t = 1 clean and theirs t = 1 noise; the embedder is learned, so there is no flip.

A modifier, not an arm (not in `n_arms`), with no guards. Only `t_embedder` changes: `c = t_emb + y_emb` and everything downstream are unchanged. `JiTSpatialGlobal` takes it and passes it to `JiTSpatialMamba.__init__`; there are no configs for it.

| `model:` key | values | meaning |
|---|---|---|
| `time_embed` | `sinusoidal` (default) \| `fno` | DiT's sinusoid + MLP (246,528 params at D = 384), byte-for-byte the previous model \| MPDiT's FNO (114,208) |
| `fno_init` | `mpdit` (default) \| `matched` | MPDiT's init verbatim, byte-for-byte `0562769` \| the same, then `fc1.weight` rescaled once (see below); legal only with `time_embed: fno` (asserted) |

**Init and RNG.**
- The baseline `TimestepEmbedder` draws random numbers at three points:
  - at construction (it is the first module);
  - in the `_basic_init` xavier pass (the first subtree `apply` visits);
  - in its std-0.02 init.
  Building the FNO in its place would therefore shift every later draw.
- So `JiTSpatialMamba.__init__` builds and initialises the sinusoidal model as before. At the very end (after Derf) it builds the FNO under `fork_rng` and swaps it in.
  - Every other weight and the RNG state after construction equal the sinusoidal model's at the same seed.
  - The `t_embedder.*` keys keep their place in the `state_dict`.
- The FNO init is MPDiT's model's:
  - `torch.randn` spectral weights, unscaled;
  - a PyTorch-default `Conv1d`;
  - xavier and zero bias on `fc0` / `fc1` (their `_basic_init`);
  - **not** the std-0.02 init. `initialize_weights` applies that only to a `TimestepEmbedder`.
- **`fno_init: matched`.** After that init, still inside the swap's `fork_rng` and before the assignment, `fc1.weight` is multiplied by
  `s = mean_t ‖t_emb_sin‖ / mean_t ‖t_emb_fno‖` (t = `linspace(0, 1, 101)`). It is computed by `src/primitives.py::fno_matched_scale`:
  - `t_emb_sin` is the sinusoidal `t_embedder` already built and initialised at the same seed;
  - both run in fp32 under `no_grad` with autocast off.
  - `fc1.bias` is 0, so `t_emb` scales by exactly s.
  - No random numbers are drawn: every other weight equals `mpdit`'s, the RNG state is unchanged, and mean ‖t_emb‖ equals the sinusoidal model's.
  - Shapes are those of `mpdit`; only `model_signature` (`fno_init`) tells their checkpoints apart. A 0562769 fno-time signature, without the key, matches `mpdit` only.
- **Why matched.** In MPDiT, t_emb feeds only a shared AdaIN and the class enters through tokens. Here `c = t_emb + y_emb` feeds every adaLN through SiLU, so the verbatim scale drowns the class.

**Measured and structural facts.**
- **At init** (Tiny-IN, seed 42, 101 values of t, `‖y_emb‖` ≈ 0.391 throughout):
  - `mpdit`: `‖t_emb‖` ≈ 164 (130–219), a ratio of ≈ 418. `c` is almost all time at the start.
  - `matched`: s = 0.0054, so `‖t_emb‖` is 0.884 (0.699–1.184) and the ratio 2.26.
  - sinusoidal: 0.884 (0.879–0.887), ratio 2.26.
- **Inert parameters.** MPDiT's own design gives **exactly zero gradient** to 33,792 of the FNO's 114,208 parameters; the official class gives the same zeros.
  - Each spectral layer's DC imaginary weights: a real signal's DC mode is real, and `irfft` ignores its imaginary part.
  - `conv2` beyond its real DC mode (`weights_real[..., 1:]`, all of `weights_imag`): the grid mean after it keeps only its DC output.
  - They still count in the params, and they have a `.grad` (zeros), so DDP is fine.

| Tiny-IN config under `configs/tiny_imagenet/` | params |
|---|---|
| `jit-s2-spatial-nogate-fno-time` (no-gate + `time_embed: fno`) | 29,553,796 (29,686,116 − 246,528 + 114,208) |
| `jit-s2-spatial-nogate-fno-time-matched` (+ `fno_init: matched`) | 29,553,796 |
| `jit-s2-spatial-nogate-offset-class-fno-time` (`spatial_global`: offset-class + `time_embed: fno`, mpdit; at init == fno-time, test G) | 30,733,444 |
| `jit-s2-spatial-nogate-ca-read-scan-write-m8-w128-fno-time` (register CA A at width 128 + `time_embed: fno`, mpdit; at init == w128 outside `t_embedder`, test H; notebook `…-tinyin-nogate-ca-read-scan-write-m8-w128-fno-time.ipynb`) | 32,529,988 (32,662,308 − 246,528 + 114,208) |

The notebooks `notebooks/tiny_imagenet/jit-s2-spatial-tinyin-nogate-fno-time.ipynb` (RUN `exp_spatial_fnotime`, TAG `spatial-fnotime`) and `…-fno-time-matched.ipynb` (RUN `exp_spatial_fnomatched`, TAG `spatial-fnomatched`) each do three things:
- runs the CPU test and the GPU check;
- trains for 100 epochs and runs the plain FID eval;
- prints `scripts/fno_time_norms.py` on the EMA1 weights.

`fno_time_norms.py::time_norm_stats` reports:
- the mean / min / max of `‖t_emb‖` over 101 values of t in [0, 1];
- the mean `‖y_emb‖` over the real classes;
- their ratio.

Test D prints the same numbers at init. Its CLI loads a checkpoint the way `evaluate.py` does: `Denoiser`, `load_checkpoint`, `check_model_signature`, `swap_ema`.

`tests/test_fno_time_cpu.py` proves:
- `sinusoidal` is bit-identical to commit `73c8c58` (pinned; `FNO_TIME_REFERENCE=<rev>` overrides);
- the FNO model has the same RNG and every weight outside `t_embedder`;
- the embedder equals a verbatim copy of the official class (`max|diff| == 0`, fp32, same weights from the same seed);
- under bf16 autocast:
  - the embedder returns fp32, and its output equals the official one;
  - the model has a finite forward and backward;
  - the grads are non-zero on every live entry and exactly 0 on the inert ones;
- both builders give the same model and the 29,553,796 count;
- a baseline `state_dict` and signature are refused (both ways, legacy included);
- `spatial_global` passes the flag through;
- **F1:** `fno_init: mpdit` (and sinusoidal) is bit-identical to `0562769` (pinned; `FNO_INIT_REFERENCE=<rev>` overrides);
- **F2:** `matched` at the same seed:
  - mean ‖t_emb‖ equals the sinusoidal model's (rel 1e-6; 6.7e-8 measured);
  - the spectral, `Conv1d` and `fc0` weights and `fc1.bias` equal `mpdit`'s;
  - `fc1.weight` is `mpdit`'s × s;
  - every other weight and the RNG state are unchanged;
- **F3:** prints the init numbers;
- **F4:** both builders agree; matched ↔ fno-time signatures are refused; `matched` with sinusoidal raises; `spatial_global` passes `fno_init`.

`scripts/check_fno_time_cuda.py [--config <fno config>]` is the GPU check: cuFFT under bf16 against the CPU, batch 128 fwd + bwd, it/s and memory against `jit-s2-spatial-nogate`. fvcore does not count `rfft` / `irfft`; the embedder is ~308K MACs per image (MLP: 246K).

## Time-conditioned patch embedding (`embed_tgate`, `embed_mix_k`, `spatial_mamba` only)

Two modifiers of the bottleneck patch embedder (`src/models/spatial_mamba.py::TimeCondPatchEmbed`), each tested at `bottleneck_dim: 32` against `jit-s2-spatial-nogate-bneck32` (FID-10K 90.47).

Notation: z is the flattened noisy patch (C·p·p = 192, in proj1's (C, p, p) order); B0 = `proj1` (192 → b, no bias); U = `proj2` (b → D); t is the model's `t_emb`, from whichever `time_embed` the config uses. y and c are **not** fed. Without the flags, e = U(B0 z).

| `model:` key | values | maths | new parameters |
|---|---|---|---|
| `embed_tgate` | `false` (default) \| `true` | `h = g(t) ⊙ B0 z`, `g(t) = 1 + W_g SiLU(t)` | `x_embedder.t_gate` Linear(D → b), weight and bias zero |
| `embed_mix_k` | `0` (default, off) \| K | `a = (B0 z)²`; `alpha = softmax(s(t)·W_r a + b(t))` over K; `s(t) = 1 + w_s SiLU(t)`; `b(t) = W_b SiLU(t)`; `h = B0 z + Σ_k alpha_k ΔB_k z` | `mix_scale` (w_s, D → 1) and `mix_bias` (W_b, D → K), zero; `mix_router` (W_r, b → K): weight ~ N(0, 0.01), bias 0; `mix_delta` (ΔB, (K, b, C·p·p), no bias), zero |

In both cases e = U h, with the shared `proj2`.
- **Mix details.** The router's input is per patch, and `a` is not detached. There is no expert-identity term and no auxiliary or load-balancing loss.
- **A modifier, not an arm** (not in `n_arms`). The two flags are mutually exclusive (asserted). `embed_tgate` must be a bool, and `embed_mix_k` an int ≥ 0.
- **Forward.** It runs in the model's dtype under autocast. `JiTSpatialMamba.forward` passes the `t_emb` it has already computed. The flags-off call is the old `self.x_embedder(x)`.

**Init and RNG.**
- The new embedder is built **after** `initialize_weights` (and after Derf and the FNO swap), under `fork_rng`. It adopts the existing `proj1` / `proj2` and replaces `x_embedder` in the same `_modules` slot.
- W_r's draw comes from a private `torch.Generator` seeded with `EMBED_MIX_ROUTER_SEED = 0`.
- So the global RNG, every shared weight and the shared keys' order equal the flags-off model's at the same seed. The new keys sit inside the `x_embedder.*` block; `mix_delta`, a raw Parameter, comes before `proj1`.
- At init g = 1 and ΔB = 0, so the model **is** the flags-off model exactly.
  - At init W_r, w_s and W_b get a zero gradient (ΔB = 0), but they do get a `.grad`, so DDP is fine.

| Tiny-IN config under `configs/tiny_imagenet/` | params | notebook (RUN) |
|---|---|---|
| `jit-s2-spatial-nogate-bneck32-tgate` (`embed_tgate: true`) | 29,643,140 (+12,320 = 384·32 + 32) | `…-tinyin-nogate-bneck32-tgate.ipynb` (`spatial-nogate-bneck32-tgate-s{SEED}-b{BATCH_SIZE}`) |
| `jit-s2-spatial-nogate-bneck32-mix4` (`embed_mix_k: 4`) | 29,657,453 (+26,633 = 385 + 1,540 + 132 + 4·32·192) | `…-tinyin-nogate-bneck32-mix4.ipynb` (`spatial-nogate-bneck32-mix4-s{SEED}-b{BATCH_SIZE}`) |

Both are the bneck32 config plus the one key (and the name).
- **Notebooks.** They are copies of the bneck32 notebook, with only `CONFIG` and `RUN` changed. Both keys are in `model_signature`, so the identity-checked resume refuses bneck32 checkpoints and the other variant's.
- **Not ported.** `spatial_global` does not take the keys, and `src/internals_spatial.py::forward_variant` still calls `x_embedder(x)` (it fails loudly on these models). `vmamba` and the other models are not ported either.

`tests/test_spatial_embed_cond_cpu.py` proves:
- **A:** both flags off are bit-identical to commit `69a2014` (pinned; `EMBED_COND_REFERENCE=<rev>` overrides): same keys, init and RNG, strict loading both ways, and max|diff| == 0 with every weight perturbed (gate off / on, class tokens);
- **B:** each flag at init:
  - the same RNG and every shared tensor, in order;
  - the zero / private-generator inits;
  - max|diff| == 0 against the flags-off model with the shared weights perturbed;
  - the embedder equals the plain one under bf16 autocast;
- **C:** the embedder, with every new parameter randomised, equals a naive per-patch float64 transcription (tgate; mix K = 4 and 1). The model passes exactly `t_embedder(t)` (sinusoidal and fno), and y does not reach the embedder;
- **D:**
  - the param counts, both by formula and at Tiny-IN;
  - both `build_model`s on both configs;
  - every bneck32 tensor is equal at seed 42;
  - each YAML is bneck32 plus the name and the one key;
  - every new parameter has a finite `.grad`;
- **E:** the signatures (tgate / mix4 / bneck32 refuse each other; a legacy bneck32 signature matches bneck32 only) and the guards.

### Diagnostic (`scripts/measure_embed_cond.py`)

`--config --checkpoint --ema 1 --data_dir --out_dir` (plus `--n_images 512`, `--seed 0`, `--batch_size`, `--device`). Inference only; nothing in `src/` changes.
- **Loading.** The model is built and loaded exactly as `evaluate.py` does: `build_model`, `Denoiser`, `load_checkpoint`, `check_model_signature`, then `swap_ema`. Everything runs in fp32 without autocast. A model with both flags off is refused (`SystemExit`).
- **t grid.** `linspace(0, 1, 52)[1:-1]`: 50 values, endpoints excluded. `t_emb` is the model's own `t_embedder`, so fno is respected.
- **`embed_tgate`** (no data), with `B0 = proj1.weight.view(b, -1)` and `U = proj2.weight.view(D, b)`:
  - `g` (b, 50) = `1 + t_gate(SiLU(t_emb))`;
  - `rel_gain` = `g / mean_t g`;
  - `power` = `g · ‖B0[c]‖ · ‖U[:, c]‖`;
  - `var_g` / `var_P`: the population variance across channels, per t;
  - `centroid`: per proj1 filter, `A = Σ_colour |DFT2|`, then `Σ_{k≠DC} A r / Σ_{k≠DC} A`, with `r` in cycles/pixel (`fftfreq`);
  - `spearman`: rho(centroid, `P[:, t]`), with average ranks.
- **`embed_mix_k`** (data):
  - **Images.** N val images: `ImageFolder(data_dir/val)` with evaluate.py's `CenterCropArr` + `ToTensor`, then the training map to [-1, 1]. They are picked by `randperm` seeded `--seed`.
  - **Noise.** At t_i, `randn` from a generator seeded `seed + 1 + i`, and `z = t x + (1 − t)·noise_scale·e`.
    This line is written inline in `Denoiser.forward`'s order; the test proves it equals the training `z` bit for bit.
  - **alpha** (N, H·W, K) is computed from the module's own layers (`mix_alpha`). Per t:
    - `usage` `E[α]`;
    - `entropy_patch` `E[H(α)]` and `entropy_usage` `H(E[α])`, in nats (`log_k` is the reference);
    - `alpha_var`: the population variance across patches, per expert.
  - **Static:** the `cosine` (K, K) of the flattened ΔB_k (NaN at a zero ΔB), and `norm_ratio` `‖ΔB_k‖_F / ‖B0‖_F`.
- **Outputs.** `{out_dir}/embed_diag.json` holds meta and every array. alpha itself is not saved.
  - PNGs, tgate: `tgate_{relgain,power}_heatmap.png` (channels sorted by centroid), `tgate_variance.png`, `tgate_spearman.png`.
  - PNGs, mix: `mix_usage.png` (stacked), `mix_entropy.png` (with log K), `mix_cosine.png`.
  - The script also prints a short summary.
- **Notebooks.** Both notebooks run it right after the eval cell, on `EVAL_CKPT`, with `--out_dir {OUT_DIR}/embed_diag`.
- **Tests** (`tests/test_spatial_embed_cond_cpu.py`):
  - **F:** every metric function against a hand float64 computation (an explicit DFT for the centroid, average ranks with ties, a per-patch softmax; the output rebuilt from alpha equals the forward exactly), and the noising against `Denoiser.forward`;
  - **G:** `main()` end to end on CPU (both flags, fake val PNGs, a `save_checkpoint` checkpoint), and both-off refused. G is skipped when torchvision is not installed, because `evaluate.py` imports it at the top.

## JiT-S2-VMamba + SASF (`model: vmamba_sasf`)

`src/models/vmamba_sasf.py` is a **separate model** built from `vmamba.py`
itself (which it does not modify): Spatial-Mamba's SASF added **inside each of
SS2D's four scan directions** at `d_state = 1` (asserted) — Spatial-Mamba's
Appendix F "VMamba + SASF". Per direction k: states read with `C = 1, D = None`,
un-permuted to the grid (`cross_unscan`), fused with **that direction's own**
kernels and α (`DirectionalStateFusion`), then `y = Σ_k (C^k·h^k + D^k·u)`,
which is exactly CrossMerge. `SS2DSASF` subclasses `SS2D` (same init and
parameter names, + `state_fusion`); `JiTVMambaSASF` subclasses
`JiTVMamba(d_state=1)` and swaps each block's SS2D for an SS2DSASF carrying the
same weights, so with identity fusion it **is** JiT-VMamba at d_state 1. No LPU,
no gate; baseline conditioning only.

| key | values | meaning |
|---|---|---|
| `sasf_dilations` | list, default `[1, 3, 5]` | Tiny-ImageNet config uses `[1, 2, 3]` |
| `d_state` | must be 1 | |
| `expand`, `K`, `ffn` | as `vmamba` | |

Tiny-IN `jit-s2-vmamba-sasf`: 30,699,984 params (SS2D 380,928 + SASF 41,484 per
block). `tests/test_vmamba_sasf_cpu.py` proves `cross_unscan`, the per-direction
fusion against 4 independent `StateFusion`s, identity fusion == `SS2D` and ==
the whole `JiTVMamba(d_state=1)`, and the mixer against a naive per-direction
transcription. `scripts/check_sasf_cuda.py` is the GPU check for this model and
the d_state 16 Spatial runs (exactness, bf16 fwd+bwd, it/s and peak memory).

## JiT-S2-VMamba2 (`model: vmamba2`)

`src/models/vmamba2.py` is a **separate model** (`vmamba.py` untouched): SS2D
with a **Mamba-2 (SSD) core**, following VMamba's own Mamba-2 variant (`SS2Dm0`,
`forward_type="m0_noz"`). Everything around the SSM is the baseline SS2D
(in_proj, DWConv3×3 + SiLU, 4-direction cross-scan/merge, LayerNorm, out_proj,
no gate); only the core changes: Δ and A one **per head** instead of Δ per
channel and A per (channel, state). Heads as VMamba m0: `ceil(D/16)` per
direction (24 × headdim 16 at D=384), B/C one group per direction. Init is the
Mamba-2 module's (A ~ U[1,16], Δ log-uniform [1e-3, 1e-1]); D per channel as
in the baseline. Kernel: `mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined`
(mamba-ssm 2.2.4). Baseline conditioning only; the arms are not ported.

| key | values | meaning |
|---|---|---|
| `d_state` | default 16 | 16 = the baseline's total state (24 × 16 × 16 = 384 × 16 per direction) |
| `nheads` | `null` (default) \| int | heads per direction; `null` → `ceil(D/16)` (VMamba m0) |
| `chunk_size` | default 64 | SSD chunk (VMamba m0); L = 64 on Tiny-IN is one chunk |
| `force_fp32` | `false` (default) \| `true` | kernel inputs in fp32 (VMamba m0's flag) — for GPUs whose Triton can't do bf16 `tl.dot` |
| `expand`, `K`, `ffn` | as `vmamba` | |

Tiny-IN `jit-s2-vmamba2`: 30,278,208 params (mixer 450,048 → 387,264 per block
vs the Mamba-1 baseline). `tests/test_vmamba2_cpu.py` proves the SSD stub
against an independent dual form, that the mixer **equals the Mamba-1 SS2D with
Δ and A tied per head** (check C, float64), and (check G) that the copied
scaffold is bit-identical to `JiTVMamba`'s. `scripts/check_vmamba2_cuda.py` is
the GPU check **and** hardware probe: it reports whether the Triton kernel runs
on the GPU in bf16 / fp32 and prints which `force_fp32` to use. Triton
officially targets Ampere+; run it on Kaggle T4 before training there.

## JiT-S2-Spatial-Global (`model: spatial_global`)

`src/models/spatial_global.py` is a **separate model** (`spatial_mamba.py`
untouched): the Spatial-Mamba no-gate scaffold (one row-major scan, SASF,
d_state 1) with JiT's persistent class tokens that **never enter the scan**.
Image↔image mixing is the stock scan + SASF; every interaction with a token is
linear, undecayed and order-free, through the block's own `x_proj` / `dt_proj`.
It replaces `vmamba_global` (commit 17e2793, removed; checkpoints of it need
that commit to load).

Per block, with `v = Δ ⊙ u` for both groups:

- `S = (1/M) Σ_m v^e_m B^e_m` and `G = (1/L) Σ_s v_s B_s`, each (B, d_inner, 1),
  computed in fp32 with autocast off;
- image: the memory anchors the scan states **before SASF**,
  `h = SASF(x + α_xe ⊙ S)`, then `y = C·h + D·u`;
- tokens (not fused): `y^e = (α_ee ⊙ S + α_ex ⊙ G)·C^e + D·u^e`;
- then out_norm [· SiLU(z)] + out_proj on all rows, everything from the same
  block input.

The kernel call is the baseline's, unchanged (L = 64 in every block). This is
exact because of the anchored recurrence:
- take a = α_xe and Ā = exp(ΔA) elementwise. Then
  `x'_t = Ā x'_{t−1} + (1 − Ā)(aS) + v_t B_t` with `x'_0 = aS` gives
  `x' = x + aS`, and SASF fuses that;
- SASF is linear and pads by replication, so a spatially constant map comes
  out as `κ ⊙ map`, with `κ_c = Σ_j α_j Σ taps_j[c]` (27 at the ones-init with
  3 dilations);
- so every cell reads `C_t κ ⊙ α_xe ⊙ S`, undecayed.

| `model:` key | values | meaning |
|---|---|---|
| `global_len` | default 8 | M tokens; `0` builds `JiTSpatialMamba`'s baseline exactly |
| `global_start` | default 4 | block the tokens join at, `[0, depth)` |
| `global_readback` | `true` (default) \| `false` | `false` = write only: no G, no `alpha_ex`, tokens read S only |
| `global_source` | `tokens` (default) \| `linear` \| `linear_class` | `linear`: no tokens, per-block offset `s_l = W_l SiLU(c)` (see below); `linear_class`: the same with `s_l = W_l SiLU(y_emb)`; both need `global_len: 0`, `global_readback: false` |
| `offset_bias` | `false` (default) \| `true` | offset sources only: `s_l += b_l`, a zero-init (d_inner,) Parameter per block (see below) |
| `d_state`, `gate`, `sasf_dilations`, `lpu`, `grad_checkpoint`, `ffn`, `norm` | as `spatial_mamba` | `d_state` must be 1 |

**Reused vs new.**
- `JiTSpatialGlobal` subclasses `JiTSpatialMamba(in_context_len=M,
  in_context_positions=None, content "class")`, so these are all reused:
  - the slots (`incontext_pos_embed`, std 0.02);
  - insertion, persist & update and the strip;
  - adaLN / FFN for the tokens;
  - the LPU and conv-FFN centre tap;
  - `initialize_weights`.
- It then swaps the mixers of blocks `start … depth−1` for
  `SpatialGlobalSSM(StructureAwareSSM)` carrying the same weights. The swap runs
  under `fork_rng`, so the shared weights and the RNG state after construction
  equal the Spatial prefix model's at the same seed.
- The scan's A, D and delta bias are taken in `promote_types(dtype, fp32)`:
  identical to `.float()` for fp32 / bf16, exact in the float64 proofs.

**Token features differ from the in-context class tokens:** in_proj → DWConv
**centre tap + bias** → SiLU (spatial_mamba's `token_conv`, used by the aux
tokens). The class tokens get the raw in_proj output.

**Gains.** `alpha_xe` / `alpha_ee` / `alpha_ex` are (d_inner,), ones-init and
flat 1-D (no decay). Blocks before `global_start` keep plain `StructureAwareSSM`
with no gains. An unused gain there (or write-only's `alpha_ex`) would have
`.grad is None`, which crashes DDP (built without `find_unused_parameters`).

The **last block** (`depth − 1`, `emit_tokens=False`) holds `alpha_xe` only:
- its token rows are stripped right after it, so it computes no G and no token read;
- its token rows are just `D u^e`;
- `alpha_ee` / `alpha_ex` there would get an all-zero gradient through the strip
  slice (dead weights, no DDP error).

**Guards.**
- Every other spatial_mamba token / conditioning option is accepted only to be
  asserted off: `in_context_len/start/positions/content` (token source only; the
  offset sources take them, content `class`), `aux_tokens`, `dwconv_can`,
  `sasf_can`, `ssm_norm`, `feature_rope`, `sasf_state_kernels` ≠ shared, and
  `d_state` ≠ 1. `build_model` passes them, so a config that sets one fails.
- There is no softmax mode: at d_state 1 its logits `C_t·B^e_m` are products of
  two scalars.
- `ffn` (conv FFNs), `norm: derf` and `gate: true` are allowed but untested in
  training.

| Tiny-IN config under `configs/tiny_imagenet/` | params | ΔMACs over `jit-s2-spatial-nogate` (expected) |
|---|---|---|
| `jit-s2-spatial-nogate-global-full` (M 8) | 29,697,636 | +95,797,248 |
| `jit-s2-spatial-nogate-global-writeonly` (M 8) | 29,694,948 | +95,625,216 |

Params are the no-gate 29,686,116 + M·384 (slots) + 384·(3 or 2)·7 (blocks 4–10)
+ 384 (block 11). The ΔMACs are the token rows' linears (they skip the scan and
SASF) plus the S / G einsums; the anchor and the token read are elementwise.

The notebooks
(`notebooks/tiny_imagenet/jit-s2-spatial-tinyin-nogate-global-{full-m8,writeonly-m8}.ipynb`)
resume only from paths containing that tag (`spatial-global-…`).

`tests/test_spatial_global_cpu.py` proves:
- `global_len: 0` is bit-identical to `JiTSpatialMamba`, and the no-token mixer
  is `StructureAwareSSM`;
- the shared init equals the Spatial prefix model's;
- the mixer equals a naive float64 transcription (explicit decay sums, + aS,
  replicate-clamped SASF; both modes, `emit_tokens` and gate on / off,
  rectangular grid);
- the anchored recurrence, and SASF of a constant map = κ ⊙ map;
- token-permutation equivariance, S / G order independence, D counted once;
- bf16 with fp32 memories;
- counts and no decay, no dead parameters, strict loading, guards, grad
  checkpointing and both `build_model`s.

`scripts/check_spatial_global_cuda.py --config full|writeonly|offset-linear|offset-class` is the
GPU check: kernel vs ref, bf16, it/s, peak memory and fvcore ΔMACs (within 2 %)
vs the no-gate and in-context class3 runs. `scripts/measure_spatial_global.py`
is the diagnostic, per block over t and class (for the linear source S is
s_l, and `‖G‖/‖S‖` / `tok_read` are NaN):
- `‖C·SASF(α_xe S)‖/‖C·SASF(x)‖`;
- `‖G‖/‖S‖`, `‖S‖`;
- the class and time fractions of the mean S.

- `tok_read = ‖(α_ee S + α_ex G)·C^e‖/‖D u^e‖` over the token rows (blocks
  start … depth−2; NaN in the last block).

It uses training images, the only labelled split. `src/internals.py` /
`scripts/measure_internals.py` are not ported: the model reports
`in_context_len == M`, but its tokens are not in the scan.

**Measured, M = 8.** Write-only and full both reach FID 91.07 (no-gate 93.95),
with `alpha_ee` / `alpha_ex` at exactly 1.000 and `alpha_xe` at 1.000–1.005 in
both runs. The token reads are inert: each block's S_l acts as a state offset
that depends on (t, y) only. The two additions below test that.

### Linear offset control (`global_source: linear`)

There are no condition tokens: no slots, no insertion, no strip, and the scan
length is H·W in every block.
- **Offset.** Blocks `start … depth−1` get `SpatialOffsetSSM(StructureAwareSSM)`,
  `h = SASF(x + s_l)`, `y = C·h + D·u`, with `s_l = W_l SiLU(c)`, `c = t_emb + y_emb`
  (the adaLN vector).
  - `W_l` is `offset_proj.{k}.weight` (d_inner, D): spatial_mamba's
    `CANGenerator` reused, a raw zero Parameter (no RNG, no xavier), no bias,
    fp32 with autocast off.
  - It is computed at the model level (`_anchor_sources`) and reaches the mixer
    through `JiTSpatialBlock`'s `can` slot, which CAN (asserted off) leaves free.
- **Init.** Built under `fork_rng`, so the shared weights and RNG state equal
  the no-gate `JiTSpatialMamba`'s at the same seed. At zero-init it computes
  that model's function exactly. There are no gains.
- **Guards.** `global_len: 0` and `global_readback: false` are asserted.
- **Cost.** Params 29,686,116 + 8·384·384 = **30,865,764**; ΔMACs +1,179,648
  (the 8 linears; the add is elementwise).
- **Dtypes.** A, D and the delta bias are taken in `promote_types` (so a float64
  `SpatialOffsetSSM` differs from `StructureAwareSSM`'s `.float()` path; fp32 /
  bf16 are identical).

| Tiny-IN config | params | notebook (tag) |
|---|---|---|
| `jit-s2-spatial-nogate-offset-linear` | 30,865,764 | `…-tinyin-nogate-offset-linear.ipynb` (`spatial-offset-linear`) |

### Class-only offset (`global_source: linear_class`)

**Measured, linear.** `jit-s2-spatial-nogate-offset-linear` reaches FID 96.44.
With `--global_freeze time` on the same checkpoint (s_l replaced by its
training-density time average per class) it reaches 86.47. `linear_class`
trains that class-only offset from scratch.
- **Model.** Identical to `linear`: same `SpatialOffsetSSM`, anchor before SASF,
  zero-init `offset_proj` generators, blocks `start … depth−1`, `fork_rng`, and
  parameter names and count (30,865,764). The only difference is the
  generator's input: `s_l = W_l SiLU(y_emb)` instead of `W_l SiLU(t_emb + y_emb)`.
  - `_anchor_sources` receives the `y_emb` the forward already computed. The
    null class is `y_emb(null)`: label drop is external.
  - t reaches the model through adaLN only, exactly as before.
  - The two sources' checkpoints load into each other on shapes. Only
    `model_signature`'s `global_source` tells them apart, so each refuses the
    other.
- **Freeze.** `s_l(t, y) = s_l(y)`, so:
  - `time` is the identity. `set_global_freeze` refuses it, and so does
    `evaluate.py`, before any work;
  - `class` equals `all`: both are `mean_y s_l(y)`, one vector per block, up to
    the rounding of the quadrature weights;
  - the notebook runs `FREEZE_MODES = ["all"]` only.
- **Diagnostic.** `measure_spatial_global.py` handles it like `linear`; its
  `time_frac` is ~0, and `main` prints it as a sanity line.

| Tiny-IN config | params | notebook (tag) |
|---|---|---|
| `jit-s2-spatial-nogate-offset-class` | 30,865,764 | `…-tinyin-nogate-offset-class.ipynb` (`spatial-offset-class`) |
| `jit-s2-spatial-nogate-offset-class-fno-time` (+ `time_embed: fno`, see the FNO section) | 30,733,444 | `…-tinyin-nogate-offset-class-fno-time.ipynb` (`spatial-offsetclass-fno`, RUN `exp_spatial_offsetclass_fno`, CFG sweep cell) |
| `jit-s2-spatial-nogate-offset-class-incontext-class3` (+ class3's `in_context_*` keys: 3 class tokens in the scan from block 4, L = 67; the offset is added to the grid states only, the tokens are exactly class3's; at zero-init == class3, tests J–O of `test_spatial_offset_class_cpu.py`; GPU check `--config offset-class-incontext-class3`) | 30,866,916 | `…-tinyin-nogate-offset-class-incontext-class3.ipynb` (`spatial-offsetclass-tok3`, RUN `exp_spatial_offsetclass_tok3`, CFG sweep cell) |

ImageNet-256 B/16: `configs/imagenet/jit-b16-spatial-nogate-offset-class-imagenet.yaml` (123,294,756 params, builder check in H below), launched as MODEL `spatial-nogate-b16-offset-class` by `scripts/aris/submit_imagenet.sh`.

`tests/test_spatial_offset_class_cpu.py` proves:
- `tokens` (full / write-only / M 0 / gate on) and `linear` are bit-identical to
  `cf2c2b1` (pinned; `OFFSET_CLASS_REFERENCE=<rev>` overrides), `linear`'s
  three frozen forwards included;
- `linear_class` at zero-init equals the no-gate model (`== 0`, same RNG,
  weights transplanted);
- s_l is identical for the same y at another t and on another image (`== 0`),
  and equals `offset_proj_k(SiLU(y_emb))` and `capture_sources`, while `linear`
  with the same weights moves with t;
- with the same s, the mixers and `_forward_global` equal `linear`'s (`== 0`);
- no dead parameters, the count, the guards;
- the freeze: `time` raises, the `all` / `class` tables and forwards equal naive
  float64 loops, and class == all;
- **H:** both `build_model`s, and the signatures (`linear` ↔ `linear_class` and a
  signature without `global_source` refused);
- the diagnostic's `time_frac` ≤ 1e-12.

`check_spatial_global_cuda.py --config offset-class` is the GPU check.

### Offset bias (`offset_bias: true`)

A learned constant per block for either offset source:
`s_l = g_l(input) + b_l`, with `g_l = offset_proj[k]` (`W_l SiLU(c)` or
`W_l SiLU(y_emb)`).
- **Parameter.** `b_l` is `offset_bias.{k}`, a raw (d_inner,) Parameter
  (`nn.ParameterList`) per block `start … depth−1`.
  - It is zero-init and draws no random numbers. It is registered last, so
    every other weight, the key order and the RNG state equal the no-bias
    model's at the same seed.
  - It is 1-D, so `add_weight_decay` gives it no decay.
  - `_anchor_sources` adds it to the generators' output in their dtype (fp32
    or above). The anchor position, mixer and forward are unchanged.
- **Init.** At zero-init the model is the no-gate model exactly.
- **Guards.** It needs an offset source (with tokens it raises) and must be a bool.
- **Cost.** +NB·d_inner params (Tiny-IN +3,072); ΔMACs unchanged (the add is
  elementwise).
- **Freeze.** The tables include `b_l`, because `capture_sources` records the
  `s` each mixer receives. For `linear_class`, `all` = `b_l + mean_y W_l SiLU(y_emb)`
  (== `class`), and `time` stays refused.
- **Diagnostic.** `measure_spatial_global.py` adds the per-sample metric
  `b_over_s = ‖b_l‖ / ‖s_l‖` (NaN for the token source and for offsets without
  a bias).
- **Signature.** `model_signature` carries `offset_bias`. A checkpoint saved
  before the key matches only a config that leaves it false, so bias and no-bias
  checkpoints refuse each other's configs.

| Tiny-IN config | params | notebook (tag) |
|---|---|---|
| `jit-s2-spatial-nogate-offset-class-bias` (`linear_class` + bias) | 30,868,836 | `…-tinyin-nogate-offset-class-bias.ipynb` (`spatial-offsetbias-class`, RUN `exp_spatial_offsetbias_class`, `FREEZE_MODES = ["all"]`) |

`tests/test_spatial_offset_bias_cpu.py` proves:
- `offset_bias: false` is bit-identical to `5e83e4d` (pinned;
  `OFFSET_BIAS_REFERENCE=<rev>` overrides) for `linear`, `linear_class` and
  tokens, frozen forwards included;
- the bias model at zero-init equals the no-gate model (`== 0`, same RNG, the
  no-bias model's keys first);
- `b_l` gets a `.grad` at init and a non-zero one after perturbing;
- the bias model equals the no-bias model fed `s + b` (`== 0`);
- the counts, the no-decay group and the guards;
- the freeze tables equal naive float64 loops with `b_l` (and the
  `linear_class` closed form);
- both `build_model`s and the signatures, both ways;
- `b_over_s`.

`check_spatial_global_cuda.py --config offset-class-bias` is the GPU check.

### Freeze ablation (`set_global_freeze`, `evaluate.py --global_freeze all|class|time`)

It mirrors `set_can_freeze`. Each global block's **image anchor source**
S_l(t, y) (S for the tokens, s_l for the linear source) is replaced by:
- `all`: `E_t mean_y S_l`, one vector per block;
- `class`: `mean_y' S_l(t, y')` at the sample's t;
- `time`: `E_t' S_l(t', y)` for the sample's y; the null class keeps its own average.

`E_t` and `mean_y` are as for CAN (`logit_normal_nodes`, 64 nodes; the real
classes, null excluded).

- **Defined only** where S_l is a function of (t, y): the linear sources, or
  tokens with `global_readback: false`. In full mode S reads the image through
  G, so `set_global_freeze` raises. For `linear_class`, `time` raises (it is
  the identity) and `class` == `all` (see above).
- **Image anchor only.** For tokens only the anchor is replaced
  (`terms(S_img=…)`); the token stream keeps its own S.
- **Capture.** `capture_sources(t, y)` runs the model's own forward on a zero
  image with the freeze off; pre-hooks record each mixer's source.
- **Tables.** `all` / `time` are built at set time from the current weights,
  so `evaluate.py` sets the freeze inside `swap_ema`. A forward after any
  in-place weight change raises (`_version` of every parameter).
- **`class`.** Computed per distinct t and cached per t value (the sampler
  reuses its t grid).
- **Forward path.** The token source without a freeze is
  `JiTSpatialMamba.forward` untouched. Otherwise `_forward_global` runs the
  same loop and passes block i ≥ start its source.
- **Outputs.** Default out dir `eval_globalfreeze_<mode>`, recorded in
  `eval_results.json`. The flag is exclusive with the CAN flags.
- **Notebooks.** The write-only notebook is now eval-only (`RUN_TRAIN = False`,
  `RUN_PLAIN = False`, `FREEZE_MODES = ["class", "all", "time"]`). It re-runs
  the freeze CPU test every session before the evals.

`tests/test_spatial_global_freeze_offset_cpu.py` proves:
- tokens without a freeze are bit-identical to `d13b59e` (pinned;
  `GLOBAL_FREEZE_REFERENCE=<rev>` overrides);
- write-only S is image-independent (`== 0`);
- the override with the captured S reproduces the output (float64);
- the three tables and frozen forwards equal a naive float64 loop, with their
  invariances, on both sources;
- the guards and the class cache;
- linear at zero-init equals the no-gate model (`== 0`, same RNG);
- `SpatialOffsetSSM` equals a naive transcription;
- no tokens and no dead parameters in the linear model;
- the counts, both `build_model`s and the signature back-compat;
- the diagnostic's `tok_read` and linear metrics.

`check_spatial_global_cuda.py --config offset-linear` is the GPU check.

When adding a new arm, keep the "off" setting byte-identical to the previous
model and prove it in a CPU test under `tests/` (see
`tests/test_incontext_row_cpu.py` check A, which transplants weights from
`git show HEAD:` and asserts `max|diff| == 0`).

## JiT attention baseline (`model: jit`)

Tiny-IN JiT-S/8 runs on the Spatial no-gate recipe (byte-identical outside `model:` / name / output_dir): `configs/tiny_imagenet/jit-s2-attn.yaml` (adaLN only, 32,728,896 params) and `jit-s2-attn-incontext-m8.yaml` (8 class tokens `y_emb + slot` prepended once at block 4, unrotated by the RoPE, stripped before the head; 32,731,968), notebooks `notebooks/tiny_imagenet/jit-s2-attn-tinyin{,-incontext-m8}.ipynb`, proved by `tests/test_jit_tinyin_cpu.py`.

## Wiring

`build_model` is duplicated in `scripts/run_experiment.py` and
`scripts/evaluate.py`. These have drifted apart before — **update both** whenever
a model flag is added (for `vmamba`, `spatial_mamba`, `vmamba_sasf`, `vmamba2` and `spatial_global` alike), or evaluation
will silently build a different model than training did. `evaluate.py --can_zero`,
`--can_freeze` and `--global_freeze` (eval ablations; the freezes are set inside
the EMA swap) have no training counterpart. Both entry points check the checkpoint's
`model_signature` (see the register cross-attention section), so a config that
builds another architecture is refused instead of loading on matching shapes. A
key missing from a saved signature (a constructor argument added later) matches
when the config leaves it at the class default. `time_embed` is wired in both
`build_model`s for `spatial_mamba` and `spatial_global`; `scripts/fno_time_norms.py`
builds through `evaluate.py::build_model`. `embed_tgate` / `embed_mix_k` are wired
in both `build_model`s for `spatial_mamba` only.
`scripts/profile_model.py` passes only `feature_rope`, `a_tie`, `bc_rope` and `scan_paths` through for vmamba (not `aux_tokens`) and no conditioning flags
at all, and does not build `spatial_mamba` or `spatial_global`; complexity numbers come from `evaluate.py::build_model` via
`notebooks/tiny_imagenet/jit-s2-vmamba-tinyin-complexity.ipynb`.

## Tests

CPU tests stub `mamba_ssm` with a reference selective scan, so they run without a
GPU. Run them from the repo root with `PYTHONPATH=.` — without it,
`from src.models.vmamba import ...` fails and the tests' `try/except` misreports
it as a missing `mamba_ssm`.
