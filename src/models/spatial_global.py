"""
src/models/spatial_global.py
============================
JiT-S2-Spatial-Global: JiT-S2-Spatial-Mamba (src/models/spatial_mamba.py: ONE
row-major scan, SASF state fusion, d_state 1) with JiT's persistent in-context
class tokens, connected to the image WITHOUT entering the scan:

  - image <-> image mixing is the stock scan + SASF, unchanged;
  - every interaction that involves a condition token is linear, undecayed
    and order-free, through the block's OWN x_proj / dt_proj (B, C, Delta).

Tokens (JiTSpatialMamba's in-context scaffolding, reused unchanged): M =
global_len copies of y_emb + a learned slot (init std 0.02), prepended once at
block global_start, carried & updated by every later block (same adaLN
modulation, residuals, LPU / FFN as the image tokens), stripped before the
final layer.

Per block (u: image features after in_proj -> DWConv -> SiLU; u^e: token
features after in_proj -> DWConv CENTRE TAP + bias -> SiLU; d_state N = 1):

    dt_r, B, C = split(x_proj u)          Delta = softplus(dt_proj dt_r + b)
    v = Delta * u                         (both groups, same weights)
    S = (1/M) sum_m v^e_m B^e_m           (B, d_inner, 1)  tokens -> memory
    G = (1/L) sum_s v_s   B_s             (B, d_inner, 1)  image  -> memory

    image   x  = scan(u)  (states, C = 1, D = None: the stock kernel, unchanged)
            h  = SASF(x + a_xe * S)                  <- memory BEFORE the fusion
            y  = C_t h_t + D u_t
    tokens  y^e_m = (a_ee * S + a_ex * G) C^e_m + D u^e_m     (not fused)

then LayerNorm [* SiLU(z)] + out_proj for all rows. Everything is computed from
the same block input (synchronous). S, G, v and the anchor run in fp32 with
autocast off and are cast back to the scan's dtype.

Why no kernel change is needed (the anchored recurrence). With a = a_xe and
Abar_t = exp(Delta_t A) elementwise per channel,

    x'_t = Abar_t * x'_{t-1} + (1 - Abar_t) * (a S) + v_t B_t,   x'_0 = a S

gives x'_t - a S = Abar_t (x'_{t-1} - a S) + v_t B_t: the stock state. So the
anchored state is x + a S, and SASF fuses it. SASF is linear and pads by
replication, so a spatially constant map comes out as kappa * map, kappa_c =
sum_j alpha_j sum(taps of kernel j, channel c) (27 at the ones-init): the
image reads C_t * kappa * a_xe * S, undecayed and the same at every cell.

global_readback=False is "write only": no G, no a_ex, the tokens read S only.
global_len=0 builds JiTSpatialMamba's baseline exactly.

Gains a_xe, a_ee, a_ex: (d_inner,), ones-init, flat 1-D (no weight decay).
Only blocks that carry tokens get them. The LAST block (whose token rows are
stripped right after it) holds a_xe only: its token outputs reach nothing, so
it computes neither G nor the token read, and its token rows are D u^e. Every
parameter therefore receives a non-zero gradient.

Token features differ from spatial_mamba's in-context class tokens, which are
the raw in_proj output (no conv, no SiLU): these get the centre tap + bias and
SiLU (spatial_mamba's token_conv convention for the aux tokens), so u^e lives on
the same distribution as the image u that v = Delta * u is built from.

global_source="linear" is the token-free control: no global condition tokens
(global_len 0; scan length H*W in every block unless in-context tokens are
added, see below); each block l >= global_start
adds its own offset s_l = W_l SiLU(c) (c = t_emb + y_emb, the adaLN vector;
W_l zero-init, no bias: spatial_mamba's CANGenerator) where the token path adds
a_xe * S, i.e. h = SASF(x + s_l) (SpatialOffsetSSM). At zero-init it computes
the no-gate JiTSpatialMamba function exactly.

global_source="linear_class" is the same model (same SpatialOffsetSSM, same
zero-init generators, same blocks and parameters) with the generator fed
SiLU(y_emb) instead of SiLU(c): s_l = W_l SiLU(y_emb) depends on the class only
(the null class uses y_emb(null)); t reaches the model through adaLN alone.
Its "time" freeze is the identity and is refused; its "class" and "all" freezes
both give mean_y s_l(y) (equal up to the rounding of the quadrature weights).

offset_bias=True (either offset source) adds a learned per-block constant:
s_l = g_l(input) + b_l, b_l = offset_bias[k] a raw (d_inner,) Parameter,
zero-init (no random numbers), 1-D (no weight decay), added in the
generator's dtype (fp32 or above). The freeze tables see s_l with b_l in it.

In-context class tokens inside the scan (offset sources only; in_context_len /
in_context_start / in_context_content "class" / in_context_positions): exactly
spatial_mamba's in-context class tokens -- [y_emb + slot] prepended once at
block in_context_start, each scanned just before its grid cell as the raw
in_proj output (no DWConv, no SiLU), LPU centre tap, stripped after the last
block. s_l is added to the GRID states only, before SASF; a token's output is
C h + D u of its own state, without the offset and without fusion. At zero-init
it computes JiTSpatialMamba with the same tokens exactly. The global tokens
(global_len > 0) cannot be combined with them: both use the same slots.

Eval ablation set_global_freeze("all" | "class" | "time") replaces the image's
anchor source (S_l for the tokens, s_l for the linear source) by an average of
S_l(t, y): over t and the real classes, over the real classes at the sample's
t, or over t for the sample's class, as set_can_freeze does for CAN. Defined
only where S_l is a function of (t, y) alone: the linear source, or the token
source in write-only mode (in full mode S depends on the image through G).
The anchor source reaches the mixer through the block's `can` slot (CAN is
asserted off in this model): None, or a (B, d_inner) tensor.

Proven by tests/test_spatial_global_cpu.py,
tests/test_spatial_global_freeze_offset_cpu.py and
tests/test_spatial_offset_class_cpu.py (J-O: the in-scan tokens); scripts/check_spatial_global_cuda.py
is the GPU check.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn

from src.models.spatial_mamba import (StructureAwareSSM, JiTSpatialMamba, CANGenerator,
                                     CAN_FREEZE_MODES, logit_normal_nodes)

GLOBAL_SOURCES = ("tokens", "linear", "linear_class")
OFFSET_SOURCES = ("linear", "linear_class")     # token-free: SpatialOffsetSSM + offset_proj
GLOBAL_FREEZE_MODES = CAN_FREEZE_MODES          # ("all", "class", "time")


class SpatialGlobalSSM(StructureAwareSSM):
    """spatial_mamba's Structure-aware SSM (d_state 1) with undecayed global
    condition-token memories.

    Same parameters and init as StructureAwareSSM (it calls its __init__ with
    no tokens and every option off), plus the gains. x: (B, M + H*W, D) with the
    M condition tokens in front; M = 0 is StructureAwareSSM.forward exactly.

    emit_tokens=False is the last token-carrying block: only alpha_xe exists,
    G and the token read are skipped, and the token rows return the D term.
    """
    def __init__(self, d_model, d_conv=3, expand=1, gate=True, dilations=(1, 3, 5),
                 proj_drop=0.0, readback=True, emit_tokens=True):
        super().__init__(d_model=d_model, d_state=1, d_conv=d_conv, expand=expand,
                         gate=gate, dilations=dilations, proj_drop=proj_drop)
        self.readback = bool(readback)
        self.emit_tokens = bool(emit_tokens)
        # Ones-init, flat 1-D: no random numbers, no weight decay.
        self.alpha_xe = nn.Parameter(torch.ones(self.d_inner))
        if self.emit_tokens:
            self.alpha_ee = nn.Parameter(torch.ones(self.d_inner))
            if self.readback:
                self.alpha_ex = nn.Parameter(torch.ones(self.d_inner))

    def _ssm_params(self, u):
        """u: (B, d_inner, L) -> dt (raw, pre-bias) (B, d_inner, L), B, C (B, 1, L)."""
        x_dbl = torch.einsum("bdl,od->bol", u, self.x_proj_weight)
        dt_r, B_ssm, C_ssm = torch.split(x_dbl, [self.dt_rank, 1, 1], dim=1)
        dt = torch.einsum("brl,dr->bdl", dt_r, self.dt_projs_weight)
        return dt, B_ssm, C_ssm

    def terms(self, x, H, W, S_img=None):
        """Everything before the output norm, as a dict (the forward, the proofs
        and the diagnostic share it): z, u_e, u_g, dt, B_x, C_x, dt_e, B_e, C_e,
        ve, S, G, states (the kernel's, before the anchor), anchor (a_xe * S),
        h (fused anchored states), y_g (image rows), y_e (token rows, fp32).

        S_img (B, d_inner) or None: replaces S in the IMAGE anchor only
        (set_global_freeze); the token rows keep this block's own S."""
        B, L_in, _ = x.shape
        d_inner, HW = self.d_inner, H * W
        M = L_in - HW
        assert M > 0, "terms() needs condition tokens; got L_in=%d for %dx%d" % (L_in, H, W)

        # 1. in_proj, then split: the tokens never enter the scan
        xz = self.in_proj(x)
        u, z = xz.chunk(2, dim=-1) if self.gate else (xz, None)
        # 2. features: grid DWConv + SiLU (unchanged); tokens centre tap + SiLU
        k = self.d_conv // 2
        u_e = self.act(u[:, :M].transpose(1, 2) * self.conv2d.weight[:, 0, k, k].unsqueeze(-1)
                       + self.conv2d.bias.unsqueeze(-1))                      # (B, d_inner, M)
        u_g = u[:, M:].reshape(B, H, W, d_inner).permute(0, 3, 1, 2).contiguous()
        u_g = self.act(self.conv2d(u_g)).reshape(B, d_inner, HW)               # (B, d_inner, HW)
        u_e = u_e.to(u_g.dtype)
        # 3. dt / B / C, both groups through the same weights
        dt, B_x, C_x = self._ssm_params(u_g)
        dt_e, B_e, C_e = self._ssm_params(u_e)
        # 4. memories, fp32 with autocast off, from this block's features
        ct = torch.promote_types(u_g.dtype, torch.float32)
        with torch.autocast(device_type=x.device.type, enabled=False):
            bias = self.dt_projs_bias.to(ct)[None, :, None]
            ve = F.softplus(dt_e.to(ct) + bias) * u_e.to(ct)                    # (B, d_inner, M)
            S = torch.einsum("bdm,bnm->bdn", ve, B_e.to(ct)) / M               # (B, d_inner, 1)
            G = None
            if self.readback and self.emit_tokens:
                vx = F.softplus(dt.to(ct) + bias) * u_g.to(ct)
                G = torch.einsum("bdl,bnl->bdn", vx, B_x.to(ct)) / HW          # (B, d_inner, 1)
        # 5. the stock scan, read out as states (C = 1, D = None), as the base
        A = -torch.exp(self.A_logs.to(ct))                                     # (d_inner, 1)
        B_scan = B_x.unsqueeze(1).contiguous()                                 # (B, 1, 1, HW)
        states = selective_scan_fn(
            u_g, dt.contiguous(), A, B_scan, torch.ones_like(B_scan), None,
            z=None,
            delta_bias=self.dt_projs_bias.to(ct),
            delta_softplus=True,
            return_last_state=False,
        )                                                                      # (B, d_inner, HW)
        # 6. anchor BEFORE SASF, fuse, observe
        with torch.autocast(device_type=x.device.type, enabled=False):
            S_anchor = S if S_img is None else S_img.to(ct)[..., None]
            anchor = self.alpha_xe.to(ct)[None, :, None] * S_anchor             # (B, d_inner, 1)
            anchored = (states.to(ct) + anchor).to(states.dtype)
        h = self.state_fusion(anchored.view(B, d_inner, H, W)).reshape(B, d_inner, HW)
        y_g = h * C_x + u_g * self.Ds.view(-1, 1)                              # (B, d_inner, HW)
        # 7. token rows (not fused): (a_ee S + a_ex G) C^e + D u^e
        with torch.autocast(device_type=x.device.type, enabled=False):
            y_e = self.Ds.to(ct)[None, :, None] * u_e.to(ct)
            if self.emit_tokens:
                mem = self.alpha_ee.to(ct)[None, :, None] * S
                if self.readback:
                    mem = mem + self.alpha_ex.to(ct)[None, :, None] * G
                y_e = y_e + mem * C_e.to(ct)                                   # (B, d_inner, M)
        return dict(z=z, u_e=u_e, u_g=u_g, dt=dt, B_x=B_x, C_x=C_x, dt_e=dt_e, B_e=B_e,
                    C_e=C_e, ve=ve, S=S, G=G, states=states, anchor=anchor, h=h,
                    y_g=y_g, y_e=y_e)

    def forward(self, x, H, W, can=None):
        """x: (B, M + H*W, D) -> same shape. JiTSpatialBlock's `can` slot carries
        None or a frozen anchor source S (B, d_inner) (set_global_freeze); CAN
        kernels are not combined with this model."""
        assert can is None or torch.is_tensor(can), (
            "spatial_global does not support the CAN kernels (the can slot carries "
            "the frozen anchor source)")
        if x.shape[1] == H * W:
            assert can is None, "an anchor source needs the condition tokens"
            return StructureAwareSSM.forward(self, x, H, W)
        t = self.terms(x, H, W, S_img=can)
        y = torch.cat([t["y_e"].to(t["y_g"].dtype), t["y_g"]], dim=-1)          # (B, d_inner, M+HW)
        y = self.out_norm(y.transpose(1, 2))
        if t["z"] is not None:
            y = y * F.silu(t["z"])
        return self.proj_drop(self.out_proj(y))


class SpatialOffsetSSM(StructureAwareSSM):
    """StructureAwareSSM (d_state 1, no tokens) whose scan states are offset by
    a per-sample vector s (B, d_inner) BEFORE SASF: h = SASF(x + s), y = C h +
    D u. The mixer of global_source="linear" / "linear_class": s = W_l SiLU(c)
    (resp. W_l SiLU(y_emb)) is computed by the model and arrives through the
    block's `can` slot. Same parameters as StructureAwareSSM; s = 0 is
    StructureAwareSSM.forward exactly (the same operations, plus + 0).

    in_context_positions: StructureAwareSSM's in-context tokens, unchanged. x
    may carry P = len(positions) tokens in front of the grid, each scanned just
    before its cell (raw in_proj output, no conv, no SiLU). The offset is added
    to the grid states only; a token's output is C h + D u of its own state (no
    offset, not fused), so it does not depend on s."""
    def __init__(self, d_model, d_conv=3, expand=1, gate=True, dilations=(1, 3, 5),
                 proj_drop=0.0, in_context_positions=()):
        super().__init__(d_model=d_model, d_state=1, d_conv=d_conv, expand=expand,
                         gate=gate, dilations=dilations, proj_drop=proj_drop,
                         in_context_positions=in_context_positions)

    def terms(self, x, H, W, s):
        """dict: z, u_g, dt, B_x, C_x, states (the kernel's), anchor (s as
        (B, d_inner, 1)), h (fused offset states), y_g (before the output norm),
        all over the GRID rows in row-major order (z: every row). With P
        in-context tokens also their rows: u_e, C_e, states_e, y_e."""
        B, L, _ = x.shape
        d_inner, HW = self.d_inner, H * W
        P = L - HW                     # in-context tokens in front of the grid
        assert P in (0, len(self.in_context_positions)), (
            "SpatialOffsetSSM got %d tokens for a %dx%d grid; expected the grid plus "
            "0 or %d in-context tokens" % (L, H, W, len(self.in_context_positions)))
        xz = self.in_proj(x)
        u, z = xz.chunk(2, dim=-1) if self.gate else (xz, None)
        if P:                          # tokens: raw in_proj output, no conv, no SiLU
            u_e, u = u[:, :P].transpose(1, 2), u[:, P:]
        u = u.view(B, H, W, d_inner).permute(0, 3, 1, 2).contiguous()
        u = self.act(self.conv2d(u)).reshape(B, d_inner, HW)                   # (B, d_inner, HW)
        if P:                          # each token just before its cell, in scan order
            order, inv = self._scan_order(HW, u.device)
            u = torch.cat([u_e.to(u.dtype), u], dim=-1)[..., order]            # (B, d_inner, P+HW)
        x_dbl = torch.einsum("bdl,od->bol", u, self.x_proj_weight)
        dt_r, B_ssm, C_ssm = torch.split(x_dbl, [self.dt_rank, 1, 1], dim=1)
        dt = torch.einsum("brl,dr->bdl", dt_r, self.dt_projs_weight)
        ct = torch.promote_types(u.dtype, torch.float32)
        A = -torch.exp(self.A_logs.to(ct))                                     # (d_inner, 1)
        B_scan = B_ssm.unsqueeze(1).contiguous()                               # (B, 1, 1, HW)
        states = selective_scan_fn(
            u, dt.contiguous(), A, B_scan, torch.ones_like(B_scan), None,
            z=None,
            delta_bias=self.dt_projs_bias.to(ct),
            delta_softplus=True,
            return_last_state=False,
        )                                                                      # (B, d_inner, P+HW)
        if P:                          # back to [tokens, grid]; the offset and SASF: grid only
            states, u, dt, B_ssm, C_ssm = (a[..., inv] for a in (states, u, dt, B_ssm, C_ssm))
            states_e, states = states[..., :P], states[..., P:].contiguous()
        with torch.autocast(device_type=x.device.type, enabled=False):
            anchor = s.to(ct)[..., None]                                       # (B, d_inner, 1)
            anchored = (states.to(ct) + anchor).to(states.dtype)
        h = self.state_fusion(anchored.view(B, d_inner, H, W)).reshape(B, d_inner, HW)
        if not P:
            y_g = h * C_ssm + u * self.Ds.view(-1, 1)
            return dict(z=z, u_g=u, dt=dt, B_x=B_ssm, C_x=C_ssm, states=states,
                        anchor=anchor, h=h, y_g=y_g)
        # Observation on all rows at once, as StructureAwareSSM (same dtypes)
        y = torch.cat([states_e, h], dim=-1) * C_ssm + u * self.Ds.view(-1, 1)
        return dict(z=z, u_g=u[..., P:], dt=dt[..., P:], B_x=B_ssm[..., P:],
                    C_x=C_ssm[..., P:], states=states, anchor=anchor, h=h, y_g=y[..., P:],
                    u_e=u[..., :P], C_e=C_ssm[..., :P], states_e=states_e, y_e=y[..., :P])

    def forward(self, x, H, W, can=None):
        """x: (B, [P +] H*W, D) -> same shape; `can` is the offset s
        (B, d_inner) (required)."""
        assert torch.is_tensor(can), "SpatialOffsetSSM needs its offset s in the can slot"
        t = self.terms(x, H, W, can)
        y = torch.cat([t["y_e"], t["y_g"]], dim=-1) if "y_e" in t else t["y_g"]
        y = self.out_norm(y.transpose(1, 2))
        if t["z"] is not None:
            y = y * F.silu(t["z"])
        return self.proj_drop(self.out_proj(y))


class JiTSpatialGlobal(JiTSpatialMamba):
    """JiT-S2-Spatial-Mamba with M global condition tokens outside the scan.

    Built as JiTSpatialMamba(in_context_len=M, in_context_positions=None,
    content "class", start global_start) -- the same slots, insertion, persist
    & update and strip -- then the mixers of blocks global_start .. depth-1 are
    replaced by SpatialGlobalSSM carrying the SAME weights (only the gains are
    new). The swap runs under fork_rng, so the RNG state after construction
    (and every shared weight) equals the Spatial prefix model's at the same
    seed. global_len=0 is JiTSpatialMamba's baseline, unchanged.

    global_source="linear" (with global_len 0) instead swaps those mixers for
    SpatialOffsetSSM and adds offset_proj[k] (zero-init W_l SiLU(c)); and
    global_source="linear_class" builds the same modules but feeds the
    generators SiLU(y_emb) (class only). offset_bias=True (offset sources
    only) adds offset_bias[k], a zero-init b_l: s_l = g_l(.) + b_l. The offset
    sources also take JiTSpatialMamba's in-context class tokens (in_context_len
    / _start / _content / _positions, passed through unchanged; independent of
    global_start). See the module docstring, set_global_freeze for the eval
    ablation.

    spatial_mamba's other token / conditioning options (and, for the token
    source, the in_context_* ones) are accepted only to be asserted off, so a
    config that sets one fails loudly instead of being silently ignored.
    """
    def __init__(
        self,
        input_size=32,
        patch_size=2,
        in_channels=3,
        hidden_size=384,
        depth=12,
        num_heads=6,           # kept for signature parity; unused
        mlp_ratio=4.0,
        attn_drop=0.0,
        proj_drop=0.0,
        num_classes=10,
        bottleneck_dim=128,
        d_state=1,
        d_conv=3,
        expand=1,
        gate=True,
        sasf_dilations=(1, 3, 5),
        lpu="none",
        grad_checkpoint=False,
        ffn="swiglu",
        norm="rmsnorm",
        derf_alpha_init=0.5,
        # ── global condition tokens ──
        global_len=8,                  # M; 0 = the JiTSpatialMamba baseline
        global_start=4,                # block the tokens join at
        global_readback=True,          # False = "write only": no G, no alpha_ex
        global_source="tokens",        # "linear": no tokens, s_l = W_l SiLU(c) instead;
                                       # "linear_class": s_l = W_l SiLU(y_emb)
        offset_bias=False,             # offset sources: s_l += b_l (zero-init, per block)
        # ── in-context class tokens in the scan: offset sources only (the
        #    token source asserts them off) ──
        in_context_len=0,
        in_context_positions=None,     # [[row, col], ...]: scanned just before that cell
        in_context_content="class",
        in_context_start=0,
        # ── spatial_mamba options: accepted ONLY to be asserted off ──
        aux_tokens="none",
        dwconv_can=False,
        sasf_can=False,
        ssm_norm="none",
        feature_rope="none",
        sasf_state_kernels="shared",
        register_ca_mode="none",
        register_lpu="legacy",
        # ── orthogonal modifier, passed to JiTSpatialMamba ──
        time_embed="sinusoidal",       # "sinusoidal" | "fno" (MPDiT's FNO time embedding)
        fno_init="mpdit",              # "mpdit" | "matched" (time_embed fno only)
    ):
        off = {
            "in_context_content": (in_context_content, "class"),
            "aux_tokens": (aux_tokens, "none"),
            "dwconv_can": (bool(dwconv_can), False),
            "sasf_can": (bool(sasf_can), False),
            "ssm_norm": (ssm_norm, "none"),
            "feature_rope": (feature_rope, "none"),
            "sasf_state_kernels": (sasf_state_kernels, "shared"),
            "register_ca_mode": (register_ca_mode, "none"),
            "register_lpu": (register_lpu, "legacy"),
        }
        if global_source not in OFFSET_SOURCES:      # the global tokens use the same slots
            off.update({
                "in_context_len": (in_context_len, 0),
                "in_context_start": (in_context_start, 0),
                "in_context_positions": (in_context_positions, None),
            })
        assert isinstance(in_context_len, int) and not isinstance(in_context_len, bool) \
            and in_context_len >= 0, "in_context_len must be an int >= 0; got %r" % (in_context_len,)
        for key, (value, default) in off.items():
            assert value == default, (
                "model=spatial_global does not support %s=%r: the pairing with the "
                "global condition tokens is untested (the tokens are set by "
                "global_len / global_start)" % (key, value))
        assert d_state == 1, (
            "model=spatial_global is defined at d_state 1 (the memory is one value "
            "per channel); got d_state=%r" % (d_state,))
        assert isinstance(global_len, int) and not isinstance(global_len, bool) \
            and global_len >= 0, "global_len must be an int >= 0; got %r" % (global_len,)
        assert isinstance(global_readback, bool), (
            "global_readback must be true or false; got %r" % (global_readback,))
        assert global_source in GLOBAL_SOURCES, "Unknown global_source=%r (use %s)" % (
            global_source, " | ".join(GLOBAL_SOURCES))
        if global_source in OFFSET_SOURCES:
            assert global_len == 0, (
                "global_source=%s has no condition tokens: set global_len: 0 "
                "(got %r)" % (global_source, global_len))
            assert global_readback is False, (
                "global_source=%s has no tokens to read back: set "
                "global_readback: false" % (global_source,))
        assert isinstance(offset_bias, bool), (
            "offset_bias must be true or false; got %r" % (offset_bias,))
        assert not offset_bias or global_source in OFFSET_SOURCES, (
            "offset_bias needs an offset source (global_source linear | linear_class); "
            "got global_source=%r" % (global_source,))
        if global_len > 0 or global_source in OFFSET_SOURCES:
            assert isinstance(global_start, int) and not isinstance(global_start, bool) \
                and 0 <= global_start < depth, (
                    "global_start must be a block index in [0, %d); got %r"
                    % (depth, global_start))

        super().__init__(
            input_size=input_size, patch_size=patch_size, in_channels=in_channels,
            hidden_size=hidden_size, depth=depth, num_heads=num_heads,
            mlp_ratio=mlp_ratio, attn_drop=attn_drop, proj_drop=proj_drop,
            num_classes=num_classes, bottleneck_dim=bottleneck_dim,
            d_state=1, d_conv=d_conv, expand=expand, gate=gate,
            sasf_dilations=sasf_dilations, lpu=lpu, grad_checkpoint=grad_checkpoint,
            ffn=ffn, norm=norm, derf_alpha_init=derf_alpha_init,
            # the global tokens' slots, or (offset sources) the in-scan class tokens
            in_context_len=global_len if global_source == "tokens" else in_context_len,
            in_context_start=((global_start if global_len > 0 else 0)
                              if global_source == "tokens" else in_context_start),
            in_context_content="class",
            in_context_positions=in_context_positions,       # None for the token source
            time_embed=time_embed,
            fno_init=fno_init,
        )
        self.global_len = global_len
        self.global_start = global_start
        self.global_readback = global_readback
        self.global_source = global_source
        self.offset_bias_on = offset_bias
        self.global_freeze = None       # eval-only: see set_global_freeze

        if global_source in OFFSET_SOURCES:
            # Same fork as the token path: the shared weights and the RNG state
            # after construction equal those of JiTSpatialMamba (with the same
            # in-context tokens, if any) at the same seed.
            # The offset generators are raw zero Parameters: no random numbers.
            with torch.random.fork_rng(devices=[]):
                for i in range(global_start, depth):
                    block = self.blocks[i]
                    old = block.mixer
                    new = SpatialOffsetSSM(
                        hidden_size, d_conv=d_conv, expand=expand, gate=gate,
                        dilations=sasf_dilations, proj_drop=old.proj_drop.p,
                        in_context_positions=old.in_context_positions)
                    new = new.to(device=old.in_proj.weight.device)
                    new.load_state_dict(old.state_dict(), strict=True)
                    block.mixer = new
            d_inner = int(expand * hidden_size)
            self.offset_proj = nn.ModuleList(
                [CANGenerator(hidden_size, (d_inner,)) for _ in range(global_start, depth)])
            if offset_bias:
                # Raw zero Parameters, registered last: no random numbers, so
                # every other weight, the key order and the RNG state equal
                # the no-bias model's. 1-D: add_weight_decay skips them.
                self.offset_bias = nn.ParameterList(
                    [nn.Parameter(torch.zeros(d_inner)) for _ in range(global_start, depth)])

        if global_len > 0:
            # StructureAwareSSM.__init__ draws random numbers (x_proj, dt init);
            # fork so the RNG after construction equals the prefix model's.
            with torch.random.fork_rng(devices=[]):
                for i in range(global_start, depth):
                    block = self.blocks[i]
                    old = block.mixer
                    new = SpatialGlobalSSM(
                        hidden_size, d_conv=d_conv, expand=expand, gate=gate,
                        dilations=sasf_dilations, proj_drop=old.proj_drop.p,
                        readback=global_readback, emit_tokens=(i < depth - 1))
                    new = new.to(device=old.in_proj.weight.device)
                    missing, unexpected = new.load_state_dict(old.state_dict(), strict=False)
                    assert not unexpected and all(k.startswith("alpha_") for k in missing), \
                        (missing, unexpected)
                    block.mixer = new

    # ── anchor sources (offset / frozen memory) ──────────────────────────────

    def global_mixers(self):
        """The mixers that read an anchor source: blocks global_start .. depth-1
        (empty for the token source at global_len 0)."""
        if self.global_source == "tokens" and self.global_len == 0:
            return []
        return [b.mixer for b in self.blocks[self.global_start:]]

    def _anchor_sources(self, c, t, y, y_emb):
        """(B, n_blocks, d_inner) anchor sources for blocks global_start ..
        depth-1, or None (token source, not frozen: each block uses its own S).
        linear: W_l SiLU(c); linear_class: W_l SiLU(y_emb), no t; + b_l with
        offset_bias."""
        if self.global_freeze is not None:
            return self._frozen_sources(c, t, y)
        if self.global_source == "linear":
            s = torch.stack([g(c) for g in self.offset_proj], dim=1)
        elif self.global_source == "linear_class":
            s = torch.stack([g(y_emb) for g in self.offset_proj], dim=1)
        else:
            return None
        if self.offset_bias_on:
            s = s + torch.stack(list(self.offset_bias)).to(s.dtype)       # (B, nb, d)
        return s

    def forward(self, x, t, y):
        """x: (B, C, H, W) | t: (B,) | y: (B,) -> (B, C, H, W). The token source
        without a freeze is JiTSpatialMamba.forward unchanged."""
        if self.global_source == "tokens" and self.global_freeze is None:
            return super().forward(x, t, y)
        return self._forward_global(x, t, y)

    def _forward_global(self, x, t, y, sources=None):
        """JiTSpatialMamba.forward's loop (class-token insertion / strip for the
        token source or the in-context tokens; no aux tokens or CAN, both
        asserted off) with block i >= global_start given sources[:, i - global_start] in its can slot.
        sources None: _anchor_sources(c, t, y, y_emb)."""
        t_emb = self.t_embedder(t)
        y_emb = self.y_embedder(y)
        c = t_emb + y_emb
        if sources is None:
            sources = self._anchor_sources(c, t, y, y_emb)

        x = self.x_embedder(x)
        x = x + self.pos_embed

        H = W = self.grid_size
        for i, block in enumerate(self.blocks):
            if self.in_context_len > 0 and i == self.in_context_start:
                ctx = torch.stack([y_emb] * self.in_context_len, dim=1)
                x = torch.cat([ctx + self.incontext_pos_embed, x], dim=1)
            src = None
            if sources is not None and i >= self.global_start:
                src = sources[:, i - self.global_start]
            x = block(x, c, H, W, src)

        if self.in_context_len > 0:
            x = x[:, self.in_context_len:, :]
        x = self.final_layer(x, c)
        return self.unpatchify(x)

    @torch.no_grad()
    def capture_sources(self, t, y, chunk=256):
        """S_l(t, y) for every global block, (B, n_blocks, d_inner), through the
        model's OWN forward on a zero image with any freeze off: a pre-hook on
        each global mixer records its anchor source (the token memory S from
        SpatialGlobalSSM.terms; the offset s the linear mixer receives). Only
        meaningful where S_l does not depend on the image (set_global_freeze)."""
        mixers = self.global_mixers()
        assert mixers, "this model has no global blocks"
        saved, self.global_freeze = self.global_freeze, None
        rec = {}

        def make_hook(j):
            def hook(mod, args):
                xm, H, W = args[:3]
                if isinstance(mod, SpatialOffsetSSM):
                    rec[j] = args[3]
                else:
                    rec[j] = mod.terms(xm, H, W)["S"][..., 0]
            return hook

        hooks = [m.register_forward_pre_hook(make_hook(j)) for j, m in enumerate(mixers)]
        out = []
        try:
            dev, dt = self.pos_embed.device, self.pos_embed.dtype
            for s in range(0, len(t), chunk):
                tb, yb = t[s:s + chunk], y[s:s + chunk]
                rec.clear()
                x0 = torch.zeros(len(tb), self.in_channels, self.input_size, self.input_size,
                                 device=dev, dtype=dt)
                self.forward(x0, tb, yb)
                out.append(torch.stack([rec[j] for j in range(len(mixers))], dim=1))
        finally:
            for h in hooks:
                h.remove()
            self.global_freeze = saved
        return torch.cat(out)

    def _global_versions(self):
        """In-place version counters of every parameter (S_l reads nearly all)."""
        return tuple(p._version for p in self.parameters())

    @torch.no_grad()
    def set_global_freeze(self, mode=None, P_mean=None, P_std=None, n_nodes=64):
        """Eval ablation: replace each global block's image anchor source S_l(t, y)
        (alpha_xe * S for the tokens, s_l for the linear source) by an average,
        on the same weights. mode None restores the normal path.

          "all"   S_l := E_t mean_y S_l(t, y), one fixed vector per block
          "class" S_l(t, y) := mean_y' S_l(t, y') at the sample's own t
                  (per distinct t in the batch, cached per t value)
          "time"  S_l(t, y) := E_t' S_l(t', y) for the sample's own y (the
                  null class keeps its own time-average)

        E_t is the training density t = sigmoid(N(P_mean, P_std)) by
        Gauss-Hermite quadrature (logit_normal_nodes, n_nodes); mean_y is over
        the num_classes real classes, null excluded (set_can_freeze's
        conventions). For the token source only the image anchor is frozen;
        the token stream runs unchanged. Requires S_l to be a function of
        (t, y): the linear sources, or the token source in write-only mode.
        The tables are built from the CURRENT weights: call this after an EMA
        swap; a forward on weights changed in place since then raises.

        linear_class: s_l(t, y) = s_l(y), so "time" is the identity and is
        refused (evaluate without a freeze instead), and "class" == "all"
        (both mean_y s_l(y), up to the rounding of the quadrature weights).
        """
        if mode is None:
            self.global_freeze = None
            return
        assert mode in GLOBAL_FREEZE_MODES, "Unknown global freeze mode %r (use %s)" % (
            mode, " | ".join(GLOBAL_FREEZE_MODES))
        assert not (self.global_source == "linear_class" and mode == "time"), (
            "global_source=linear_class: s_l = W_l SiLU(y_emb) does not depend on t, "
            "so the time freeze is the identity; evaluate without --global_freeze")
        if self.global_source == "tokens":
            assert self.global_len > 0, "global_len 0: there is no memory to freeze"
            assert not self.global_readback, (
                "set_global_freeze needs global_readback false: in full mode the "
                "tokens read the image memory G, so S_l depends on the image")
        self.global_freeze = None
        tables = {}
        if mode in ("all", "time"):
            assert P_mean is not None and P_std is not None, \
                "freeze %r averages over t: pass P_mean, P_std" % mode
            dev = self.pos_embed.device
            ts, ws = logit_normal_nodes(P_mean, P_std, n_nodes)
            nc = self.num_classes
            ys = torch.arange(nc + 1, device=dev)                       # incl. null
            acc, dtype = 0.0, None
            for t_i, w_i in zip(ts.tolist(), ws.tolist()):
                S = self.capture_sources(torch.full((nc + 1,), t_i, device=dev), ys)
                dtype = S.dtype
                acc = acc + w_i * S.double()                            # (nc + 1, nb, d)
            tables["S"] = (acc if mode == "time" else acc[:nc].mean(0)).to(dtype)
        self.global_freeze = {"mode": mode, "tables": tables, "n_nodes": int(n_nodes),
                              "class_cache": {}, "versions": self._global_versions()}

    def _frozen_sources(self, c, t, y):
        fz = self.global_freeze
        assert fz["versions"] == self._global_versions(), (
            "global freeze tables were built from other weights (EMA swapped after "
            "set_global_freeze?); call set_global_freeze again")
        if fz["mode"] == "all":
            tab = fz["tables"]["S"]
            return tab.unsqueeze(0).expand(c.shape[0], *tab.shape)
        if fz["mode"] == "time":
            return fz["tables"]["S"][y]
        # "class": the mean over the real classes at each distinct t, cached per
        # t value (the sampler reuses the same t grid in every batch)
        nc = self.num_classes
        ys = torch.arange(nc, device=c.device)
        t_u, inv = torch.unique(t, return_inverse=True)
        rows = []
        for tu in t_u:
            key = float(tu)
            if key not in fz["class_cache"]:
                fz["class_cache"][key] = self.capture_sources(tu.expand(nc), ys).mean(0)
            rows.append(fz["class_cache"][key])
        return torch.stack(rows)[inv]
