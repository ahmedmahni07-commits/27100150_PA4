"""Q1 uniform group-wise asymmetric weight-only PTQ, Q2 AWQ-style activation-aware scaling, Q3 mixed precision.

Fixed quantizer convention (identical for Q1/Q2/Q3):
  * groups of 128 consecutive input columns within each output row (rows padded with zeros to a multiple of
    128 columns if needed; Qwen2.5-1.5B dims 1536/8960 need no padding)
  * scale s = (max - min) / (2^b - 1) per group, stored as FP16 (the FP16-rounded scale is used for quantizing);
    s is clamped to >= 1e-8
  * integer zero-point z = clamp(round(-min / s), 0, 2^b - 1), stored as uint8
  * q = clamp(round(w / s) + z, 0, 2^b - 1) with round-half-to-even (torch.round); w_hat = s * (q - z)
  * packing: per row, codes are bit-packed LSB-first into ceil(cols*b/8) bytes (see pack_codes)
Numerical evaluation uses reconstructed (fake-quantized) FP16 weights with ordinary dense FP16 matmuls."""
from __future__ import annotations

import math

import numpy as np
import torch

from pa4.common import log
from pa4.task1.calib import rel_out_err
from pa4.task1.evaluate import eligible_linears, quant_bytes_matrix

GROUP = 128
ALLOWED_BITS = (2, 3, 4, 8)
# AWQ scaling groups: which projections share one input-channel scale and where the inverse is folded
SCALE_GROUPS = dict(qkv=("q_proj", "k_proj", "v_proj"), o=("o_proj",), gateup=("gate_proj", "up_proj"),
                    down=("down_proj",))
GROUP_INPUT = dict(qkv="attn_in", o="o_in", gateup="mlp_in", down="down_in")
DEFAULT_GRID = tuple(round(a, 2) for a in np.linspace(0, 1, 11))


def quant_codes(W, bits, group=GROUP):
    rows, cols = W.shape
    cols_p = math.ceil(cols / group) * group
    Wf = W.float()
    if cols_p != cols:
        Wf = torch.nn.functional.pad(Wf, (0, cols_p - cols))
    g = Wf.reshape(rows, cols_p // group, group)
    wmin, wmax = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    s = ((wmax - wmin) / qmax).clamp_min(1e-8).half().float()
    z = torch.clamp(torch.round(-wmin / s), 0, qmax)
    q = torch.clamp(torch.round(g / s) + z, 0, qmax)
    return q, s, z, cols


def dequant(q, s, z, cols):
    rows = q.shape[0]
    return (s * (q - z)).reshape(rows, -1)[:, :cols]


def fake_quant(W, bits, group=GROUP):
    q, s, z, cols = quant_codes(W, bits, group)
    return dequant(q, s, z, cols).to(W.dtype)


def pack_codes(q, bits):
    """Bit-pack integer codes (rows, ngroups, group) row-wise, LSB first. Returns uint8 array (rows, nbytes)."""
    qq = q.reshape(q.shape[0], -1).to(torch.uint8).cpu().numpy()
    bitsarr = ((qq[..., None] >> np.arange(bits, dtype=np.uint8)) & 1).astype(np.uint8)   # rows, cols, bits
    return np.packbits(bitsarr.reshape(qq.shape[0], -1), axis=1, bitorder="little")


def unpack_codes(packed, bits, cols):
    b = np.unpackbits(packed, axis=1, bitorder="little")[:, :cols * bits].reshape(packed.shape[0], cols, bits)
    return (b * (1 << np.arange(bits))).sum(-1)


def verify_packing(W, bits, group=GROUP):
    """Pack one matrix for real and check bytes == formula and that unpack(pack(q)) == q."""
    q, s, z, cols = quant_codes(W, bits, group)
    packed = pack_codes(q, bits)
    rec = unpack_codes(packed, bits, q.shape[1] * q.shape[2])
    ok = bool((torch.from_numpy(rec).to(q.device).reshape(q.shape) == q.long()).all())
    real = packed.nbytes + s.numel() * 2 + z.numel() * 1
    return dict(bits=bits, shape=list(W.shape), packed_bytes=int(real),
                formula_bytes=quant_bytes_matrix(W.shape[0], W.shape[1], bits, group), roundtrip_ok=ok)


# ------------------------------------------------------------------ Q1
@torch.no_grad()
def apply_uniform(model, bits_map, stats=None):
    recs = []
    for name, lin in eligible_linears(model):
        W = lin.weight.data
        Wq = fake_quant(W, bits_map[name])
        rec = dict(unit=name, bits=bits_map[name])
        if stats is not None:
            from pa4.task1.prune import INPUT_OF
            X = stats[int(name.split(".")[1])][INPUT_OF[name.split(".")[-1]]]["X"].to(W.device)
            rec["calib_rel_out_err"] = rel_out_err(W, Wq, X)
        lin.weight.data.copy_(Wq)
        recs.append(rec)
    return recs


# ------------------------------------------------------------------ Q2 AWQ-style scale search
def _awq_scale(mean_abs, alpha):
    s = mean_abs.float().clamp_min(1e-4) ** alpha
    s = s / (s.max() * s.min()).sqrt()
    return s


@torch.no_grad()
def awq_search(model, stats, bits_list=ALLOWED_BITS, grid=DEFAULT_GRID, err_tokens=None):
    """For every block, scaling group and bit width, grid-search alpha in s = mean|x|^alpha (normalised) to
    minimise the relative output error ||Q(W diag(s)) diag(s)^-1 X^T - W X^T||^2 / ||W X^T||^2 of the group's
    concatenated projections on calibration activations. alpha = 0 is plain Q1 (s = 1).
    Returns {block: {group: {bits: dict(alpha, err, err_q1, s)}}}."""
    res = {}
    for i, layer in enumerate(model.model.layers):
        res[i] = {}
        for gname, projs in SCALE_GROUPS.items():
            st = stats[i][GROUP_INPUT[gname]]
            mods = [getattr(layer.self_attn if p in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp, p)
                    for p in projs]
            W = torch.cat([m.weight.data for m in mods]).float()
            dev = W.device
            X = (st["X"][:err_tokens] if err_tokens else st["X"]).to(dev).float()
            Y = X @ W.T
            denom = (Y ** 2).sum()
            res[i][gname] = {}
            for b in bits_list:
                best = None
                for a in grid:
                    s = _awq_scale(st["mean_abs"].to(dev), a)
                    Wq = fake_quant((W * s[None, :]).half(), b).float() / s[None, :]
                    err = float((((X @ Wq.T) - Y) ** 2).sum() / denom)
                    if a == 0:
                        err_q1 = err
                    if best is None or err < best["err"]:
                        best = dict(alpha=float(a), err=err, s=s.half().cpu())
                best["err_q1"] = err_q1
                res[i][gname][b] = best
        if i % 7 == 0:
            log(f"  AWQ search block {i}: " + ", ".join(f"{g}@4b a={res[i][g][4]['alpha']}" for g in SCALE_GROUPS
                                                         if 4 in res[i][g]))
    return res


@torch.no_grad()
def apply_awq_scales(model, search, group_bits):
    """Apply the searched scales (full precision, no rounding). group_bits[(block, group)] = bits whose
    searched scale is used. Inverse scales are folded: qkv -> input_layernorm, gate/up ->
    post_attention_layernorm, down -> up_proj output rows. o_proj (GQA: v_proj outputs are shared by several
    query heads, so the fold into v_proj is not valid in general) gets an explicit FP16 input-scale vector
    (counted in storage). Returns number of extra FP16 elements serialized."""
    extra = 0
    for i, layer in enumerate(model.model.layers):
        for gname in SCALE_GROUPS:
            b = group_bits[(i, gname)]
            s = search[i][gname][b]["s"].to(layer.mlp.up_proj.weight.device).float()
            if gname == "qkv":
                for p in ("q_proj", "k_proj", "v_proj"):
                    m = getattr(layer.self_attn, p)
                    m.weight.data = (m.weight.data.float() * s[None, :]).to(m.weight.dtype)
                ln = layer.input_layernorm
                ln.weight.data = (ln.weight.data.float() / s).to(ln.weight.dtype)
            elif gname == "gateup":
                for p in ("gate_proj", "up_proj"):
                    m = getattr(layer.mlp, p)
                    m.weight.data = (m.weight.data.float() * s[None, :]).to(m.weight.dtype)
                ln = layer.post_attention_layernorm
                ln.weight.data = (ln.weight.data.float() / s).to(ln.weight.dtype)
            elif gname == "down":
                d, u = layer.mlp.down_proj, layer.mlp.up_proj
                d.weight.data = (d.weight.data.float() * s[None, :]).to(d.weight.dtype)
                u.weight.data = (u.weight.data.float() / s[:, None]).to(u.weight.dtype)
            elif gname == "o":
                o = layer.self_attn.o_proj
                o.weight.data = (o.weight.data.float() * s[None, :]).to(o.weight.dtype)
                o._awq_in_scale = s.to(o.weight.dtype)
                o.register_forward_pre_hook(lambda mod, args: (args[0] / mod._awq_in_scale,) + tuple(args[1:]))
                extra += s.numel()
    return extra


def group_of(proj):
    for g, ps in SCALE_GROUPS.items():
        if proj in ps:
            return g


def bits_map_from_groups(model, group_bits):
    return {name: group_bits[(int(name.split(".")[1]), group_of(name.split(".")[-1]))]
            for name, _ in eligible_linears(model)}


# ------------------------------------------------------------------ Q3 allocation
def group_bytes(model, bits):
    """Packed bytes of every (block, group) unit at each bit width."""
    out = {}
    for i, layer in enumerate(model.model.layers):
        for g, ps in SCALE_GROUPS.items():
            mods = [getattr(layer.self_attn if p in ("q_proj", "k_proj", "v_proj", "o_proj") else layer.mlp, p)
                    for p in ps]
            out[(i, g)] = {b: sum(quant_bytes_matrix(m.weight.shape[0], m.weight.shape[1], b) for m in mods)
                           for b in bits}
    return out


def allocate_bits(search, gbytes, budget, objective="rel", bits=ALLOWED_BITS, numel=None):
    """Greedy constrained allocation: start every unit at the lowest bit width, then repeatedly upgrade the
    unit/next-bit step with the largest decrease of the objective per extra packed byte, while the total
    eligible packed bytes stay <= budget. objective 'rel' sums the units' relative output errors; 'weighted'
    multiplies each unit's relative error by its parameter share (larger matrices weigh more)."""
    units = list(gbytes)
    w = {u: 1.0 for u in units}
    if objective == "weighted":
        tot = sum(numel.values())
        w = {u: len(units) * numel[u] / tot for u in units}
    cur = {u: bits[0] for u in units}
    used = sum(gbytes[u][cur[u]] for u in units)
    if used > budget:
        raise RuntimeError("budget below all-2-bit allocation")
    while True:
        best = None
        for u in units:
            j = bits.index(cur[u])
            if j + 1 >= len(bits):
                continue
            nb = bits[j + 1]
            dB = gbytes[u][nb] - gbytes[u][cur[u]]
            if used + dB > budget:
                continue
            gain = w[u] * (search[u[0]][u[1]][cur[u]]["err"] - search[u[0]][u[1]][nb]["err"])
            r = gain / dB
            if best is None or r > best[0]:
                best = (r, u, nb, dB)
        if best is None:
            break
        _, u, nb, dB = best
        cur[u] = nb
        used += dB
    return cur, used
