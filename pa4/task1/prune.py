"""P1 magnitude, P2 Wanda, P3 nonuniform Wanda, and the 2:4 diagnostic. All pruning is per output row on
eligible projections only. Scores come from a single FP calibration statistics pass (see stats_pass)."""
from __future__ import annotations

import math

import numpy as np
import torch

from pa4.common import device, log
from pa4.task1.calib import rel_out_err
from pa4.task1.evaluate import eligible_linears

# which captured input feeds which projection (q/k/v share the attention input, gate/up share the MLP input)
INPUT_OF = dict(q_proj="attn_in", k_proj="attn_in", v_proj="attn_in", o_proj="o_in",
                gate_proj="mlp_in", up_proj="mlp_in", down_proj="down_in")


def score(W, kind, col_norm=None):
    if kind == "magnitude":
        return W.abs().float()
    if kind == "wanda":
        return W.abs().float() * col_norm.float()[None, :]
    raise ValueError(kind)


def mask_rows(S, k_row):
    """Boolean keep-mask zeroing the k_row[r] lowest-scoring entries of each row r (ties broken by index)."""
    rows, cols = S.shape
    k_row = torch.as_tensor(k_row, device=S.device).reshape(-1)
    if k_row.numel() == 1:
        k_row = k_row.expand(rows)
    order = torch.argsort(S, dim=1, stable=True)                         # ascending
    prune_sorted = torch.arange(cols, device=S.device)[None, :] < k_row[:, None]
    prune = torch.zeros_like(prune_sorted)
    prune.scatter_(1, order, prune_sorted)
    return ~prune


def mask_2of4(S):
    """Keep the 2 highest-scoring weights in every group of 4 contiguous input channels."""
    rows, cols = S.shape
    assert cols % 4 == 0
    g = S.reshape(rows, cols // 4, 4)
    top = g.topk(2, dim=-1).indices
    keep = torch.zeros_like(g, dtype=torch.bool).scatter_(-1, top, True)
    return keep.reshape(rows, cols)


def uniform_row_counts(rows, cols, s):
    return torch.full((rows,), int(round(s * cols)), dtype=torch.long)


def distribute(z, rows, cols):
    """Integer per-row prune counts summing exactly to z (first z % rows rows get one extra)."""
    base, rem = divmod(int(z), rows)
    k = torch.full((rows,), base, dtype=torch.long)
    k[:rem] += 1
    assert int(k.max()) <= cols
    return k


@torch.no_grad()
def apply_pruning(model, stats, kind, alloc=None, s=None, two_four=False, err_tokens=None):
    """Prune eligible projections in place.
    alloc: dict unit -> exact number of zeros (P3); else uniform sparsity s per row (P1/P2).
    Returns per-projection records (nnz, sparsity, calibration relative output error)."""
    recs = []
    for name, lin in eligible_linears(model):
        i = int(name.split(".")[1])
        short = name.split(".")[-1]
        st = stats[i][INPUT_OF[short]]
        W = lin.weight.data
        S = score(W, kind, st["col_norm"].to(W.device))
        rows, cols = W.shape
        if two_four:
            keep = mask_2of4(S)
        elif alloc is not None:
            keep = mask_rows(S, distribute(alloc[name], rows, cols).to(W.device))
        else:
            keep = mask_rows(S, uniform_row_counts(rows, cols, s).to(W.device))
        W_hat = W * keep
        X = st["X"][:err_tokens].to(W.device) if err_tokens else st["X"].to(W.device)
        err = rel_out_err(W, W_hat, X)
        lin.weight.data.copy_(W_hat)
        nnz = int(keep.sum())
        recs.append(dict(unit=name, numel=W.numel(), nnz=nnz, sparsity=1 - nnz / W.numel(), calib_rel_out_err=err))
    return recs


# ------------------------------------------------------------------ P3 sensitivity + allocation
@torch.no_grad()
def pruning_sensitivity(model, stats, s_probe=(0.5, 0.75), owl_M=5.0):
    """Per-projection probes (FP inputs, isolated removal):
    - owl: fraction of Wanda scores > M * mean score of that projection (outlier ratio, Yin et al. 2024)
    - err@s: relative output error when that projection alone is Wanda-pruned at sparsity s"""
    out = []
    for name, lin in eligible_linears(model):
        i = int(name.split(".")[1])
        short = name.split(".")[-1]
        st = stats[i][INPUT_OF[short]]
        W = lin.weight.data
        S = score(W, "wanda", st["col_norm"].to(W.device))
        rec = dict(unit=name, block=i, proj=short, numel=W.numel(),
                   owl=float((S > owl_M * S.mean()).float().mean()))
        X = st["X"].to(W.device)
        for sp in s_probe:
            keep = mask_rows(S, uniform_row_counts(*W.shape, sp).to(W.device))
            rec[f"err@{sp}"] = rel_out_err(W, W * keep, X)
        out.append(rec)
    return out


def _normalize(v):
    v = np.asarray(v, float)
    if v.max() - v.min() < 1e-12:
        return np.zeros_like(v)
    return 2 * (v - v.min()) / (v.max() - v.min()) - 1          # [-1, 1]


def allocate_sparsity(sens, target, measure="owl", lam=0.08, unit="projection", lo=0.10, hi=0.85,
                      exact_zeros=None):
    """Allocation rule: s_u = clip(target - lam * norm(sigma_u) + delta, lo, hi), where sigma_u is the
    sensitivity (higher = more sensitive -> lower sparsity), norm() maps to [-1, 1] (min-max), and delta is
    found by bisection so the parameter-weighted mean sparsity equals target. With unit='block' every
    projection in a block shares the block's numel-weighted sensitivity. Integer zeros are then assigned
    with largest-remainder rounding so the total equals exact_zeros (the P1/P2 count) exactly."""
    numel = np.array([r["numel"] for r in sens], float)
    if measure == "owl":
        sig = np.array([r["owl"] for r in sens])
    elif measure.startswith("err"):
        key = f"err@{target}" if f"err@{target}" in sens[0] else [k for k in sens[0] if k.startswith("err@")][0]
        sig = np.log(np.array([r[key] for r in sens]) + 1e-12)
    else:
        raise ValueError(measure)
    if unit == "block":
        blocks = np.array([r["block"] for r in sens])
        bs = {b: np.average(sig[blocks == b], weights=numel[blocks == b]) for b in np.unique(blocks)}
        sig = np.array([bs[b] for b in blocks])
    base = target - lam * _normalize(sig)
    f = lambda d: np.average(np.clip(base + d, lo, hi), weights=numel) - target
    a, b = -1.0, 1.0
    for _ in range(100):
        m = (a + b) / 2
        a, b = (m, b) if f(m) < 0 else (a, m)
    s_u = np.clip(base + (a + b) / 2, lo, hi)
    Z = int(exact_zeros if exact_zeros is not None else round(target * numel.sum()))
    raw = s_u * numel
    z = np.floor(raw).astype(np.int64)
    rem = Z - int(z.sum())
    order = np.argsort(-(raw - z))
    # largest remainder (respecting hi bound) until exact
    j = 0
    while rem != 0:
        u = order[j % len(order)]
        step = 1 if rem > 0 else -1
        if lo * numel[u] <= z[u] + step <= hi * numel[u]:
            z[u] += step
            rem -= step
        j += 1
        if j > 10 * len(order) + abs(rem) * 10:
            raise RuntimeError("could not meet exact zero budget")
    alloc = {r["unit"]: int(zz) for r, zz in zip(sens, z)}
    return alloc, dict(measure=measure, lam=lam, unit=unit, lo=lo, hi=hi, target=target, total_zeros=int(z.sum()),
                       requested_zeros=Z, sparsity_per_unit={r["unit"]: float(zz / n) for r, zz, n in zip(sens, z, numel)})


def uniform_zero_count(model, s):
    return int(sum(lin.weight.shape[0] * int(round(s * lin.weight.shape[1])) for _, lin in eligible_linears(model)))
