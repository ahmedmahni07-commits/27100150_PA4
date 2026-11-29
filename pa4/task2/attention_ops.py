"""Task 2A: three implementations of exact causal attention over (B, H, L, d) tensors."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def dense_causal(q, k, v):
    """A1: explicit L x L scores, causal mask, numerically stable softmax (max subtraction), times V.
    Softmax is computed in the input dtype's accumulation (FP32 internally for FP16 inputs via .float())."""
    d = q.shape[-1]
    L, S = q.shape[-2], k.shape[-2]
    s = (q @ k.transpose(-1, -2)) / math.sqrt(d)
    mask = torch.ones(L, S, dtype=torch.bool, device=q.device).tril(S - L)
    s = s.masked_fill(~mask, float("-inf"))
    m = s.amax(-1, keepdim=True)
    m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))         # all-masked rows -> output 0, no NaN
    p = torch.exp((s - m).float())
    den = p.sum(-1, keepdim=True)
    p = p / den.clamp_min(1e-30)
    return (p.to(v.dtype) @ v)


def tiled_causal(q, k, v, q_tile=128, k_tile=128):
    """A2: exact blockwise attention with online softmax; never materialises the full L x L score matrix.
    Running max m, normaliser l and accumulator o are kept in FP32. K/V tiles strictly above the diagonal
    of a query tile are skipped. Backward (if requested) goes through autograd, which stores per-tile
    intermediates; this is a correctness reference, not a fused FlashAttention kernel."""
    B, H, L, d = q.shape
    S = k.shape[-2]
    off = S - L
    scale = 1.0 / math.sqrt(d)
    outs = []
    for qs in range(0, L, q_tile):
        qe = min(qs + q_tile, L)
        qt = q[:, :, qs:qe].float() * scale
        m = torch.full((B, H, qe - qs, 1), float("-inf"), device=q.device)
        l = torch.zeros((B, H, qe - qs, 1), device=q.device)
        o = torch.zeros((B, H, qe - qs, d), device=q.device)
        qpos = torch.arange(qs, qe, device=q.device)[:, None] + off
        for ks in range(0, min(S, qe + off), k_tile):
            ke = min(ks + k_tile, S)
            s = qt @ k[:, :, ks:ke].float().transpose(-1, -2)
            kpos = torch.arange(ks, ke, device=q.device)[None, :]
            if ke - 1 > qs + off:                                          # tile crosses the diagonal
                s = s.masked_fill(kpos > qpos, float("-inf"))
            m_new = torch.maximum(m, s.amax(-1, keepdim=True))
            m_safe = torch.where(torch.isfinite(m_new), m_new, torch.zeros_like(m_new))
            alpha = torch.exp(m - m_safe)
            p = torch.exp(s - m_safe)
            l = alpha * l + p.sum(-1, keepdim=True)
            o = alpha * o + p @ v[:, :, ks:ke].float()
            m = m_new
        outs.append((o / l.clamp_min(1e-30)).to(q.dtype))
    return torch.cat(outs, dim=2)


def sdpa_causal(q, k, v, backend=None):
    """A3: torch.nn.functional.scaled_dot_product_attention(is_causal=True), optionally forcing a backend."""
    if backend is None:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)
    from torch.nn.attention import SDPBackend, sdpa_kernel
    bk = {"flash": SDPBackend.FLASH_ATTENTION, "efficient": SDPBackend.EFFICIENT_ATTENTION,
          "math": SDPBackend.MATH, "cudnn": getattr(SDPBackend, "CUDNN_ATTENTION", None)}[backend]
    with sdpa_kernel([bk]):
        return F.scaled_dot_product_attention(q, k, v, is_causal=True)


def detect_sdpa_backend(q, k, v):
    """Which backend does the default dispatcher pick? Try each alone; the default is the first (in PyTorch's
    priority order flash > efficient > (cudnn) > math) that runs. Returns (default_guess, {backend: ok/err})."""
    status = {}
    for b in ("flash", "efficient", "cudnn", "math"):
        try:
            sdpa_causal(q, k, v, b)
            status[b] = "ok"
        except Exception as e:  # unsupported on this GPU/dtype/shape
            status[b] = f"unsupported: {type(e).__name__}: {str(e).splitlines()[0][:120]}"
    order = ["flash", "efficient", "cudnn", "math"]
    default = next((b for b in order if status.get(b) == "ok"), None)
    return default, status
