"""Task 2C: KV-cache editing, byte accounting, eviction policies, INT-b KV quantization layouts, hybrid.

Conventions (fixed for every method):
  * group size 64 elements; per group an FP16 scale and an FP16 offset (= group minimum), i.e. 4 metadata
    bytes; no integer zero-point is stored (asymmetric min/max quantization, offset kept in FP16);
    codes q = clamp(round((x - min) / scale), 0, 2^b - 1) with round-half-to-even; x_hat = q * scale + min;
    scale = max((max - min) / (2^b - 1), 1e-8), the FP16-rounded scale/offset are used for reconstruction.
  * channel-wise K: for every (layer, KV head, channel) a group spans 64 consecutive *tokens*;
    token-wise K/V: for every (layer, KV head, token) a group spans 64 consecutive *channels* (dh=128 -> 2 groups).
  * only complete 64-token blocks are quantized (both layouts); the trailing L mod 64 tokens stay FP16, and new
    tokens stay FP16 until they complete a 64-token block, which is then quantized.
  * position indices of retained/high-precision tokens are int16 (2 bytes each), one shared list for all layers
    and heads (retention is shared across heads/layers).
Quantized caches are de-quantized to FP16 inside the DynamicCache and attended with the ordinary SDPA path,
so allocated GPU memory is NOT reduced; packed bytes are computed and separately verified by real bit packing."""
from __future__ import annotations

import math

import numpy as np
import torch

GROUP = 64
IDX_BYTES = 2


# ------------------------------------------------------------------ cache helpers (transformers 4.57 DynamicCache)
def cache_kv(cache):
    if hasattr(cache, "layers"):
        return [l.keys for l in cache.layers], [l.values for l in cache.layers]
    return list(cache.key_cache), list(cache.value_cache)


def build_cache(keys, values):
    from transformers import DynamicCache
    c = DynamicCache()
    for i, (k, v) in enumerate(zip(keys, values)):
        c.update(k, v, i)
    return c


def clone_cache(cache):
    K, V = cache_kv(cache)
    return build_cache([k.clone() for k in K], [v.clone() for v in V])


def select_positions(cache, idx):
    """Physical cache containing only positions idx (sorted; keys keep their original RoPE rotation)."""
    K, V = cache_kv(cache)
    idx = torch.as_tensor(idx, device=K[0].device)
    return build_cache([k.index_select(2, idx).contiguous() for k in K], [v.index_select(2, idx).contiguous() for v in V])


# ------------------------------------------------------------------ byte accounting
def shape_info(cfg):
    nl = cfg.num_hidden_layers
    hkv = cfg.num_key_value_heads
    dh = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
    return nl, hkv, dh


def M16(L, nl, hkv, dh):
    return 4 * nl * hkv * dh * L


def Mb(L, b, nl, hkv, dh):
    """Formula from the handout: 2 nl Hkv dh [ floor(L/64) (64 b/8 + 4) + 2 (L mod 64) ]."""
    return 2 * nl * hkv * dh * ((L // GROUP) * (GROUP * b // 8 + 4) + 2 * (L % GROUP))


def eviction_keep(L, budget, nl, hkv, dh):
    """Largest n with n FP16 positions + n int16 indices <= budget."""
    per = 4 * nl * hkv * dh + IDX_BYTES
    return min(L, budget // per)


def hybrid_bytes(L, n_hi, nl, hkv, dh, b_low=2):
    m = L - n_hi
    mq = (m // GROUP) * GROUP
    r = m - mq
    return 4 * nl * hkv * dh * (n_hi + r) + Mb(mq, b_low, nl, hkv, dh) + IDX_BYTES * n_hi


def hybrid_n_hi(L, budget, nl, hkv, dh, n_min, b_low=2):
    best = None
    for n in range(n_min, L + 1):
        if hybrid_bytes(L, n, nl, hkv, dh, b_low) <= budget:
            best = n
    return best


# ------------------------------------------------------------------ quantization
def _quant_lastdim(x, bits):
    """Groups along the last dim (size must be a multiple of 64). Returns codes, scale, offset (FP16)."""
    shp = x.shape
    g = x.float().reshape(*shp[:-1], shp[-1] // GROUP, GROUP)
    mn, mx = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    qmax = 2 ** bits - 1
    scale = ((mx - mn) / qmax).clamp_min(1e-8).half()
    off = mn.half()
    q = torch.clamp(torch.round((g - off.float()) / scale.float()), 0, qmax).to(torch.uint8)
    return q, scale, off


def _dequant_lastdim(q, scale, off, shape, dtype=torch.float16):
    return (q.float() * scale.float() + off.float()).reshape(shape).to(dtype)


def quantize_block(x, bits, layout):
    """x: (B, H, T, dh) with T a multiple of 64 (only complete blocks). layout 'token' groups along dh,
    'channel' groups along T per channel. Returns (dequantized FP16 tensor, packed dict)."""
    if layout == "token":
        q, s, o = _quant_lastdim(x, bits)
        xh = _dequant_lastdim(q, s, o, x.shape, x.dtype)
    else:
        xt = x.transpose(-1, -2).contiguous()                      # B,H,dh,T  -> groups of 64 tokens
        q, s, o = _quant_lastdim(xt, bits)
        xh = _dequant_lastdim(q, s, o, xt.shape, x.dtype).transpose(-1, -2)
    return xh, dict(q=q, scale=s, off=o, bits=bits, layout=layout, shape=tuple(x.shape))


def pack_bits(q, bits):
    """Real bit packing of uint8 codes into bytes (8/bits codes per byte), on GPU."""
    q = q.reshape(-1)
    per = 8 // bits
    pad = (-q.numel()) % per
    if pad:
        q = torch.cat([q, q.new_zeros(pad)])
    q = q.view(-1, per).to(torch.int32)
    shifts = (torch.arange(per, device=q.device, dtype=torch.int32) * bits)
    return (q << shifts).sum(-1).to(torch.uint8)


def unpack_bits(p, bits, n):
    per = 8 // bits
    shifts = (torch.arange(per, device=p.device, dtype=torch.int32) * bits)
    q = (p.to(torch.int32)[:, None] >> shifts) & (2 ** bits - 1)
    return q.reshape(-1)[:n].to(torch.uint8)


def serialize(packed):
    """Serialized byte size of one quantized block: packed payload + FP16 scales + FP16 offsets."""
    payload = pack_bits(packed["q"], packed["bits"])
    return payload, payload.numel() + 2 * packed["scale"].numel() + 2 * packed["off"].numel()


def quantize_cache_tensor(x, bits, layout, start=0, end=None):
    """Quantize complete 64-token blocks of x[:, :, start:end] in place (fake-quant). Returns serialized bytes."""
    end = x.shape[2] if end is None else end
    n = ((end - start) // GROUP) * GROUP
    if n == 0:
        return 0
    seg = x[:, :, start:start + n]
    xh, pk = quantize_block(seg, bits, layout)
    x[:, :, start:start + n] = xh
    _, nbytes = serialize(pk)
    return nbytes


class QuantState:
    """Tracks the FP16 tail of a quantized cache so new tokens are quantized once a 64-token block completes."""

    def __init__(self, cache, bits, k_layout, v_layout="token"):
        self.cache, self.bits, self.kl, self.vl = cache, bits, k_layout, v_layout
        K, _ = cache_kv(cache)
        self.qend = 0                                   # tokens [0, qend) are quantized
        self.bytes_quant = 0
        self.flush()

    def flush(self):
        K, V = cache_kv(self.cache)
        L = K[0].shape[2]
        while L - self.qend >= GROUP:
            for k, v in zip(K, V):
                self.bytes_quant += quantize_cache_tensor(k, self.bits, self.kl, self.qend, self.qend + GROUP)
                self.bytes_quant += quantize_cache_tensor(v, self.bits, self.vl, self.qend, self.qend + GROUP)
            self.qend += GROUP

    def total_bytes(self):
        K, V = cache_kv(self.cache)
        L = K[0].shape[2]
        tail = L - self.qend
        return self.bytes_quant + sum(2 * (k[:, :, self.qend:].numel() + v[:, :, self.qend:].numel()) for k, v in zip(K, V))


def hybrid_cache(cache, hi_idx, bits=2):
    """Keep all positions; positions in hi_idx stay FP16; the others (in sequence order) are quantized
    channel-wise-K / token-wise-V INT-bits in complete 64-token groups over the low-precision subsequence;
    the incomplete residual (last m mod 64 low positions) stays FP16. Returns new cache + measured bytes."""
    K, V = cache_kv(cache)
    L = K[0].shape[2]
    dev = K[0].device
    hi = torch.zeros(L, dtype=torch.bool, device=dev)
    hi[torch.as_tensor(hi_idx, device=dev)] = True
    lo_idx = torch.nonzero(~hi).flatten()
    mq = (lo_idx.numel() // GROUP) * GROUP
    qidx = lo_idx[:mq]
    nk, nv, nbytes = [], [], 0
    for k, v in zip(K, V):
        k2, v2 = k.clone(), v.clone()
        if mq:
            kh, pk = quantize_block(k[:, :, qidx], bits, "channel")
            vh, pv = quantize_block(v[:, :, qidx], bits, "token")
            k2[:, :, qidx] = kh
            v2[:, :, qidx] = vh
            nbytes += serialize(pk)[1] + serialize(pv)[1]
        nk.append(k2)
        nv.append(v2)
    n_fp16 = L - mq
    nbytes += sum(2 * 2 * k.shape[0] * k.shape[1] * k.shape[3] * n_fp16 for k in K)
    nbytes += IDX_BYTES * int(hi.sum())
    return build_cache(nk, nv), nbytes, dict(n_hi=int(hi.sum()), n_low_quant=int(mq), n_low_fp16_residual=int(lo_idx.numel() - mq))


def kv_recon_error(cache_ref, cache_new, positions=None):
    K0, V0 = cache_kv(cache_ref)
    K1, V1 = cache_kv(cache_new)
    ek = sum(float(((a.float() - b.float()) ** 2).sum()) for a, b in zip(K0, K1)) / sum(float((a.float() ** 2).sum()) for a in K0)
    ev = sum(float(((a.float() - b.float()) ** 2).sum()) for a, b in zip(V0, V1)) / sum(float((a.float() ** 2).sum()) for a in V0)
    return dict(K_rel_mse=ek, V_rel_mse=ev)


# ------------------------------------------------------------------ question-aware importance
class QuestionScorer:
    """Forward pre-hooks on every self-attention module capture the suffix hidden states, recompute the query
    projection + RoPE exactly as the module does, and score the *existing* cached (rotary-positioned) context
    keys with masked FP32 softmax attention over the L context positions. Scores are summed over suffix
    tokens, query heads and layers -> one global ranking shared by all heads/layers. The SDPA generation path
    itself is unchanged (no eager attention)."""

    def __init__(self, model, L_ctx):
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        self.rope = apply_rotary_pos_emb
        self.L = L_ctx
        self.score = None
        self.handles = []
        self.cache = None
        for i, layer in enumerate(model.model.layers):
            self.handles.append(layer.self_attn.register_forward_pre_hook(self._hook(i, layer.self_attn), with_kwargs=True))

    def _hook(self, i, attn):
        def f(mod, args, kwargs):
            h = kwargs.get("hidden_states", args[0] if args else None)
            cos, sin = kwargs["position_embeddings"]
            pkv = kwargs.get("past_key_values", kwargs.get("past_key_value"))
            B, T, _ = h.shape
            hd = attn.head_dim
            q = attn.q_proj(h).view(B, T, -1, hd).transpose(1, 2)
            q, _ = self.rope(q, q, cos, sin)
            K = cache_kv(pkv)[0][i][:, :, : self.L]
            rep = q.shape[1] // K.shape[1]
            Kr = K.repeat_interleave(rep, dim=1).float()
            s = (q.float() @ Kr.transpose(-1, -2)) * attn.scaling        # B, Hq, T, L  (all context keys precede)
            p = torch.softmax(s, dim=-1)
            tot = p.sum(dim=(0, 1, 2))
            self.score = tot if self.score is None else self.score + tot
        return f

    def remove(self):
        for h in self.handles:
            h.remove()
