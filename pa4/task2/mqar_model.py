"""Task 2B: small decoder-only Transformers for MQAR with swappable causal attention operators.
2 pre-norm blocks, d_model 128, 4 heads x 32, 4x MLP (GELU), learned token embeddings + sinusoidal positions,
vocab 256. Only the attention operator differs between variants."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

T = 256


def sinusoidal(T, d):
    pos = torch.arange(T)[:, None].float()
    i = torch.arange(0, d, 2).float()
    ang = pos / (10000 ** (i / d))
    pe = torch.zeros(T, d)
    pe[:, 0::2] = torch.sin(ang)
    pe[:, 1::2] = torch.cos(ang)
    return pe


# ------------------------------------------------------------------ masks (True = may attend)
def causal_mask(T, device=None):
    return torch.ones(T, T, dtype=torch.bool, device=device).tril()


def window_mask(T, W=64, device=None):
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    return (j <= i) & (j > i - W)


def dilated_mask(T, n_pos=64, stride=4, device=None):
    """Offsets {0, 4, ..., 252} back from the query (64 positions), causal."""
    i = torch.arange(T, device=device)[:, None]
    j = torch.arange(T, device=device)[None, :]
    off = i - j
    return (off >= 0) & (off % stride == 0) & (off < n_pos * stride)


def global_prefix_mask(T, W=64, G=32, device=None):
    """B3 intervention mask: local window W plus Longformer-style global access to the first G positions."""
    j = torch.arange(T, device=device)[None, :]
    i = torch.arange(T, device=device)[:, None]
    return window_mask(T, W, device) | ((j < G) & (j <= i))


def head_masks(kind, T, device=None, W=64, G=32):
    """(H, T, T) boolean masks for the 4 heads."""
    if kind == "dense":
        m = [causal_mask(T, device)] * 4
    elif kind == "window":
        m = [window_mask(T, W, device)] * 4
    elif kind == "dilated":
        m = [window_mask(T, W, device)] * 2 + [dilated_mask(T, 64, 4, device)] * 2
    elif kind == "localglobal":
        m = [global_prefix_mask(T, W, G, device)] * 4
    else:
        raise ValueError(kind)
    return torch.stack(m)


class SoftmaxAttention(nn.Module):
    def __init__(self, d=128, H=4, kind="dense", W=64, G=32):
        super().__init__()
        self.H, self.dh, self.kind, self.W, self.G = H, d // H, kind, W, G
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.test_mask_override = None          # e.g. "window" to impose W=64 on a dense model at test time

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        kind = self.test_mask_override or self.kind
        mask = head_masks(kind, T, x.device, self.W, self.G)[None]          # explicit dense boolean mask
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.out(o.transpose(1, 2).reshape(B, T, D))


class LinearAttention(nn.Module):
    """Causal ELU+1 linear attention (Katharopoulos et al. 2020). Training/eval use a cumulative-sum
    implementation that materialises the (T, dh, dh) prefix states (reported); `recurrent_step` gives the
    O(1)-state decoding form used to verify equivalence."""

    def __init__(self, d=128, H=4, eps=1e-6):
        super().__init__()
        self.H, self.dh, self.eps = H, d // H, eps
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)

    @staticmethod
    def phi(x):
        return F.elu(x) + 1

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        q, k = self.phi(q.float()), self.phi(k.float())
        S = torch.cumsum(k[..., :, None] * v.float()[..., None, :], dim=2)            # B,H,T,dh,dh
        z = torch.cumsum(k, dim=2)                                                     # B,H,T,dh
        num = torch.einsum("bhtd,bhtde->bhte", q, S)
        den = (q * z).sum(-1, keepdim=True) + self.eps
        o = (num / den).to(x.dtype)
        return self.out(o.transpose(1, 2).reshape(B, T, D))

    @torch.no_grad()
    def recurrent(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.H, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = self.phi(q.float()), self.phi(k.float()), v.float()
        S = torch.zeros(B, self.H, self.dh, self.dh, device=x.device)
        z = torch.zeros(B, self.H, self.dh, device=x.device)
        outs = []
        for t in range(T):
            S = S + k[:, :, t, :, None] * v[:, :, t, None, :]
            z = z + k[:, :, t]
            outs.append(torch.einsum("bhd,bhde->bhe", q[:, :, t], S) / ((q[:, :, t] * z).sum(-1, keepdim=True) + self.eps))
        o = torch.stack(outs, 2)
        return self.out(o.transpose(1, 2).reshape(B, T, D))


class Block(nn.Module):
    def __init__(self, d, attn):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = attn
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class MQARModel(nn.Module):
    def __init__(self, kind="dense", vocab=256, d=128, H=4, n_layers=2, T=T, W=64, G=32):
        super().__init__()
        self.kind = kind
        self.emb = nn.Embedding(vocab, d)
        self.register_buffer("pe", sinusoidal(4 * 8192, d), persistent=False)
        mk = (lambda: LinearAttention(d, H)) if kind == "linear" else (lambda: SoftmaxAttention(d, H, kind, W, G))
        self.blocks = nn.ModuleList([Block(d, mk()) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab)

    def set_test_mask(self, kind):
        for b in self.blocks:
            if isinstance(b.attn, SoftmaxAttention):
                b.attn.test_mask_override = kind

    def forward(self, tokens):
        x = self.emb(tokens) + self.pe[: tokens.shape[1]][None]
        for b in self.blocks:
            x = b(x)
        return self.head(self.ln_f(x))


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def theoretical_costs(kind, T=256, H=4, dh=32, W=64, G=32, n_layers=2, bytes_per=2):
    """Attended (query, key) pairs per layer (summed over heads) and persistent decode state per layer."""
    i = torch.arange(T)
    if kind == "linear":
        return dict(pairs_per_layer=None, candidate_positions_per_query_max=None,
                    state_elems_per_layer=H * (dh * dh + dh), state_bytes_per_layer=H * (dh * dh + dh) * bytes_per,
                    note="fixed state S (dh x dh) + z (dh) per head; independent of T")
    m = head_masks(kind, T)
    pairs = int(m.sum())
    per_q = m.sum(-1).float()
    # persistent KV needed for decoding: positions any head may still access from a future query
    if kind == "dense":
        kv_pos = T
    elif kind == "window":
        kv_pos = W
    elif kind == "dilated":
        kv_pos = 64 * 4                                   # dilated heads reach back 252 positions
    elif kind == "localglobal":
        kv_pos = W + G
    return dict(pairs_per_layer=pairs, mean_candidates_per_query=float(per_q.mean()),
                candidate_positions_per_query_max=int(per_q.max()),
                kv_positions_retained_at_decode=kv_pos,
                state_bytes_per_layer=kv_pos * 2 * H * dh * bytes_per,
                note="KV state = retained positions x (K+V) x H x dh")
