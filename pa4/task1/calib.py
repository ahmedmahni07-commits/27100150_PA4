"""Blockwise calibration runner. Calibration inputs are propagated block by block (as in Wanda/AWQ/GPTQ
reference code); hooks on each eligible projection collect input statistics before the block is compressed.
`propagate='compressed'` feeds the compressed block's output to the next block (sequential), 'fp' keeps the
unchanged model's activations."""
from __future__ import annotations

import torch

from pa4.common import DATA_ROOT, REF_SEED, device, read_jsonl
from pa4.task1.evaluate import ELIGIBLE, get_module


def load_calib(which="calibration", n=None):
    f = {"calibration": "c4_calibration_locked.jsonl.gz", "development": "c4_development_locked.jsonl.gz"}[which]
    rows = read_jsonl(DATA_ROOT / "public_locked" / f)
    rows = rows[:n] if n else rows
    ids = torch.tensor([r["token_ids"] for r in rows], dtype=torch.long)
    return ids, [r["source_row"] for r in rows]


class _Catch(Exception):
    pass


@torch.no_grad()
def block_inputs(model, ids, chunk=8):
    """Hidden states entering block 0 for all calibration sequences, plus the kwargs the block needs."""
    layer0 = model.model.layers[0]
    store = {"h": [], "kw": None}

    def pre(mod, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        store["h"].append(h.detach())
        if store["kw"] is None:
            store["kw"] = {k: v for k, v in kwargs.items() if k != "hidden_states"}
        raise _Catch

    hd = layer0.register_forward_pre_hook(pre, with_kwargs=True)
    dev = device()
    for s in range(0, len(ids), chunk):
        try:
            model(input_ids=ids[s:s + chunk].to(dev), use_cache=False)
        except _Catch:
            pass
    hd.remove()
    kw = store["kw"]
    kw["use_cache"] = False
    kw.pop("past_key_values", None)
    kw.pop("past_key_value", None)
    return torch.cat(store["h"]), kw


def run_layer(layer, hs, kw, chunk=8):
    outs = []
    for s in range(0, len(hs), chunk):
        o = layer(hs[s:s + chunk], **kw)
        outs.append(o[0] if isinstance(o, tuple) else o)
    return torch.cat(outs)


class Stats:
    """Per-projection input statistics over all calibration tokens + a fixed token subsample."""

    def __init__(self, n_seq, seq_len, sub_per_seq=16, seed=REF_SEED):
        g = torch.Generator().manual_seed(seed)
        self.sub_idx = torch.stack([torch.randperm(seq_len, generator=g)[:sub_per_seq] for _ in range(n_seq)])
        self.d = {}
        self.seq_ptr = 0

    def hook(self, name):
        def f(mod, inp, out):
            x = inp[0].detach()
            B, L, D = x.shape
            st = self.d.setdefault(name, dict(sumsq=torch.zeros(D, device=x.device, dtype=torch.float32),
                                              sumabs=torch.zeros(D, device=x.device, dtype=torch.float32),
                                              absmax=torch.zeros(D, device=x.device, dtype=torch.float32),
                                              n=0, sub=[], ptr=0))
            xf = x.float().reshape(-1, D)
            st["sumsq"] += (xf * xf).sum(0)
            st["sumabs"] += xf.abs().sum(0)
            st["absmax"] = torch.maximum(st["absmax"], xf.abs().amax(0))
            st["n"] += xf.shape[0]
            idx = self.sub_idx[st["ptr"]:st["ptr"] + B].to(x.device)
            st["sub"].append(torch.gather(x, 1, idx[..., None].expand(-1, -1, D)).reshape(-1, D))
            st["ptr"] += B
        return f

    def finalize(self, name):
        st = self.d[name]
        return dict(col_norm=st["sumsq"].sqrt(), mean_abs=st["sumabs"] / st["n"], absmax=st["absmax"],
                    X=torch.cat(st["sub"]), n_tokens=st["n"])


@torch.no_grad()
def blockwise(model, ids, process_block, propagate="compressed", chunk=8, sub_per_seq=16, log_every=4):
    """process_block(i, layer, stats_dict, fp_out) compresses `layer` in place and returns a dict record.
    stats_dict maps the 7 short projection names to finalized statistics."""
    from pa4.common import log
    hs, kw = block_inputs(model, ids, chunk)
    records = []
    for i, layer in enumerate(model.model.layers):
        st = Stats(len(ids), ids.shape[1], sub_per_seq)
        hds = [get_module(layer, n).register_forward_hook(st.hook(n.split(".")[-1])) for n in ELIGIBLE]
        fp_out = run_layer(layer, hs, kw, chunk)
        for h in hds:
            h.remove()
        stats = {k: st.finalize(k) for k in st.d}
        rec = process_block(i, layer, stats, fp_out) or {}
        new_out = run_layer(layer, hs, kw, chunk)
        rec["block"] = i
        rec["block_out_rel_err"] = float(((new_out.float() - fp_out.float()) ** 2).sum() / (fp_out.float() ** 2).sum())
        records.append(rec)
        hs = new_out if propagate == "compressed" else fp_out
        del stats, st
        if i % log_every == 0:
            log(f"  block {i}: out rel err {rec['block_out_rel_err']:.3e}")
    return records


@torch.no_grad()
def stats_pass(model, ids, chunk=8, sub_per_seq=8, keep_on="cpu"):
    """One pass of the unchanged FP16 model over the calibration sequences, block by block.
    For each block, returns statistics of the four distinct projection inputs:
    attn_in (q/k/v), o_in, mlp_in (gate/up), down_in: column L2 norm over all tokens (Wanda),
    mean |x| (AWQ), and a fixed per-sequence token subsample X (for output-error measurements)."""
    from pa4.common import log
    hs, kw = block_inputs(model, ids, chunk)
    tap = dict(attn_in="self_attn.q_proj", o_in="self_attn.o_proj", mlp_in="mlp.gate_proj", down_in="mlp.down_proj")
    out = []
    for i, layer in enumerate(model.model.layers):
        st = Stats(len(ids), ids.shape[1], sub_per_seq)
        hds = [get_module(layer, m).register_forward_hook(st.hook(k)) for k, m in tap.items()]
        hs = run_layer(layer, hs, kw, chunk)
        for h in hds:
            h.remove()
        rec = {}
        for k in tap:
            f = st.finalize(k)
            rec[k] = dict(col_norm=f["col_norm"].to(keep_on), mean_abs=f["mean_abs"].to(keep_on),
                          absmax=f["absmax"].to(keep_on), X=f["X"].to(keep_on), n_tokens=f["n_tokens"])
        out.append(rec)
        if i % 7 == 0:
            log(f"  stats block {i} done")
    return out


def rel_out_err(W, W_hat, X, bias=None):
    """||X W_hat^T - X W^T||^2 / ||X W^T||^2 on the calibration subsample (FP32)."""
    Xf = X.float()
    Y = Xf @ W.float().T
    E = Xf @ (W_hat.float() - W.float()).T
    return float((E ** 2).sum() / (Y ** 2).sum().clamp_min(1e-20))
