"""Task 1 shared evaluation: model loading/restoring, eligible-weight enumeration, the two perplexity
suites, zero-shot HellaSwag (acc and char-length acc_norm), latency/memory, and storage accounting."""
from __future__ import annotations

import math
import re
import time

import numpy as np
import torch
import torch.nn.functional as F

from pa4.common import DATA_ROOT, MODEL_BASE, REF_SEED, device, log, peak_mem, read_jsonl, reset_peak, \
    revision_for, summarize_times, sync, time_fn

ELIGIBLE = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
SHORT = {n: n.split(".")[-1] for n in ELIGIBLE}
PUB = DATA_ROOT / "public_locked"


# ------------------------------------------------------------------ model handling
def load_model(name=MODEL_BASE, dtype=torch.float16):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rev = revision_for(name)
    tok = AutoTokenizer.from_pretrained(name, revision=rev, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(name, revision=rev, torch_dtype=dtype,
                                                 attn_implementation="sdpa").to(device()).eval()
    return model, tok


def get_module(root, dotted):
    m = root
    for p in dotted.split("."):
        m = getattr(m, p)
    return m


def eligible_linears(model):
    """Ordered list of (unit_name, nn.Linear) for the 7 eligible projections of every block."""
    out = []
    for i, layer in enumerate(model.model.layers):
        for n in ELIGIBLE:
            out.append((f"layers.{i}.{n}", get_module(layer, n)))
    return out


def snapshot(model):
    """CPU copy of every parameter (used to restore an unchanged FP16 copy between conditions)."""
    return {k: v.detach().to("cpu", copy=True) for k, v in model.state_dict().items()}


@torch.no_grad()
def restore(model, snap):
    sd = model.state_dict()
    for k, v in snap.items():
        sd[k].copy_(v.to(sd[k].device))
    # remove any AWQ input-scale wrappers left on o_proj
    for layer in model.model.layers:
        if hasattr(layer.self_attn.o_proj, "_awq_in_scale"):
            layer.self_attn.o_proj._forward_pre_hooks.clear()
            del layer.self_attn.o_proj._awq_in_scale


def parameter_census(model):
    """Count eligible / non-eligible parameters, counting tied tensors once."""
    seen, elig_ids = set(), {id(m.weight) for _, m in eligible_linears(model)}
    n_elig = n_other = 0
    other_names = []
    for name, p in model.named_parameters(remove_duplicate=False):
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if id(p) in elig_ids:
            n_elig += p.numel()
        else:
            n_other += p.numel()
            other_names.append(name)
    tied = bool(getattr(model.config, "tie_word_embeddings", False)) and \
        model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    return dict(eligible_params=n_elig, other_params_counted_once=n_other, lm_head_tied=tied,
                n_eligible_matrices=len(eligible_linears(model)), other_param_names_sample=other_names[:6])


def test_enumeration(model):
    """Sanity tests: 7 projections per block, all distinct nn.Linear, no embedding/lm_head among them."""
    lin = eligible_linears(model)
    assert len(lin) == 7 * len(model.model.layers)
    ptrs = {m.weight.data_ptr() for _, m in lin}
    assert len(ptrs) == len(lin), "duplicate eligible weights"
    assert model.lm_head.weight.data_ptr() not in ptrs
    assert model.model.embed_tokens.weight.data_ptr() not in ptrs
    return True


# ------------------------------------------------------------------ perplexity
def load_windows(which):
    f = {"wikitext2": "wikitext2_test_windows_locked.jsonl.gz", "c4val": "c4_validation_windows_locked.jsonl.gz"}[which]
    return read_jsonl(PUB / f)


@torch.no_grad()
def perplexity(model, windows, batch_size=4):
    """Each window is an independent sequence; score targets ids[a:b] (offsets from the manifest).
    Returns pooled PPL, mean NLL, N and per-window summed NLL (for window bootstrap)."""
    dev = device()
    per_nll, per_n = [], []
    order = sorted(range(len(windows)), key=lambda i: -len(windows[i]["token_ids"]))
    res = [None] * len(windows)
    for s in range(0, len(order), batch_size):
        idxs = order[s:s + batch_size]
        L = max(len(windows[i]["token_ids"]) for i in idxs)
        ids = torch.zeros(len(idxs), L, dtype=torch.long)
        am = torch.zeros(len(idxs), L, dtype=torch.long)
        for r, i in enumerate(idxs):
            t = windows[i]["token_ids"]
            ids[r, :len(t)] = torch.tensor(t)
            am[r, :len(t)] = 1
        ids, am = ids.to(dev), am.to(dev)
        logits = model(input_ids=ids, attention_mask=am, use_cache=False).logits
        for r, i in enumerate(idxs):
            a, b = windows[i]["score_target_offsets"]
            lg = logits[r, a - 1:b - 1].float()
            tgt = ids[r, a:b]
            nll = F.cross_entropy(lg, tgt, reduction="sum").item()
            res[i] = (nll, b - a)
        del logits
    per_nll = [r[0] for r in res]
    per_n = [r[1] for r in res]
    N = int(sum(per_n))
    mean_nll = float(sum(per_nll) / N)
    return dict(ppl=math.exp(mean_nll), mean_nll=mean_nll, N=N, per_window_nll=per_nll, per_window_n=per_n)


# ------------------------------------------------------------------ HellaSwag (lm-eval-harness convention)
HELLASWAG_FORMAT = ("lm-evaluation-harness `hellaswag` (v1-style): query = preprocess(activity_label + ': ' + "
                    "ctx_a + ' ' + ctx_b.capitalize()); continuation = ' ' + preprocess(ending); "
                    "score = sum log p(continuation tokens | query); acc_norm divides by len(continuation) in characters")


def _hs_pre(text):
    text = text.strip()
    text = text.replace(" [title]", ". ")
    text = re.sub("\\[.*?\\]", "", text)
    text = text.replace("  ", " ")
    return text


def load_hellaswag(n=None):
    rows = read_jsonl(PUB / "hellaswag_val_locked.jsonl.gz")
    rows = sorted(rows, key=lambda r: r["order"])
    out = []
    for r in rows:
        ex = r["example"]
        ctx = ex["ctx_a"] + " " + ex["ctx_b"].capitalize()
        out.append(dict(order=r["order"], source_row_index=r["source_row_index"], ind=ex.get("ind"),
                        query=_hs_pre(ex["activity_label"] + ": " + ctx),
                        choices=[" " + _hs_pre(e) for e in ex["endings"]], label=int(ex["label"])))
    return out[:n] if n else out


@torch.no_grad()
def hellaswag(model, tok, examples):
    dev = device()
    per = []
    for ex in examples:
        ctx = tok(ex["query"], add_special_tokens=False)["input_ids"]
        conts = [tok(c, add_special_tokens=False)["input_ids"] for c in ex["choices"]]
        seqs = [ctx + c for c in conts]
        L = max(len(s) for s in seqs)
        ids = torch.zeros(4, L, dtype=torch.long)
        am = torch.zeros(4, L, dtype=torch.long)
        for r, s in enumerate(seqs):
            ids[r, :len(s)] = torch.tensor(s)
            am[r, :len(s)] = 1
        logits = model(input_ids=ids.to(dev), attention_mask=am.to(dev), use_cache=False).logits.float()
        lp = torch.log_softmax(logits, -1)
        lls = []
        for r, c in enumerate(conts):
            pos = torch.arange(len(ctx) - 1, len(ctx) - 1 + len(c), device=dev)
            lls.append(lp[r, pos, torch.tensor(c, device=dev)].sum().item())
        norm = [ll / len(ex["choices"][j]) for j, ll in enumerate(lls)]
        per.append(dict(order=ex["order"], label=ex["label"], ll=lls, ll_norm=norm,
                        pred=int(np.argmax(lls)), pred_norm=int(np.argmax(norm))))
    acc = float(np.mean([p["pred"] == p["label"] for p in per]))
    accn = float(np.mean([p["pred_norm"] == p["label"] for p in per]))
    return dict(acc=acc, acc_norm=accn, n=len(per), per_example=per, format=HELLASWAG_FORMAT)


# ------------------------------------------------------------------ latency / memory
@torch.no_grad()
def resources(model, reps=5, vocab=None):
    """Prefill latency at 512/2048 tokens, 64-token greedy decode latency (fixed shapes, EOS ignored),
    and peak allocated GPU memory, for whatever (dense) execution path the model uses."""
    dev = device()
    g = torch.Generator().manual_seed(REF_SEED)
    V = vocab or model.config.vocab_size
    out = {}
    for L in (512, 2048):
        ids = torch.randint(100, min(V, 150000), (1, L), generator=g).to(dev)
        reset_peak()
        ts = time_fn(lambda: model(input_ids=ids, use_cache=False), reps=reps, warmup=2)
        out[f"prefill_{L}"] = summarize_times(ts) | peak_mem()
    ids = torch.randint(100, min(V, 150000), (1, 512), generator=g).to(dev)

    def decode64():
        o = model(input_ids=ids, use_cache=True)
        pkv, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)
        for _ in range(64):
            o = model(input_ids=nxt, past_key_values=pkv, use_cache=True)
            pkv, nxt = o.past_key_values, o.logits[:, -1:].argmax(-1)

    def prefill_only():
        model(input_ids=ids, use_cache=True)

    reset_peak()
    tot = time_fn(decode64, reps=reps, warmup=1)
    pre = time_fn(prefill_only, reps=reps, warmup=1)
    out["decode64_after_512_prefill"] = summarize_times(np.array(tot) - np.mean(pre)) | peak_mem() | \
        dict(note="total(prefill512+64 decode steps) minus mean prefill512 time")
    out["reps"] = reps
    return out


# ------------------------------------------------------------------ storage accounting
def dense_fp16_bytes(census):
    return 2 * (census["eligible_params"] + census["other_params_counted_once"])


def sparse_bytes_matrix(numel, nnz):
    """Specified unstructured format: 1 mask bit per eligible weight (byte-aligned) + 16 bits per nonzero."""
    return math.ceil(numel / 8) + 2 * nnz


def quant_bytes_matrix(rows, cols, bits, group=128, scale_bytes=2, zero_bytes=1):
    """Packed group-wise asymmetric INT-b: payload packed per row (row padded to a multiple of `group` columns
    and to a byte boundary) + per-group FP16 scale + uint8 zero-point."""
    cols_p = math.ceil(cols / group) * group
    n_groups = rows * cols_p // group
    payload = rows * math.ceil(cols_p * bits / 8)
    return payload + n_groups * (scale_bytes + zero_bytes)


def storage_report(model, census, kind, bits_map=None, extra_fp16_elems=0, group=128):
    """kind: 'fp16' | 'sparse' | 'quant'. bits_map: unit_name -> bits for quantized matrices."""
    other = 2 * census["other_params_counted_once"]
    rep = dict(kind=kind, other_fp16_bytes=other)
    elig_dense = 2 * census["eligible_params"]
    if kind == "fp16":
        rep["eligible_bytes"] = elig_dense
    elif kind == "sparse":
        tot, nnz_all, numel_all = 0, 0, 0
        for n, m in eligible_linears(model):
            nnz = int((m.weight != 0).sum().item())
            tot += sparse_bytes_matrix(m.weight.numel(), nnz)
            nnz_all += nnz
            numel_all += m.weight.numel()
        rep.update(eligible_bytes=tot, nnz=nnz_all, numel=numel_all, achieved_sparsity=1 - nnz_all / numel_all,
                   eligible_dense_fp16_bytes=elig_dense)
    elif kind == "quant":
        tot, wbits = 0, 0
        for n, m in eligible_linears(model):
            b = bits_map[n]
            tot += quant_bytes_matrix(m.weight.shape[0], m.weight.shape[1], b, group)
            wbits += b * m.weight.numel()
        tot += 2 * extra_fp16_elems
        rep.update(eligible_bytes=tot, nominal_bits_per_eligible_weight=wbits / census["eligible_params"],
                   awq_fp16_compensation_bytes=2 * extra_fp16_elems,
                   effective_bits_incl_metadata=8 * (tot) / census["eligible_params"])
    rep["total_bytes"] = rep["eligible_bytes"] + other
    rep["total_MiB"] = rep["total_bytes"] / 2**20
    return rep
