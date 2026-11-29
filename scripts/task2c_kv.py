"""Task 2C: pretrained KV memory with Qwen2.5-1.5B-Instruct (FP16, SDPA, greedy).
    python scripts/task2c_kv.py validate      # C1 split-prefill/decode + 100%-retention checks, full-cache accuracy
    python scripts/task2c_kv.py run           # C2-C4 five compressed caches vs FP16 on all 180 prompts
    python scripts/task2c_kv.py bench         # C5 packed encode/decode + decode-step timing (B=1,8; 2k,4k)
    python scripts/task2c_kv.py analyze
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from pa4.common import DATA_ROOT, MODEL_TARGET, RESULTS, REF_SEED, append_jsonl, device, env_record, free_cuda, \
    load_json, log, peak_mem, read_jsonl, reset_peak, revision_for, save_json, summarize_times, sync, time_fn
from pa4.task2 import kvcache as KV

OUT = RESULTS / "task2" / "C"
SINK, RECENT = 8, 64
MAX_NEW = 8
METHODS = ["fp16", "evict_sink_recent", "evict_question", "int4_tokenwise", "int4_channelK_tokenV", "hybrid_q_int2"]
EOS_IDS = None


def load():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    rev = revision_for(MODEL_TARGET)
    tok = AutoTokenizer.from_pretrained(MODEL_TARGET, revision=rev)
    model = AutoModelForCausalLM.from_pretrained(MODEL_TARGET, revision=rev, torch_dtype=torch.float16,
                                                 attn_implementation="sdpa").to(device()).eval()
    return model, tok


def encode_case(tok, case):
    """Chat-templated prompt; split into pre-question context and the question suffix (incl. assistant header).
    Evidence char span -> token indices via offsets (evaluation only; never given to a policy)."""
    msgs = [{"role": "user", "content": case["user_text"]}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offs = enc["input_ids"], enc["offset_mapping"]
    base = text.index(case["user_text"])
    qchar = base + case["user_text"].index("QUESTION_BEGIN")
    split = next(i for i, (a, b) in enumerate(offs) if b > qchar)
    es, ee = base + case["evidence_char_start"], base + case["evidence_char_end"]
    ev = [i for i, (a, b) in enumerate(offs) if a < ee and b > es]
    assert all(i < split for i in ev)
    gold = tok(case["code"], add_special_tokens=False)["input_ids"]
    return dict(ids=ids, split=split, evidence_tokens=ev, gold_ids=gold)


def extract(text):
    m = re.search(r"(?<!\d)(\d{5})(?!\d)", text)
    return m.group(1) if m else None


@torch.no_grad()
def forward(model, ids, cache, pos0, phys0):
    """Feed ids continuing a (possibly edited) cache: RoPE positions pos0.., physical cache slots phys0.."""
    dev = device()
    n = ids.shape[1]
    return model(input_ids=ids, past_key_values=cache, use_cache=True,
                 position_ids=torch.arange(pos0, pos0 + n, device=dev)[None],
                 cache_position=torch.arange(phys0, phys0 + n, device=dev))


@torch.no_grad()
def greedy(model, tok, cache, first_logits, pos0, phys0, qstate=None, max_new=MAX_NEW):
    dev = device()
    out = []
    logits = first_logits
    pos, phys = pos0, phys0
    for _ in range(max_new):
        nxt = int(logits.argmax(-1))
        out.append(nxt)
        if nxt in EOS_IDS:
            break
        o = forward(model, torch.tensor([[nxt]], device=dev), cache, pos, phys)
        pos += 1
        phys += 1
        if qstate is not None:
            qstate.flush()
        logits = o.logits[0, -1].float()
    return out


@torch.no_grad()
def run_case(model, tok, case, enc, nl, hkv, dh, methods=METHODS, timing=True):
    dev = device()
    ids = torch.tensor([enc["ids"]], device=dev)
    L = enc["split"]
    ctx, suf = ids[:, :L], ids[:, L:]
    gold = torch.tensor([enc["gold_ids"]], device=dev)
    t = {}
    reset_peak()
    sync(); t0 = time.perf_counter()
    o = model(input_ids=ctx, use_cache=True)
    sync(); t["prefill_s"] = time.perf_counter() - t0
    prefill_peak = peak_mem()["peak_allocated_MiB"]
    full = o.past_key_values
    # question-aware scoring on the unchanged FP16 cache (one suffix pass; cache cropped back afterwards)
    sc = KV.QuestionScorer(model, L)
    sync(); t0 = time.perf_counter()
    forward(model, suf, full, L, L)
    sync(); t["scoring_s"] = time.perf_counter() - t0
    sc.remove()
    full.crop(L)
    score = sc.score.float()
    budget = KV.Mb(L, 4, nl, hkv, dh)
    M16 = KV.M16(L, nl, hkv, dh)
    safe = set(range(min(SINK, L))) | set(range(max(0, L - RECENT), L))
    n_keep = KV.eviction_keep(L, budget, nl, hkv, dh)
    rest = torch.tensor([i for i in range(L) if i not in safe], device=dev)
    rank = rest[torch.argsort(score[rest], descending=True, stable=True)]
    ev = set(enc["evidence_tokens"])
    res = dict(id=case["id"], L_ctx=L, L_total=len(enc["ids"]), L_suffix=suf.shape[1], target_tokens=case["target_tokens"],
               position=case["position"], distractors=case["distractors"], gold=case["code"], budget_bytes=budget,
               fp16_bytes=M16, n_evidence_tokens=len(ev), shared_timing=t, prefill_peak_MiB=prefill_peak, methods={})
    ref_logits = None
    for m in methods:
        r = {}
        sync(); t0 = time.perf_counter()
        qstate, phys, keep = None, L, None
        if m == "fp16":
            cache = KV.clone_cache(full); nbytes = M16
        elif m in ("evict_sink_recent", "evict_question"):
            n_fill = max(0, n_keep - len(safe))
            if m == "evict_sink_recent":
                fill = sorted(rest.tolist())[::-1][:n_fill]               # most recent remaining positions
            else:
                fill = rank[:n_fill].tolist()
            keep = sorted(safe | set(fill))
            cache = KV.select_positions(full, keep)
            phys = len(keep)
            nbytes = len(keep) * (4 * nl * hkv * dh) + KV.IDX_BYTES * len(keep)
        elif m.startswith("int4"):
            cache = KV.clone_cache(full)
            qstate = KV.QuantState(cache, 4, "token" if m == "int4_tokenwise" else "channel", "token")
            nbytes = qstate.total_bytes()
            r["recon"] = KV.kv_recon_error(full, cache)
        elif m == "hybrid_q_int2":
            n_hi = KV.hybrid_n_hi(L, budget, nl, hkv, dh, n_min=len(safe))
            extra = max(0, n_hi - len(safe))
            keep = sorted(safe | set(rank[:extra].tolist()))
            cache, nbytes, info = KV.hybrid_cache(full, keep, 2)
            r["hybrid"] = info
            r["formula_bytes"] = KV.hybrid_bytes(L, info["n_hi"], nl, hkv, dh, 2)
            r["recon"] = KV.kv_recon_error(full, cache)
        sync(); r["compress_s"] = time.perf_counter() - t0
        r["bytes"] = int(nbytes)
        r["fraction_of_fp16"] = nbytes / M16
        r["within_budget"] = bool(m == "fp16" or nbytes <= budget)
        if keep is not None:
            r["n_fp16_positions"] = len(keep)
            r["evidence_retained"] = len(ev & set(keep)) / max(1, len(ev))
            if m != "hybrid_q_int2":
                r["kept_idx_sample"] = keep[:16]
        # teacher-forced pass: suffix + gold code -> post-prefill logits (KL) and reference-answer NLL
        reset_peak()
        sync(); t0 = time.perf_counter()
        o = forward(model, torch.cat([suf, gold], 1), cache, L, phys)
        sync(); r["teacher_forced_s"] = time.perf_counter() - t0
        lg = o.logits[0].float()
        post = lg[suf.shape[1] - 1]
        r["finite"] = bool(torch.isfinite(lg).all())
        nll = F.cross_entropy(lg[suf.shape[1] - 1: suf.shape[1] - 1 + gold.shape[1]], gold[0], reduction="mean")
        r["gold_nll"] = float(nll)
        lp = torch.log_softmax(post, -1)
        if m == "fp16":
            ref_logits = lp
            r["kl_from_fp16"] = 0.0
        else:
            r["kl_from_fp16"] = float((ref_logits.exp() * (ref_logits - lp)).sum())
        cache.crop(phys + suf.shape[1])                                   # drop the gold tokens
        if qstate is not None:
            qstate.flush()
        sync(); t0 = time.perf_counter()
        gen = greedy(model, tok, cache, post, L + suf.shape[1], phys + suf.shape[1], qstate)
        sync(); r["decode_s"] = time.perf_counter() - t0
        r["decode_tokens"] = len(gen)
        r["decode_peak_MiB"] = peak_mem()["peak_allocated_MiB"]
        r["live_cache_bytes_total"] = int(nbytes + (suf.shape[1] + len(gen)) * 4 * nl * hkv * dh) if qstate is None \
            else int(qstate.total_bytes())
        r["shared_decode_component_bytes"] = int((suf.shape[1] + len(gen)) * 4 * nl * hkv * dh)
        text = tok.decode(gen, skip_special_tokens=True)
        r["output"] = text
        r["pred"] = extract(text)
        r["correct"] = r["pred"] == case["code"]
        res["methods"][m] = r
        del cache
    del full
    free_cuda()
    return res


def stage_validate(model, tok, cases, nl, hkv, dh):
    dev = device()
    out = dict(checks=[])
    for case in cases[:3] + [c for c in cases if c["target_tokens"] == 4096][:2]:
        enc = encode_case(tok, case)
        ids = torch.tensor([enc["ids"]], device=dev)
        L = enc["split"]
        with torch.no_grad():
            full_logits = model(input_ids=ids).logits[0, -1].float()
            o = model(input_ids=ids[:, :L], use_cache=True)
            o2 = forward(model, ids[:, L:], o.past_key_values, L, L)
            split_logits = o2.logits[0, -1].float()
            # 100%-retention through the cache-editing path
            o = model(input_ids=ids[:, :L], use_cache=True)
            c100 = KV.select_positions(o.past_key_values, list(range(L)))
            o3 = forward(model, ids[:, L:], c100, L, L)
            edit_logits = o3.logits[0, -1].float()
            gen_edit = greedy(model, tok, c100, edit_logits, len(enc["ids"]), len(enc["ids"]))
            ref = model.generate(ids, max_new_tokens=len(gen_edit), do_sample=False, pad_token_id=tok.eos_token_id)[0, ids.shape[1]:].tolist()
        out["checks"].append(dict(id=case["id"], L_total=len(enc["ids"]),
                                  full_vs_split_max_abs=float((full_logits - split_logits).abs().max()),
                                  full_vs_split_argmax_equal=bool(full_logits.argmax() == split_logits.argmax()),
                                  retain100_vs_split_max_abs=float((edit_logits - split_logits).abs().max()),
                                  retain100_generation_equals_generate=gen_edit == ref[:len(gen_edit)],
                                  all_finite=bool(torch.isfinite(full_logits).all() and torch.isfinite(edit_logits).all())))
        log(out["checks"][-1])
    # full-cache accuracy on every prompt (also recorded by `run`, repeated here as the gate)
    rows = []
    for case in cases:
        enc = encode_case(tok, case)
        r = run_case(model, tok, case, enc, nl, hkv, dh, methods=["fp16"])
        rows.append(dict(id=case["id"], target_tokens=case["target_tokens"], position=case["position"],
                         distractors=case["distractors"], L_total=r["L_total"], correct=r["methods"]["fp16"]["correct"],
                         output=r["methods"]["fp16"]["output"]))
    out["full_cache_accuracy"] = float(np.mean([r["correct"] for r in rows]))
    cells = {}
    for r in rows:
        cells.setdefault(f"{r['target_tokens']}|{r['position']}|{r['distractors']}", []).append(r["correct"])
    out["full_cache_accuracy_by_cell"] = {k: float(np.mean(v)) for k, v in cells.items()}
    out["encoded_lengths"] = {r["id"]: r["L_total"] for r in rows}
    save_json(OUT / "C1_validation.json", out)
    log("full-cache accuracy", out["full_cache_accuracy"])


def stage_run(model, tok, cases, nl, hkv, dh):
    path = OUT / "per_prompt.jsonl"
    done = set()
    if path.exists():
        done = {r["id"] for r in read_jsonl(path)}
    for j, case in enumerate(cases):
        if case["id"] in done:
            continue
        enc = encode_case(tok, case)
        r = run_case(model, tok, case, enc, nl, hkv, dh)
        r["evidence_tokens"] = enc["evidence_tokens"]
        append_jsonl(path, r)
        if j % 10 == 0:
            log(j, case["id"], {m: v["correct"] for m, v in r["methods"].items()})


@torch.no_grad()
def stage_bench(model, tok, nl, hkv, dh, reps=10):
    """Packed-cache encode (quantize+bit-pack) / decode (unpack+dequantize) timing, serialized bytes, and one
    decode-step latency with unpacking vs an FP16 cache at matched shapes."""
    dev = device()
    rows = []
    g = torch.Generator(device="cpu").manual_seed(REF_SEED)
    hi = min(30000, model.config.vocab_size)
    for B in (1, 8):
        for L in (2048, 4096):
            ids = torch.randint(3, hi, (B, L), generator=g).to(dev)
            try:
                o = model(input_ids=ids, use_cache=True)
            except torch.cuda.OutOfMemoryError:
                rows.append(dict(B=B, L=L, status="OOM at prefill")); free_cuda(); continue
            cache = o.past_key_values
            K, V = KV.cache_kv(cache)
            Lq = (L // 64) * 64
            for name, bits, kl in (("int4_channelK_tokenV", 4, "channel"), ("int4_tokenwise", 4, "token"),
                                   ("int2_channelK_tokenV", 2, "channel")):
                def encode():
                    out = []
                    for k, v in zip(K, V):
                        _, pk = KV.quantize_block(k[:, :, :Lq], bits, kl)
                        _, pv = KV.quantize_block(v[:, :, :Lq], bits, "token")
                        out.append((KV.serialize(pk)[0], pk["scale"], pk["off"], KV.serialize(pv)[0], pv["scale"], pv["off"]))
                    return out
                packed = encode()
                ser = sum(a.numel() + 2 * b.numel() + 2 * c.numel() + d.numel() + 2 * e.numel() + 2 * f.numel()
                          for a, b, c, d, e, f in packed)
                n = B * hkv * Lq * dh

                def decode():
                    outs = []
                    for (pk, sk, ok, pv, sv, ov) in packed:
                        qk = KV.unpack_bits(pk, bits, n)
                        qv = KV.unpack_bits(pv, bits, n)
                        if kl == "channel":
                            kk = KV._dequant_lastdim(qk.view(B, hkv, dh, Lq // 64, 64), sk, ok, (B, hkv, dh, Lq)).transpose(-1, -2)
                        else:
                            kk = KV._dequant_lastdim(qk.view(B, hkv, Lq, dh // 64, 64), sk, ok, (B, hkv, Lq, dh))
                        vv = KV._dequant_lastdim(qv.view(B, hkv, Lq, dh // 64, 64), sv, ov, (B, hkv, Lq, dh))
                        outs.append((kk, vv))
                    return outs

                te = time_fn(encode, reps=reps, warmup=2)
                td = time_fn(decode, reps=reps, warmup=2)
                # correctness of the packed round trip
                dk = decode()[0][0]
                ref, _ = KV.quantize_block(K[0][:, :, :Lq], bits, kl)
                rt_err = float((dk.float() - ref.float()).abs().max())
                nxt = torch.randint(3, hi, (B, 1), generator=g).to(dev)

                def step_fp16():
                    c = KV.clone_cache(cache)
                    model(input_ids=nxt, past_key_values=c, use_cache=True)

                def step_unpack():
                    kv = decode()
                    c = KV.build_cache([torch.cat([a, k[:, :, Lq:]], 2) for (a, _), k in zip(kv, K)],
                                       [torch.cat([b, v[:, :, Lq:]], 2) for (_, b), v in zip(kv, V)])
                    model(input_ids=nxt, past_key_values=c, use_cache=True)

                reset_peak()
                ts16 = time_fn(step_fp16, reps=reps, warmup=2)
                p16 = peak_mem()["peak_allocated_MiB"]
                reset_peak()
                tsq = time_fn(step_unpack, reps=reps, warmup=2)
                pq = peak_mem()["peak_allocated_MiB"]
                rows.append(dict(B=B, L=L, layout=name, bits=bits, serialized_bytes=int(ser),
                                 formula_bytes=B * KV.Mb(Lq, bits, nl, hkv, dh), fp16_bytes=B * KV.M16(L, nl, hkv, dh),
                                 encode=summarize_times(te), decode=summarize_times(td), roundtrip_max_abs=rt_err,
                                 decode_step_fp16=summarize_times(ts16), decode_step_with_unpack=summarize_times(tsq),
                                 peak_alloc_step_fp16_MiB=p16, peak_alloc_step_unpack_MiB=pq,
                                 note="decode_step_* include building the DynamicCache copy (clone or unpacked) each rep"))
                log(rows[-1]["B"], rows[-1]["L"], name, rows[-1]["encode"]["mean"], rows[-1]["decode"]["mean"])
            del cache, K, V, o
            free_cuda()
    save_json(OUT / "C5_pack_bench.json", rows)


def main():
    global EOS_IDS
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["validate", "run", "bench", "analyze", "all"])
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "analyze":
        from pa4.task2.analyze_c import analyze
        return analyze(OUT)
    model, tok = load()
    EOS_IDS = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id, tok.convert_tokens_to_ids("<|endoftext|>")}
    nl, hkv, dh = KV.shape_info(model.config)
    cases = read_jsonl(DATA_ROOT / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz")
    if a.limit:
        cases = cases[:a.limit]
    save_json(OUT / "env.json", env_record(dict(model=MODEL_TARGET, nl=nl, hkv=hkv, dh=dh, sink=SINK, recent=RECENT,
                                                max_new_tokens=MAX_NEW, group=KV.GROUP, methods=METHODS,
                                                retention="one global ranking shared by all layers and heads")))
    stages = ["validate", "run", "bench"] if a.stage == "all" else [a.stage]
    for s in stages:
        log("=== stage", s)
        {"validate": lambda: stage_validate(model, tok, cases, nl, hkv, dh),
         "run": lambda: stage_run(model, tok, cases, nl, hkv, dh),
         "bench": lambda: stage_bench(model, tok, nl, hkv, dh)}[s]()
    if a.stage == "all":
        from pa4.task2.analyze_c import analyze
        analyze(OUT)


if __name__ == "__main__":
    main()
