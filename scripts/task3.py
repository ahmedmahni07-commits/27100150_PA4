"""Task 3 driver: exact speculative sampling + draft distillation.
    python scripts/task3.py toy            # 100k-sequence Markov chi^2 test (+ wrong-residual negative control), unit tests
    python scripts/task3.py validate       # real-model split-prefill equivalence + cache rollback/bonus/EOS tests
    python scripts/task3.py train          # off/on-policy x seeds 6304, 6305 (LoRA)
    python scripts/task3.py merge          # merge adapters + merged-vs-unmerged check
    python scripts/task3.py banks          # exact-speculative consistency bank + each trained student's own bank
    python scripts/task3.py prefix         # forward/reverse KL, TV, agreement, 1-TV on common banks
    python scripts/task3.py bench          # speculative vs target-only (original + 4 merged drafts), gamma 2,4
    python scripts/task3.py costmodel      # isolated draft/target step costs, v_gamma, unmerged-adapter overhead
    python scripts/task3.py accuracy       # standalone answer quality of target + all drafts
    python scripts/task3.py analyze
Speed knobs: --n-prompts, --reps, --methods, --seeds (record any reduction as a deviation in the report)."""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from pa4.common import MODEL_DRAFT, MODEL_TARGET, REF_SEED, RESULTS, append_jsonl, device, env_record, free_cuda, \
    load_json, log, peak_mem, read_jsonl, reset_peak, revision_for, save_json, summarize_times, sync, time_fn, \
    write_jsonl
from pa4.task3 import distill as D
from pa4.task3 import prefix_eval as PE
from pa4.task3.data import MATH_CAP, chat_ids, eos_ids, score, test_prompts
from pa4.task3.specdec import speculative_generate, target_generate, toy_markov, verify

OUT = RESULTS / "task3"
METHODS = ["offpolicy", "onpolicy"]
SEEDS = [6304, 6305]


def load(name, path=None):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(path or name, revision=None if path else revision_for(name),
                                                torch_dtype=torch.float16, attn_implementation="sdpa").to(device()).eval()


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MODEL_TARGET, revision=revision_for(MODEL_TARGET))


def draft_paths(a):
    d = {"original": None}
    for m in a.methods:
        for s in a.seeds:
            p = D.OUT / f"{m}_seed{s}" / "merged"
            if p.exists():
                d[f"{m}_seed{s}"] = p
    return d


# ------------------------------------------------------------------ stages
def stage_toy(a):
    res = dict(correct=[toy_markov(100_000, g, 3, REF_SEED, "exact") for g in (1, 2)],
               negative_control=toy_markov(100_000, 2, 3, REF_SEED, "p"))
    # unit tests of verify(): identical p and q -> always accept + bonus; disjoint support -> always reject
    g = torch.Generator().manual_seed(0)
    p = torch.tensor([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5], [0.1, 0.1, 0.8]])
    n_acc, _, rej = verify(p, p[:2].clone(), [0, 2], g)
    q = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0, 0]])
    n2, nxt2, rej2 = verify(p, q, [2, 0], g)
    res["unit"] = dict(identical_full_accept=(n_acc == 2 and not rej), disjoint_reject_first=(n2 == 0 and rej2 and nxt2 in (0, 1)))
    save_json(OUT / "toy_chi2.json", res)
    log({k: (v["p_value"] if isinstance(v, dict) and "p_value" in v else v) for k, v in res.items() if k != "correct"},
        [r["p_value"] for r in res["correct"]])


@torch.no_grad()
def stage_validate(a):
    from transformers import DynamicCache
    tok = tokenizer()
    tgt, drf = load(MODEL_TARGET), load(MODEL_DRAFT)
    eos = eos_ids(tok)
    dev = device()
    P = test_prompts()
    out = dict(env=env_record(), tokenizer=D.check_tokenizers(tok, __import__("transformers").AutoTokenizer.from_pretrained(
        MODEL_DRAFT, revision=revision_for(MODEL_DRAFT)), P))
    checks = []
    for p in P[:3] + P[60:62]:
        ids = chat_ids(tok, p["text"])
        x = torch.tensor([ids], device=dev)
        full = tgt(input_ids=x).logits[0, -1].float()
        c = DynamicCache()
        tgt(input_ids=x[:, :-5], past_key_values=c, use_cache=True)
        split = tgt(input_ids=x[:, -5:], past_key_values=c, use_cache=True).logits[0, -1].float()
        for gamma in (2, 4):
            gen = torch.Generator(device=dev).manual_seed(REF_SEED)
            seq, st, (tc, dc, fullseq) = speculative_generate(tgt, drf, ids, gamma, 48, gen, eos, return_caches=True)
            # rollback test: caches must equal a fresh prefill of the returned sequence (minus the pending token)
            ref_t, ref_d = DynamicCache(), DynamicCache()
            tgt(input_ids=torch.tensor([fullseq[:tc.get_seq_length()]], device=dev), past_key_values=ref_t, use_cache=True)
            drf(input_ids=torch.tensor([fullseq[:dc.get_seq_length()]], device=dev), past_key_values=ref_d, use_cache=True)
            kt = max(float((l1.keys.float() - l2.keys.float()).abs().max()) for l1, l2 in zip(tc.layers, ref_t.layers))
            kd = max(float((l1.keys.float() - l2.keys.float()).abs().max()) for l1, l2 in zip(dc.layers, ref_d.layers))
            checks.append(dict(id=p["id"], gamma=gamma, split_prefill_max_abs=float((full - split).abs().max()),
                               split_argmax_equal=bool(full.argmax() == split.argmax()),
                               target_cache_len=tc.get_seq_length(), draft_cache_len=dc.get_seq_length(),
                               seq_len=len(fullseq), target_cache_consistent=tc.get_seq_length() == len(fullseq) - 1,
                               draft_cache_le_target=dc.get_seq_length() <= len(fullseq) - 1,
                               target_cache_vs_fresh_prefill_max_abs=kt, draft_cache_vs_fresh_prefill_max_abs=kd,
                               finish=st["finish"], n_out=st["n_out"], rounds=st["rounds"], bonus=st["bonus"],
                               ends_with_eos=bool(seq and seq[-1] in eos), accepted_over_proposed=st["accepted_over_proposed"]))
            log(checks[-1])
    # truncation/one-token-round test: max_new=1 and 3 with gamma 4
    for mx in (1, 3):
        gen = torch.Generator(device=dev).manual_seed(1)
        seq, st = speculative_generate(tgt, drf, chat_ids(tok, P[0]["text"]), 4, mx, gen, eos)
        checks.append(dict(test=f"max_new={mx}", n_out=len(seq), rounds=st["rounds"], proposed=st["proposed"]))
    # draft == target: every proposal must be accepted except for FP16 batch-vs-incremental numerical effects
    gen = torch.Generator(device=dev).manual_seed(2)
    seq, st = speculative_generate(tgt, tgt, chat_ids(tok, P[0]["text"]), 4, 48, gen, eos)
    checks.append(dict(test="draft_is_target", accepted_over_proposed=st["accepted_over_proposed"], bonus=st["bonus"], rounds=st["rounds"]))
    out["checks"] = checks
    save_json(OUT / "validate_real.json", out)


def stage_train(a):
    D.OUT.mkdir(parents=True, exist_ok=True)
    for m in a.methods:
        for s in a.seeds:
            log("=== train", m, s)
            D.train(m, s)


def stage_merge(a):
    for m in a.methods:
        for s in a.seeds:
            D.merge(m, s)


def stage_banks(a):
    tok = tokenizer()
    tgt, drf = load(MODEL_TARGET), load(MODEL_DRAFT)
    PE.OUT.mkdir(parents=True, exist_ok=True)
    if not (PE.OUT / "bank_exact_spec_original_gamma4.jsonl.gz").exists():
        PE.build_bank(tok, tgt, drf, "exact_spec_original_gamma4", "exact speculative sampler, original draft, gamma=4", "spec")
    del drf
    free_cuda()
    for name, path in draft_paths(a).items():
        if name == "original" or (PE.OUT / f"bank_own_{name}.jsonl.gz").exists():
            continue
        dm = load(MODEL_DRAFT, path)
        PE.build_bank(tok, None, dm, f"own_{name}", f"merged checkpoint {path}", "self")
        del dm
        free_cuda()


def stage_prefix(a):
    tok = tokenizer()
    tgt = load(MODEL_TARGET)
    drafts = {n: load(MODEL_DRAFT, p) for n, p in draft_paths(a).items()}
    rows = PE.load_fixed_banks()
    for f in sorted(PE.OUT.glob("bank_*.jsonl.gz")):
        rows += read_jsonl(f)
    t0 = time.time()
    m = PE.metrics_for_bank(tok, tgt, drafts, rows)
    write_jsonl(PE.OUT / "prefix_metrics.jsonl.gz", m)
    by_draft, by_pos, disp = PE.summarize(m)
    by_draft.to_csv(PE.OUT / "summary_by_bank_workload_draft.csv", index=False)
    by_pos.to_csv(PE.OUT / "summary_by_position.csv", index=False)
    disp.to_csv(PE.OUT / "seed_dispersion.csv")
    log("prefix metrics", len(m), f"{time.time() - t0:.0f}s")


@torch.no_grad()
def stage_bench(a):
    tok = tokenizer()
    eos = eos_ids(tok)
    tgt = load(MODEL_TARGET)
    prompts = test_prompts()
    if a.n_prompts:
        prompts = prompts[:a.n_prompts // 2] + prompts[60:60 + a.n_prompts // 2]
    path = OUT / "bench" / "per_prompt.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = {(r["draft"], r["gamma"], r["rep"], r["prompt_id"], r.get("fixed64", False)) for r in read_jsonl(path)} if path.exists() else set()
    dev = device()
    for name, p in draft_paths(a).items():
        drf = load(MODEL_DRAFT, p)
        # warm-up
        speculative_generate(tgt, drf, chat_ids(tok, "Hello"), 2, 8, torch.Generator(device=dev).manual_seed(0), eos)
        target_generate(tgt, chat_ids(tok, "Hello"), 8, torch.Generator(device=dev).manual_seed(0), eos)
        for gamma in (2, 4):
            for rep in range(a.reps):
                runs = [(pr, False) for pr in prompts]
                runs += [(pr, True) for pr in prompts if pr["domain"] == "math"][:24]   # fixed-64 throughput diagnostic
                for j, (pr, fixed) in enumerate(runs):
                    key = (name, gamma, rep, pr["id"], fixed)
                    if key in done:
                        continue
                    ids = chat_ids(tok, pr["text"])
                    seed = REF_SEED + 1000 * rep + j
                    order = ["spec", "target"] if (j + rep) % 2 == 0 else ["target", "spec"]      # counterbalanced
                    rec = dict(draft=name, gamma=gamma, rep=rep, prompt_id=pr["id"], workload=pr["workload"], fixed64=fixed,
                               order=order, prompt_len=len(ids))
                    for kind in order:
                        g = torch.Generator(device=dev).manual_seed(seed)
                        reset_peak()
                        sync(); t0 = time.perf_counter()
                        if kind == "spec":
                            out, st = speculative_generate(tgt, drf, ids, gamma, 64, g, eos, ignore_eos=fixed)
                        else:
                            out, st = target_generate(tgt, ids, 64, g, eos, ignore_eos=fixed)
                        sync(); wall = time.perf_counter() - t0
                        st.pop("accept_lengths", None) if kind == "target" else None
                        rec[kind] = dict(st, wall_s=wall, tok_per_s=len(out) / wall, peak_alloc_MiB=peak_mem()["peak_allocated_MiB"],
                                         n_out=len(out))
                    rec["throughput_ratio"] = rec["spec"]["tok_per_s"] / rec["target"]["tok_per_s"]
                    append_jsonl(path, rec)
                log(f"bench {name} gamma={gamma} rep={rep} done")
        del drf
        free_cuda()


@torch.no_grad()
def stage_costmodel(a):
    """c = draft single-step / target single-step decode cost; v_gamma = target forward of (gamma+1) new tokens /
    target single step; measured at several prompt (cache) lengths; plus unmerged-adapter wrapper overhead."""
    from transformers import DynamicCache
    tok = tokenizer()
    dev = device()
    tgt = load(MODEL_TARGET)
    drafts = draft_paths(a)
    res = dict(lengths=[64, 256, 512], reps=a.reps_cost)
    g = torch.Generator().manual_seed(REF_SEED)

    def step_cost(model, L, n_new):
        ids = torch.randint(3, min(30000, model.config.vocab_size), (1, L), generator=g).to(dev)
        c = DynamicCache()
        model(input_ids=ids, past_key_values=c, use_cache=True)
        nxt = torch.randint(3, min(30000, model.config.vocab_size), (1, n_new), generator=g).to(dev)

        def f():
            model(input_ids=nxt, past_key_values=c, use_cache=True)
            c.crop(L)
        return summarize_times(time_fn(f, reps=a.reps_cost, warmup=3))

    rows = []
    models = {"target": tgt, "original_draft": load(MODEL_DRAFT)}
    for L in res["lengths"]:
        for nm, m in models.items():
            for n_new in ((1, 3, 5) if nm == "target" else (1,)):
                rows.append(dict(model=nm, L=L, n_new=n_new, **step_cost(m, L, n_new)))
    if len(drafts) > 1:
        from peft import PeftModel
        name = [n for n in drafts if n != "original"][0]
        pm = PeftModel.from_pretrained(load(MODEL_DRAFT), D.OUT / name / "adapter").eval()
        merged = load(MODEL_DRAFT, drafts[name])
        for L in res["lengths"]:
            rows.append(dict(model=f"unmerged_adapter_{name}", L=L, n_new=1, **step_cost(pm, L, 1)))
            rows.append(dict(model=f"merged_{name}", L=L, n_new=1, **step_cost(merged, L, 1)))
    res["rows"] = rows
    save_json(OUT / "costmodel.json", res)
    log("cost model saved")


@torch.no_grad()
def stage_accuracy(a):
    """Standalone answer quality (temperature 1, top-p 1; caps 512 math / 32 short) of the target and every draft."""
    tok = tokenizer()
    eos = eos_ids(tok)
    prompts = test_prompts()
    if a.n_prompts:
        prompts = prompts[:a.n_prompts // 2] + prompts[60:60 + a.n_prompts // 2]
    path = OUT / "accuracy.jsonl"
    done = {(r["model"], r["prompt_id"]) for r in read_jsonl(path)} if path.exists() else set()
    models = {"target": (MODEL_TARGET, None), **{n: (MODEL_DRAFT, p) for n, p in draft_paths(a).items()}}
    for name, (base, p) in models.items():
        if all((name, pr["id"]) in done for pr in prompts):
            continue
        m = load(base, p)
        for dom, cap in (("math", 512), ("short", 32)):
            ps = [pr for pr in prompts if pr["domain"] == dom]
            for s in range(0, len(ps), a.acc_batch):
                batch = ps[s:s + a.acc_batch]
                gens = D.batched_sample(m, tok, batch, [cap] * len(batch), REF_SEED + s, eos)
                for pr, (_, r, fin) in zip(batch, gens):
                    text = tok.decode(r, skip_special_tokens=True)
                    append_jsonl(path, dict(model=name, prompt_id=pr["id"], workload=pr["workload"], cap=cap, finish=fin,
                                            n_tokens=len(r), output=text, **score(pr, text)))
        log("accuracy done", name)
        del m
        free_cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["toy", "validate", "train", "merge", "banks", "prefix", "bench", "costmodel",
                                      "accuracy", "analyze", "all"])
    ap.add_argument("--methods", nargs="+", default=METHODS)
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--n-prompts", type=int, default=None, help="bench on N prompts (half math, half short)")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--reps-cost", type=int, default=20)
    ap.add_argument("--acc-batch", type=int, default=16)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "env.json", env_record(dict(target=MODEL_TARGET, draft=MODEL_DRAFT)))
    stages = ["toy", "validate", "train", "merge", "banks", "prefix", "bench", "costmodel", "accuracy", "analyze"] \
        if a.stage == "all" else [a.stage]
    for s in stages:
        log("=== stage", s)
        if s == "analyze":
            from pa4.task3.analyze import analyze
            analyze(OUT)
        else:
            globals()[f"stage_{s}"](a)


if __name__ == "__main__":
    main()
