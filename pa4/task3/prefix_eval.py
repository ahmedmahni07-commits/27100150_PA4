"""Task 3 common-prefix distribution comparison (forward KL, reverse KL, TV, greedy agreement, 1-TV) on the
fixed teacher / original-draft banks, the exact-speculative consistency bank, and each trained student's own
frozen rollout bank."""
from __future__ import annotations

import random

import numpy as np
import torch

from pa4.common import DATA_ROOT, REF_SEED, RESULTS, device, log, read_jsonl, write_jsonl
from pa4.task3.data import chat_ids, eos_ids, test_prompts
from pa4.task3.specdec import speculative_generate, target_generate

OUT = RESULTS / "task3" / "prefix"
BINS = [(1, 16, 8), (17, 32, 8), (33, 64, 16), (65, 192, 16)]


def positions_for(pid, bank, seq_len):
    rng = random.Random(f"PA4-banks-v1:6304:{pid}:{bank}")
    pos = []
    for lo, hi, n in BINS:
        cand = list(range(lo, min(hi, seq_len) + 1))
        pos.extend(sorted(rng.sample(cand, min(n, len(cand)))))
    return pos


def bank_rows(bank, prompt, seq, seed, producer):
    return [dict(prompt_id=prompt["id"], domain=prompt["domain"], workload=prompt["workload"], bank=bank, position=p,
                 prompt=prompt["text"], response_prefix_token_ids=seq[:p - 1], source_length=len(seq),
                 source_generation_seed=seed, producer=producer) for p in positions_for(prompt["id"], bank, len(seq))]


@torch.no_grad()
def build_bank(tok, target, draft, bank, producer, mode, gamma=4, max_new=192):
    """mode 'spec': exact speculative sampling (target law); mode 'self': sampling from `draft` alone."""
    rows = []
    eos = eos_ids(tok)
    for j, p in enumerate(test_prompts()):
        seed = REF_SEED + 10007 * j + (777 if mode == "spec" else 999)
        gen = torch.Generator(device=device()).manual_seed(seed)
        ids = chat_ids(tok, p["text"])
        if mode == "spec":
            seq, _ = speculative_generate(target, draft, ids, gamma, max_new, gen, eos, timing=False)
        else:
            seq, _ = target_generate(draft, ids, max_new, gen, eos, timing=False)
        rows += bank_rows(bank, p, seq, seed, producer)
    write_jsonl(OUT / f"bank_{bank}.jsonl.gz", rows)
    log("bank", bank, len(rows))
    return rows


def load_fixed_banks():
    rows = read_jsonl(DATA_ROOT / "prefix_banks" / "prefix_banks_locked.jsonl.gz")
    wl = {p["id"]: p["workload"] for p in test_prompts()}
    for r in rows:
        r["workload"] = wl[r["prompt_id"]]
    return rows


@torch.no_grad()
def metrics_for_bank(tok, target, drafts: dict, rows):
    """One forward per (bank, prompt) on the longest saved prefix; all saved positions of that prompt are read
    from the same logits (verified to be prefixes of one sequence)."""
    dev = device()
    out = []
    groups = {}
    for r in rows:
        groups.setdefault((r["bank"], r["prompt_id"]), []).append(r)
    for (bank, pid), rs in groups.items():
        rs = sorted(rs, key=lambda r: r["position"])
        longest = rs[-1]["response_prefix_token_ids"]
        ok = all(longest[:len(r["response_prefix_token_ids"])] == r["response_prefix_token_ids"] for r in rs)
        prompt_ids = chat_ids(tok, rs[0]["prompt"])
        sets = [(longest, rs)] if ok else [(r["response_prefix_token_ids"], [r]) for r in rs]
        for seq, sub in sets:
            x = torch.tensor([prompt_ids + seq], device=dev)
            P = len(prompt_ids)
            idx = torch.tensor([P + r["position"] - 2 if ok else P + len(seq) - 1 for r in sub], device=dev)
            pt = torch.softmax(target(input_ids=x).logits[0, idx].float(), -1)
            lpt = torch.log(pt.clamp_min(1e-30))
            for name, dm in drafts.items():
                q = torch.softmax(dm(input_ids=x).logits[0, idx].float(), -1)
                V = min(pt.shape[-1], q.shape[-1])
                p_, q_ = pt[:, :V], q[:, :V]
                lq = torch.log(q_.clamp_min(1e-30))
                fkl = (p_ * (lpt[:, :V] - lq)).sum(-1)
                rkl = (q_ * (lq - lpt[:, :V])).sum(-1)
                tv = 0.5 * (p_ - q_).abs().sum(-1)
                agree = (p_.argmax(-1) == q_.argmax(-1)).float()
                for r, a, b, c, d in zip(sub, fkl.tolist(), rkl.tolist(), tv.tolist(), agree.tolist()):
                    out.append(dict(bank=bank, prompt_id=pid, position=r["position"], domain=r["domain"],
                                    workload=r["workload"], draft=name, fwd_kl=a, rev_kl=b, tv=c, greedy_agree=d,
                                    exp_accept=1 - c, producer=r.get("producer", bank)))
    return out


def summarize(rows):
    import pandas as pd
    df = pd.DataFrame(rows)
    df["pos_bin"] = pd.cut(df["position"], [0, 16, 32, 64, 192], labels=["1-16", "17-32", "33-64", "65-192"])
    df["seed"] = df["draft"].str.extract(r"seed(\d+)")
    df["method"] = df["draft"].str.replace(r"_seed\d+", "", regex=True)
    cols = ["fwd_kl", "rev_kl", "tv", "greedy_agree", "exp_accept"]
    by_draft = df.groupby(["bank", "workload", "draft"])[cols].mean().reset_index()
    by_pos = df.groupby(["bank", "pos_bin", "draft"], observed=True)[cols].mean().reset_index()
    seed_disp = df.groupby(["bank", "workload", "method", "seed"])[cols].mean().groupby(["bank", "workload", "method"]).agg(["mean", "std"])
    return by_draft, by_pos, seed_disp
