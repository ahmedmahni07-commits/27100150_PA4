"""Task 2C analysis: matched-budget table, breakdowns, paired bootstrap, systems costs, aligned examples."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from pa4.common import load_json, log, paired_bootstrap, read_jsonl, save_json

METHODS = ["fp16", "evict_sink_recent", "evict_question", "int4_tokenwise", "int4_channelK_tokenV", "hybrid_q_int2"]
PAIRS = [("evict_question", "evict_sink_recent"), ("int4_channelK_tokenV", "int4_tokenwise"),
         ("hybrid_q_int2", "evict_question"), ("hybrid_q_int2", "int4_channelK_tokenV")] + \
        [(m, "fp16") for m in METHODS[1:]]


def analyze(out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = read_jsonl(out / "per_prompt.jsonl")
    if not P:
        return
    ref_ok = np.array([p["methods"]["fp16"]["correct"] for p in P])

    def col(m, k, sub=None):
        return np.array([(p["methods"][m].get(k, np.nan) if sub is None else p["methods"][m].get(sub, {}).get(k, np.nan))
                         for p in P], float)

    table = []
    for m in METHODS:
        acc = col(m, "correct")
        row = dict(method=m, n=len(P), acc=float(acc.mean()),
                   acc_given_ref_correct=float(acc[ref_ok].mean()) if ref_ok.any() else None,
                   gold_nll=float(np.nanmean(col(m, "gold_nll"))), kl_from_fp16=float(np.nanmean(col(m, "kl_from_fp16"))),
                   evidence_retained=float(np.nanmean(col(m, "evidence_retained"))) if m.startswith(("evict", "hybrid")) else None,
                   fraction_of_fp16_bytes=float(np.nanmean(col(m, "fraction_of_fp16"))),
                   all_within_budget=bool(all(p["methods"][m]["within_budget"] for p in P)),
                   mean_bytes=float(np.nanmean(col(m, "bytes"))), K_rel_mse=float(np.nanmean(col(m, "K_rel_mse", "recon"))),
                   V_rel_mse=float(np.nanmean(col(m, "V_rel_mse", "recon"))),
                   compress_ms=1000 * float(np.nanmean(col(m, "compress_s"))), decode_ms=1000 * float(np.nanmean(col(m, "decode_s"))),
                   decode_ms_per_token=1000 * float(np.nanmean(col(m, "decode_s") / col(m, "decode_tokens"))),
                   decode_peak_MiB=float(np.nanmean(col(m, "decode_peak_MiB"))),
                   live_cache_bytes_total=float(np.nanmean(col(m, "live_cache_bytes_total"))))
        table.append(row)
    shared = dict(prefill_ms=1000 * float(np.mean([p["shared_timing"]["prefill_s"] for p in P])),
                  question_scoring_ms=1000 * float(np.mean([p["shared_timing"]["scoring_s"] for p in P])),
                  prefill_peak_MiB=float(np.nanmean(np.array([p["prefill_peak_MiB"] for p in P], float))),
                  mean_L_ctx={str(L): float(np.mean([p["L_ctx"] for p in P if p["target_tokens"] == L])) for L in (2048, 4096)})
    with open(out / "matched_budget_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    boots = {}
    for a, b in PAIRS:
        boots[f"{a} - {b}"] = {k: (100 * v if k == "estimate" else [100 * x for x in v] if k == "ci95" else v)
                               for k, v in paired_bootstrap(col(a, "correct"), col(b, "correct"), n_boot=2000).items()}
        boots[f"{a} - {b}"]["unit"] = "percentage points of exact-match accuracy"
    # breakdowns
    br = {}
    for fac in ("target_tokens", "position", "distractors"):
        br[fac] = {}
        for lev in sorted({p[fac] for p in P}, key=str):
            idx = np.array([p[fac] == lev for p in P])
            br[fac][str(lev)] = {m: dict(acc=float(col(m, "correct")[idx].mean()), n=int(idx.sum()),
                                         evidence=float(np.nanmean(col(m, "evidence_retained")[idx])) if m.startswith(("evict", "hybrid")) else None,
                                         kl=float(np.nanmean(col(m, "kl_from_fp16")[idx]))) for m in METHODS}
    save_json(out / "summary.json", dict(table=table, shared=shared, bootstrap=boots, breakdowns=br,
                                         note="cells have 10 prompts each: descriptive only"))
    # figure
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    for ax, fac in zip(axs, ("target_tokens", "position", "distractors")):
        levs = list(br[fac])
        x = np.arange(len(levs))
        wdt = 0.13
        for j, m in enumerate(METHODS):
            ax.bar(x + (j - 2.5) * wdt, [br[fac][l][m]["acc"] for l in levs], wdt, label=m)
        ax.set(xticks=x, xticklabels=levs, title=f"exact-match by {fac}", ylim=(0, 1.05), ylabel="accuracy")
    axs[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(out / "fig_kv_breakdowns.png", dpi=160)
    plt.close(fig)
    # aligned generations: first 2 prompts per context length where methods disagree
    ex = []
    for L in (2048, 4096):
        for p in P:
            if p["target_tokens"] != L:
                continue
            if len({p["methods"][m]["correct"] for m in METHODS}) > 1:
                ex.append(dict(id=p["id"], gold=p["gold"], evidence_tokens=p.get("evidence_tokens"),
                               outputs={m: p["methods"][m]["output"] for m in METHODS},
                               evidence_retained={m: p["methods"][m].get("evidence_retained") for m in METHODS},
                               kept_idx_sample={m: p["methods"][m].get("kept_idx_sample") for m in METHODS}))
            if sum(e["id"].startswith(f"KV-{L}") for e in ex) >= 2:
                break
    save_json(out / "aligned_examples.json", dict(selection="first two prompts (file order) per context length where "
                                                  "methods disagree on correctness", examples=ex))
    log("task2C analysis written")
