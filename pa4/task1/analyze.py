"""Task 1 analysis: summary table, paired bootstrap CIs, trade-off plots, sensitivity / allocation maps."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from pa4.common import load_json, log, paired_bootstrap, paired_bootstrap_ppl, save_json


def _load(out):
    conds = {}
    for f in sorted((out / "conditions").glob("*.json")):
        conds[f.stem] = load_json(f)
    return conds


def _hs_correct(rec, norm=False, n=None):
    per = rec["hellaswag"]["per_example"][:n] if n else rec["hellaswag"]["per_example"]
    k = "pred_norm" if norm else "pred"
    return np.array([p[k] == p["label"] for p in per], float)


def analyze(out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = _load(out)
    if "fp16" not in C:
        log("no baseline yet")
        return
    base = C["fp16"]
    rows = []
    for name, r in C.items():
        st = r.get("storage", {})
        row = dict(condition=name, method=r.get("method"), sparsity=st.get("achieved_sparsity"),
                   bits=r.get("bits"), total_MiB=st.get("total_MiB"),
                   eff_bits=st.get("effective_bits_incl_metadata"),
                   wiki_ppl=r["ppl_wikitext2"]["ppl"], wiki_nll=r["ppl_wikitext2"]["mean_nll"],
                   wiki_N=r["ppl_wikitext2"]["N"], c4_ppl=r["ppl_c4val"]["ppl"], c4_nll=r["ppl_c4val"]["mean_nll"],
                   c4_N=r["ppl_c4val"]["N"], hs_subset=r["hellaswag"]["subset"], hs_acc=r["hellaswag"]["acc"],
                   hs_acc_norm=r["hellaswag"]["acc_norm"])
        n = 512 if r["hellaswag"]["subset"] != "all_2000" else None
        row["d_wiki_ppl"] = row["wiki_ppl"] - base["ppl_wikitext2"]["ppl"]
        row["d_c4_ppl"] = row["c4_ppl"] - base["ppl_c4val"]["ppl"]
        row["d_hs_acc_pp"] = 100 * (_hs_correct(r, n=n).mean() - _hs_correct(base, n=n).mean())
        row["d_hs_accnorm_pp"] = 100 * (_hs_correct(r, True, n).mean() - _hs_correct(base, True, n).mean())
        res = r.get("resources", {})
        for k in ("prefill_512", "prefill_2048", "decode64_after_512_prefill"):
            if k in res:
                row[f"{k}_ms"] = 1000 * res[k]["mean"]
                row[f"{k}_peakMiB"] = res[k]["peak_allocated_MiB"]
        rows.append(row)
    with open(out / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k)
                                                  if k in rows[0] else 99))
        w.writeheader()
        w.writerows(rows)
    # paired bootstrap: P3 - P2 and Q3 - Q2 (and vs baseline)
    pairs = [("P3_s0.5", "P2_s0.5"), ("P3_s0.75", "P2_s0.75"), ("Q3_int4", "Q2_b4"), ("Q3_int3", "Q2_b3"),
             ("P2_s0.5", "P1_s0.5"), ("Q2_b4", "Q1_b4"), ("Q2_b3", "Q1_b3"), ("P2_2of4_s0.5", "P2_s0.5")]
    boots = {}
    for a, b in pairs:
        if a not in C or b not in C:
            continue
        A, B = C[a], C[b]
        n = min(len(A["hellaswag"]["per_example"]), len(B["hellaswag"]["per_example"]))
        d = {}
        for k in ("wikitext2", "c4val"):
            d[f"ppl_{k}"] = paired_bootstrap_ppl(A[f"ppl_{k}"]["per_window_nll"], A[f"ppl_{k}"]["per_window_n"],
                                                 B[f"ppl_{k}"]["per_window_nll"])
        d["hs_acc_pp"] = {k: (100 * v if k != "ci95" else [100 * x for x in v]) if k in ("estimate", "ci95") else v
                          for k, v in paired_bootstrap(_hs_correct(A, n=n), _hs_correct(B, n=n)).items()}
        d["hs_acc_norm_pp"] = {k: (100 * v if k != "ci95" else [100 * x for x in v]) if k in ("estimate", "ci95") else v
                               for k, v in paired_bootstrap(_hs_correct(A, True, n), _hs_correct(B, True, n)).items()}
        boots[f"{a} - {b}"] = d
    save_json(out / "bootstrap.json", boots)

    # ---- plots
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for tag, mk in (("P1", "o-"), ("P2", "s-"), ("P3", "^--")):
        pts = sorted([(C[n]["storage"]["achieved_sparsity"], C[n]["ppl_wikitext2"]["ppl"], C[n]["ppl_c4val"]["ppl"])
                      for n in C if n.startswith(tag + "_s")])
        if pts:
            x, y1, y2 = zip(*pts)
            ax[0].plot(x, y1, mk, label=f"{tag} WikiText-2")
            ax[0].plot(x, y2, mk, alpha=.5, label=f"{tag} C4-val")
    ax[0].axhline(base["ppl_wikitext2"]["ppl"], color="k", lw=.8, ls=":")
    ax[0].set(yscale="log", xlabel="achieved eligible-weight sparsity", ylabel="perplexity (log)",
              title="Pruning (N=50,000 scored tokens per suite)")
    ax[0].legend(fontsize=7)
    for tag, mk in (("Q1", "o-"), ("Q2", "s-"), ("Q3", "^")):
        pts = sorted([(C[n]["storage"]["total_MiB"], C[n]["ppl_wikitext2"]["ppl"]) for n in C if n.startswith(tag + "_")])
        if pts:
            x, y = zip(*pts)
            ax[1].plot(x, y, mk, label=tag)
    ax[1].axhline(base["ppl_wikitext2"]["ppl"], color="k", lw=.8, ls=":")
    ax[1].set(yscale="log", xlabel="packed model bytes incl. metadata + FP16 non-eligible (MiB)",
              ylabel="WikiText-2 perplexity (log)", title="Weight quantization")
    ax[1].legend(fontsize=7)
    # calibration error vs held-out quality
    xs, ys, labs = [], [], []
    for n, r in C.items():
        pp = r.get("per_projection")
        if not pp:
            continue
        key = "calib_group_rel_out_err" if "calib_group_rel_out_err" in pp[0] else "calib_rel_out_err"
        if key not in pp[0]:
            continue
        xs.append(np.mean([p[key] for p in pp]))
        ys.append(r["ppl_wikitext2"]["mean_nll"] - base["ppl_wikitext2"]["mean_nll"])
        labs.append(n)
    ax[2].scatter(xs, ys)
    for x, y, l in zip(xs, ys, labs):
        ax[2].annotate(l, (x, y), fontsize=6)
    ax[2].set(xscale="log", yscale="symlog", xlabel="mean calibration relative output error (per projection)",
              ylabel="Δ WikiText-2 mean NLL vs FP16 (nats)", title="Calibration criterion vs held-out")
    if len(xs) > 2:
        from scipy.stats import spearmanr
        rho = spearmanr(xs, ys)
        save_json(out / "calib_vs_heldout_spearman.json", dict(rho=rho.statistic, p=rho.pvalue, n=len(xs), conditions=labs))
    fig.tight_layout()
    fig.savefig(out / "fig_tradeoffs.png", dpi=160)
    plt.close(fig)

    # sensitivity + allocation maps
    sp = out / "p3_sensitivity.json"
    if sp.exists():
        sens = load_json(sp)["records"]
        projs = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        nb = max(r["block"] for r in sens) + 1
        panels = [("owl", "OWL outlier ratio"), ("err@0.5", "log10 rel. err, isolated Wanda 50%")]
        for n in ("P3_s0.5", "P3_s0.75"):
            if n in C:
                panels.append((n, f"{n} allocated sparsity"))
        fig, axs = plt.subplots(1, len(panels), figsize=(4 * len(panels), 5))
        for a_, (k, t) in zip(np.atleast_1d(axs), panels):
            M = np.zeros((nb, 7))
            for r in sens:
                j = projs.index(r["proj"])
                if k in C:
                    M[r["block"], j] = C[k]["allocation"]["sparsity_per_unit"][r["unit"]]
                elif k.startswith("err"):
                    M[r["block"], j] = np.log10(r[k] + 1e-12)
                else:
                    M[r["block"], j] = r[k]
            im = a_.imshow(M, aspect="auto", cmap="viridis")
            a_.set(xticks=range(7), title=t, ylabel="block")
            a_.set_xticklabels([p.replace("_proj", "") for p in projs], rotation=45)
            plt.colorbar(im, ax=a_)
        fig.tight_layout()
        fig.savefig(out / "fig_p3_sensitivity_allocation.png", dpi=160)
        plt.close(fig)
    sp = out / "awq_search_summary.json"
    if sp.exists():
        tab = load_json(sp)["table"]
        groups = ["qkv", "o", "gateup", "down"]
        nb = max(t["block"] for t in tab) + 1
        panels = [(3, "log10 AWQ rel. err @3 bit")]
        for n in ("Q3_int4", "Q3_int3"):
            if n in C:
                panels.append((n, f"{n} bits"))
        fig, axs = plt.subplots(1, len(panels), figsize=(4 * len(panels), 5))
        for a_, (k, t) in zip(np.atleast_1d(axs), panels):
            M = np.zeros((nb, 4))
            if isinstance(k, int):
                for r in tab:
                    if r["bits"] == k:
                        M[r["block"], groups.index(r["group"])] = np.log10(r["err"] + 1e-12)
            else:
                for u, b in C[k]["bit_assignment"].items():
                    i, g = u.split(".")
                    M[int(i), groups.index(g)] = b
            im = a_.imshow(M, aspect="auto", cmap="magma")
            a_.set(xticks=range(4), title=t, ylabel="block")
            a_.set_xticklabels(groups)
            plt.colorbar(im, ax=a_)
        fig.tight_layout()
        fig.savefig(out / "fig_q3_sensitivity_bits.png", dpi=160)
        plt.close(fig)

    # qualitative: fixed HellaSwag cases (first 8 diagnostic ids where any 50%/INT3 condition flips vs FP16)
    show = [n for n in ("fp16", "P1_s0.5", "P2_s0.5", "P3_s0.5", "Q1_b3", "Q2_b3", "Q3_int3") if n in C]
    qual = []
    for j in range(min(512, len(base["hellaswag"]["per_example"]))):
        preds = {n: C[n]["hellaswag"]["per_example"][j]["pred_norm"] for n in show}
        if len(set(preds.values())) > 1:
            qual.append(dict(order=base["hellaswag"]["per_example"][j]["order"],
                             label=base["hellaswag"]["per_example"][j]["label"], pred_norm=preds,
                             ll_norm={n: C[n]["hellaswag"]["per_example"][j]["ll_norm"] for n in show}))
        if len(qual) >= 8:
            break
    save_json(out / "qualitative_hellaswag.json", dict(selection="first 8 of the 512 diagnostic IDs (in manifest "
                                                       "order) where acc_norm predictions disagree across the listed "
                                                       "conditions", cases=qual))
    log("task1 analysis written to", out)
