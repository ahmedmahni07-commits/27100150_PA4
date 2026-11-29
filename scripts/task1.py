"""Task 1 driver: model compression (pruning + weight quantization) of Qwen2.5-1.5B (base).

Stages (run in order; each saves to results/task1/):
  python scripts/task1.py baseline      # FP16 reference: PPL x2, HellaSwag 2000, resources, storage, tests
  python scripts/task1.py stats         # one calibration statistics pass (128 x 512 C4), cached to disk
  python scripts/task1.py prune         # P1, P2 @ {.25,.5,.75}; 2:4 diagnostic; P3 sensitivity, dev selection, P3 @ {.5,.75}
  python scripts/task1.py quant         # Q1, Q2 @ {8,4,3}; Q3 dev selection + Q3 @ INT4/INT3 budgets
  python scripts/task1.py analyze       # summary table, paired bootstrap CIs, plots
Useful flags: --hs-n N (override HellaSwag size for smoke tests), --ppl-windows N, --skip-resources.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from pa4.common import RESULTS, REF_SEED, env_record, free_cuda, load_json, log, save_json, set_seed
from pa4.task1 import evaluate as E
from pa4.task1 import prune as P
from pa4.task1 import quant as Q
from pa4.task1.calib import load_calib, stats_pass

OUT = RESULTS / "task1"
COND = OUT / "conditions"
FULL_HS = {"fp16", "P1_s0.5", "P2_s0.5", "P3_s0.5", "Q1_b4", "Q2_b4", "Q3_int4", "Q1_b3", "Q2_b3", "Q3_int3"}


class Ctx:
    def __init__(self, args):
        set_seed(REF_SEED)
        self.args = args
        self.model, self.tok = E.load_model()
        E.test_enumeration(self.model)
        self.census = E.parameter_census(self.model)
        log("loaded; census", self.census)
        self.snap = E.snapshot(self.model)
        self.wins = {k: E.load_windows(k) for k in ("wikitext2", "c4val")}
        if args.ppl_windows:
            self.wins = {k: v[:args.ppl_windows] for k, v in self.wins.items()}
        self.hs = E.load_hellaswag(args.hs_n)
        self.dev_ids, self.dev_rows = load_calib("development")

    def reset(self):
        E.restore(self.model, self.snap)
        free_cuda()

    @torch.no_grad()
    def dev_ppl(self):
        """Development-set (32 x 512 C4 train) perplexity, used ONLY for P3/Q3 candidate selection."""
        wins = [dict(token_ids=r.tolist(), score_target_offsets=[1, len(r)]) for r in self.dev_ids]
        return E.perplexity(self.model, wins)["ppl"]

    def evaluate(self, name, extra):
        n_hs = None if name in FULL_HS else 512
        hs = self.hs if n_hs is None else self.hs[:n_hs]
        t = time.time()
        rec = dict(condition=name, **extra)
        for k, w in self.wins.items():
            rec[f"ppl_{k}"] = E.perplexity(self.model, w)
        rec["hellaswag"] = E.hellaswag(self.model, self.tok, hs)
        rec["hellaswag"]["subset"] = "all_2000" if n_hs is None else "first_512_diagnostic"
        if not self.args.skip_resources:
            rec["resources"] = E.resources(self.model)
        rec["eval_seconds"] = time.time() - t
        save_json(COND / f"{name}.json", rec)
        log(f"{name}: wiki {rec['ppl_wikitext2']['ppl']:.3f} c4 {rec['ppl_c4val']['ppl']:.3f} "
            f"hs acc {rec['hellaswag']['acc']:.4f} acc_norm {rec['hellaswag']['acc_norm']:.4f}")
        return rec


def load_stats():
    return torch.load(OUT / "calib_stats.pt", weights_only=False)


# ------------------------------------------------------------------ stages
@torch.no_grad()
def stage_baseline(c):
    save_json(OUT / "env.json", env_record(dict(model=E.MODEL_BASE, census=c.census, dtype="float16",
                                                attn_implementation="sdpa", seed=REF_SEED,
                                                hellaswag_format=E.HELLASWAG_FORMAT)))
    st = E.storage_report(c.model, c.census, "fp16")
    c.evaluate("fp16", dict(method="fp16", storage=st))


def stage_stats(c):
    ids, rows = load_calib("calibration")
    t = time.time()
    stats = stats_pass(c.model, ids)
    dt = time.time() - t
    torch.save(stats, OUT / "calib_stats.pt")
    save_json(OUT / "calib_meta.json", dict(calibration_source_rows=rows, development_source_rows=c.dev_rows,
                                            n_seq=len(ids), seq_len=ids.shape[1], stats_pass_seconds=dt,
                                            token_subsample_per_seq=8, subsample_seed=REF_SEED))
    log(f"stats pass {dt:.1f}s")


@torch.no_grad()
def stage_prune(c):
    stats = load_stats()
    meta = load_json(OUT / "calib_meta.json")
    # P1 / P2
    for kind, tag in (("magnitude", "P1"), ("wanda", "P2")):
        for s in (0.25, 0.5, 0.75):
            c.reset()
            overlap = mask_overlap(c.model, stats, s) if kind == "wanda" else None
            t = time.time()
            recs = P.apply_pruning(c.model, stats, kind, s=s)
            ct = time.time() - t
            st = E.storage_report(c.model, c.census, "sparse")
            st["dense_fp16_total_bytes"] = E.dense_fp16_bytes(c.census)
            extra = dict(method=tag, kind=kind, target_sparsity=s, per_projection=recs, storage=st,
                         compression_seconds=ct, calibration_seconds=meta["stats_pass_seconds"] if kind == "wanda" else 0)
            if overlap is not None:
                extra["magnitude_vs_wanda_mask"] = overlap
            c.evaluate(f"{tag}_s{s}", extra)
    # 2:4 structured diagnostic
    c.reset()
    recs = P.apply_pruning(c.model, stats, "wanda", two_four=True)
    st = E.storage_report(c.model, c.census, "sparse")
    c.evaluate("P2_2of4_s0.5", dict(method="P2-2:4", kind="wanda", target_sparsity=0.5, per_projection=recs,
                                    storage=st, note="2:4 quality/representation study only; no sparse-tensor-core claim"))
    # P3: sensitivity probe + dev selection
    c.reset()
    t = time.time()
    sens = P.pruning_sensitivity(c.model, stats)
    sens_t = time.time() - t
    save_json(OUT / "p3_sensitivity.json", dict(records=sens, seconds=sens_t, owl_M=5.0))
    grid = [(m, lam, u) for m in c.args.p3_measures for lam in c.args.p3_lams for u in c.args.p3_units]
    for s in (0.5, 0.75):
        Z = P.uniform_zero_count(c.model, s)
        cands = []
        t = time.time()
        for (m, lam, u) in grid:
            c.reset()
            alloc, info = P.allocate_sparsity(sens, s, m, lam, u, exact_zeros=Z)
            P.apply_pruning(c.model, stats, "wanda", alloc=alloc)
            dp = c.dev_ppl()
            cands.append(dict(measure=m, lam=lam, unit=u, dev_ppl=dp))
            log(f"  P3 cand s={s} {m} lam={lam} {u}: dev ppl {dp:.3f}")
        # uniform Wanda reference on dev (lam=0), for reporting only
        c.reset()
        P.apply_pruning(c.model, stats, "wanda", s=s)
        uni_dev = c.dev_ppl()
        sel_t = time.time() - t
        best = min(cands, key=lambda d: d["dev_ppl"])
        c.reset()
        alloc, info = P.allocate_sparsity(sens, s, best["measure"], best["lam"], best["unit"], exact_zeros=Z)
        recs = P.apply_pruning(c.model, stats, "wanda", alloc=alloc)
        zeros = sum(r["numel"] - r["nnz"] for r in recs)
        assert zeros == Z, (zeros, Z)
        st = E.storage_report(c.model, c.census, "sparse")
        c.evaluate(f"P3_s{s}", dict(method="P3", kind="wanda", target_sparsity=s, selected=best, candidates=cands,
                                    uniform_wanda_dev_ppl=uni_dev, allocation=info, per_projection=recs,
                                    storage=st, matched_zero_check=dict(zeros=zeros, P1_P2_zeros=Z, equal=zeros == Z),
                                    selection_seconds=sel_t, sensitivity_seconds=sens_t,
                                    selection_rule="lowest 32x512 C4-train development perplexity"))


@torch.no_grad()
def mask_overlap(model, stats, s):
    """RQ1 diagnostic on the unchanged weights: per projection, the fraction of Wanda-pruned weights that
    magnitude pruning would also prune, Spearman-like agreement of the two scores, and input-norm spread."""
    out = []
    for name, lin in E.eligible_linears(model):
        i = int(name.split(".")[1])
        short = name.split(".")[-1]
        cn = stats[i][P.INPUT_OF[short]]["col_norm"].to(lin.weight.device)
        W = lin.weight.data
        km = P.mask_rows(P.score(W, "magnitude"), P.uniform_row_counts(*W.shape, s).to(W.device))
        kw = P.mask_rows(P.score(W, "wanda", cn), P.uniform_row_counts(*W.shape, s).to(W.device))
        pw = ~kw
        out.append(dict(unit=name, block=i, proj=short,
                        pruned_overlap=float((pw & ~km).sum() / pw.sum().clamp_min(1)),
                        col_norm_max_over_median=float(cn.max() / cn.median().clamp_min(1e-8))))
    return out


@torch.no_grad()
def stage_quant(c):
    stats = load_stats()
    meta = load_json(OUT / "calib_meta.json")
    # packing verification on one real matrix per bit width
    c.reset()
    W = c.model.model.layers[0].mlp.down_proj.weight.data
    pack = [Q.verify_packing(W, b) for b in Q.ALLOWED_BITS]
    save_json(OUT / "packing_check.json", pack)
    # Q1
    for b in (8, 4, 3):
        c.reset()
        t = time.time()
        bm = {n: b for n, _ in E.eligible_linears(c.model)}
        recs = Q.apply_uniform(c.model, bm, stats)
        st = E.storage_report(c.model, c.census, "quant", bits_map=bm)
        c.evaluate(f"Q1_b{b}", dict(method="Q1", bits=b, per_projection=recs, storage=st,
                                    compression_seconds=time.time() - t))
    # AWQ search for all allowed bits (shared by Q2 and Q3)
    c.reset()
    t = time.time()
    search = Q.awq_search(c.model, stats, grid=tuple(c.args.awq_grid))
    awq_t = time.time() - t
    torch.save(search, OUT / "awq_search.pt")
    save_json(OUT / "awq_search_summary.json", dict(
        seconds=awq_t, grid=c.args.awq_grid,
        table=[dict(block=i, group=g, bits=b, alpha=search[i][g][b]["alpha"], err=search[i][g][b]["err"],
                    err_q1=search[i][g][b]["err_q1"]) for i in search for g in search[i] for b in search[i][g]]))
    # FP rescaling equivalence check (before any rounding)
    c.reset()
    ids = load_calib("calibration", 2)[0].to(E.device())
    ref = c.model(input_ids=ids).logits.float()
    Q.apply_awq_scales(c.model, search, {(i, g): 4 for i in search for g in Q.SCALE_GROUPS})
    scaled = c.model(input_ids=ids).logits.float()
    eq = dict(max_abs_logit_diff=float((ref - scaled).abs().max()), mean_abs_logit_diff=float((ref - scaled).abs().mean()),
              argmax_agreement=float((ref.argmax(-1) == scaled.argmax(-1)).float().mean()))
    save_json(OUT / "awq_fp_equivalence.json", eq)
    log("AWQ FP rescaling check", eq)
    # Q2
    budgets = {}
    for b in (8, 4, 3):
        c.reset()
        t = time.time()
        gb = {(i, g): b for i in search for g in Q.SCALE_GROUPS}
        extra = Q.apply_awq_scales(c.model, search, gb)
        bm = Q.bits_map_from_groups(c.model, gb)
        recs = Q.apply_uniform(c.model, bm, None)
        recs = add_group_errors(recs, search, gb)
        st = E.storage_report(c.model, c.census, "quant", bits_map=bm, extra_fp16_elems=extra)
        budgets[b] = st["eligible_bytes"]
        c.evaluate(f"Q2_b{b}", dict(method="Q2", bits=b, per_projection=recs, storage=st,
                                    compression_seconds=time.time() - t, awq_search_seconds=awq_t,
                                    calibration_seconds=meta["stats_pass_seconds"]))
    # Q3
    gbytes = Q.group_bytes(c.model, Q.ALLOWED_BITS)
    numel = {u: gbytes[u][8] for u in gbytes}  # 8-bit payload ~ numel
    for tag, b in (("int4", 4), ("int3", 3)):
        extra_bytes = 2 * sum(l.self_attn.o_proj.weight.shape[1] for l in c.model.model.layers)
        budget = budgets[b] - extra_bytes
        cands = []
        t = time.time()
        for obj in c.args.q3_objectives:
            alloc, used = Q.allocate_bits(search, gbytes, budget, objective=obj, numel=numel)
            c.reset()
            Q.apply_awq_scales(c.model, search, alloc)
            Q.apply_uniform(c.model, Q.bits_map_from_groups(c.model, alloc))
            dp = c.dev_ppl()
            cands.append(dict(objective=obj, dev_ppl=dp, used_bytes=used))
            log(f"  Q3 cand {tag} {obj}: dev ppl {dp:.3f}")
        c.reset()
        gb = {(i, g): b for i in search for g in Q.SCALE_GROUPS}
        Q.apply_awq_scales(c.model, search, gb)
        Q.apply_uniform(c.model, Q.bits_map_from_groups(c.model, gb))
        uni_dev = c.dev_ppl()
        sel_t = time.time() - t
        best = min(cands, key=lambda d: d["dev_ppl"])
        alloc, used = Q.allocate_bits(search, gbytes, budget, objective=best["objective"], numel=numel)
        c.reset()
        extra = Q.apply_awq_scales(c.model, search, alloc)
        bm = Q.bits_map_from_groups(c.model, alloc)
        recs = add_group_errors(Q.apply_uniform(c.model, bm, None), search, alloc)
        st = E.storage_report(c.model, c.census, "quant", bits_map=bm, extra_fp16_elems=extra)
        assert st["eligible_bytes"] <= budgets[b], (st["eligible_bytes"], budgets[b])
        c.evaluate(f"Q3_{tag}", dict(method="Q3", budget_of=f"Q2_b{b}", budget_bytes=budgets[b], storage=st,
                                     bit_assignment={f"{k[0]}.{k[1]}": v for k, v in alloc.items()},
                                     candidates=cands, selected=best, uniform_q2_dev_ppl=uni_dev,
                                     per_projection=recs, selection_seconds=sel_t,
                                     selection_rule="lowest 32x512 C4-train development perplexity",
                                     matched_budget_check=dict(used=st["eligible_bytes"], budget=budgets[b],
                                                               ok=st["eligible_bytes"] <= budgets[b])))


def add_group_errors(recs, search, gb):
    for r in recs:
        i = int(r["unit"].split(".")[1])
        g = Q.group_of(r["unit"].split(".")[-1])
        r["calib_group_rel_out_err"] = search[i][g][gb[(i, g)]]["err"]
        r["alpha"] = search[i][g][gb[(i, g)]]["alpha"]
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["baseline", "stats", "prune", "quant", "analyze", "all"])
    ap.add_argument("--hs-n", type=int, default=None)
    ap.add_argument("--ppl-windows", type=int, default=None)
    ap.add_argument("--skip-resources", action="store_true")
    ap.add_argument("--p3-measures", nargs="+", default=["owl", "err"])
    ap.add_argument("--p3-lams", nargs="+", type=float, default=[0.08, 0.16])
    ap.add_argument("--p3-units", nargs="+", default=["projection"])
    ap.add_argument("--q3-objectives", nargs="+", default=["rel", "weighted"])
    ap.add_argument("--awq-grid", nargs="+", type=float, default=list(Q.DEFAULT_GRID))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage == "analyze":
        from pa4.task1.analyze import analyze
        return analyze(OUT)
    c = Ctx(a)
    stages = ["baseline", "stats", "prune", "quant"] if a.stage == "all" else [a.stage]
    for s in stages:
        log("=== stage", s)
        globals()[f"stage_{s}"](c)
    if a.stage == "all":
        from pa4.task1.analyze import analyze
        analyze(OUT)


if __name__ == "__main__":
    main()
