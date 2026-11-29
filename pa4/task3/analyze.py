"""Task 3 analysis: sampler correctness, distillation curves/costs, prefix-bank alignment, speculative
execution (acceptance, work, time decomposition), cost model vs measured speedup, accuracy, amortisation."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from pa4.common import load_json, log, paired_bootstrap, read_jsonl, save_json


def _alpha_breakeven(gamma, c, v):
    f = lambda a: 1 + sum(a ** j for j in range(1, gamma + 1)) - (gamma * c + v)
    if f(1.0) <= 0:
        return None
    if f(0.0) > 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if f(m) <= 0 else (lo, m)
    return hi


def analyze(out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    S = {}
    # ---- distillation
    runs = sorted((out / "distill").glob("*_seed*/train_summary.json"))
    dist = []
    fig, ax = plt.subplots(1, 1, figsize=(6, 4))
    for r in runs:
        sm = load_json(r)
        ups = read_jsonl(r.parent / "updates.jsonl")
        cum = np.cumsum([u["tokens"] for u in ups])
        ax.plot(cum, [u["loss_per_token"] for u in ups], lw=.8, label=f"{sm['method']} s{sm['seed']}")
        mc = r.parent / "merge_check.json"
        dist.append(dict(method=sm["method"], seed=sm["seed"], updates=sm["updates"], skipped=sm["skipped_updates"],
                         **{f"tokens_{k}": v for k, v in sm["scored_tokens"].items()}, **sm["cost_seconds"],
                         train_loop_wall_s=sm["train_loop_wall_s"], trainable=sm["trainable_params"],
                         total=sm["total_params_with_adapters"], peak_MiB=sm["peak"]["peak_allocated_MiB"],
                         merge_s=load_json(mc)["merge_seconds"] if mc.exists() else None,
                         merge_max_abs_logit=load_json(mc)["max_abs_logit_diff"] if mc.exists() else None))
    ax.set(xlabel="cumulative teacher-scored response tokens", ylabel="forward KL per token (update mean)", yscale="log")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "fig_distill_curves.png", dpi=160)
    plt.close(fig)
    if dist:
        pd.DataFrame(dist).to_csv(out / "distill_summary.csv", index=False)
    S["distill"] = dist
    # ---- prefix banks
    pm = out / "prefix" / "prefix_metrics.jsonl.gz"
    if pm.exists():
        df = pd.DataFrame(read_jsonl(pm))
        piv = df.groupby(["bank", "workload", "draft"])["exp_accept"].mean().unstack("draft")
        piv.to_csv(out / "prefix" / "exp_accept_pivot.csv")
        # consistency: teacher vs exact-speculative bank (same target law) for the original draft
        from scipy.stats import mannwhitneyu
        cons = {}
        common = set(df[df.bank == "teacher"].prompt_id) & set(df[df.bank == "exact_spec_original_gamma4"].prompt_id)
        dc = df[df.prompt_id.isin(common) & (df.draft == "original")]
        for metric in ("tv", "fwd_kl", "position"):
            a = dc[dc.bank == "teacher"][metric]
            b = dc[dc.bank == "exact_spec_original_gamma4"][metric]
            if len(a) and len(b):
                t = mannwhitneyu(a, b)
                cons[metric] = dict(teacher_mean=float(a.mean()), spec_mean=float(b.mean()), mw_p=float(t.pvalue),
                                    n=[len(a), len(b)])
        S["bank_consistency"] = cons
        fig, axs = plt.subplots(1, 3, figsize=(16, 4), sharey=True)
        for ax, wl in zip(axs, ["math", "short_familiar", "short_shifted"]):
            sub = df[df.workload == wl].groupby(["bank", "draft"])["exp_accept"].mean().unstack("draft")
            sub.plot.bar(ax=ax, legend=wl == "math")
            ax.set(title=f"E[accept]=1-TV, {wl}", ylabel="mean over saved positions")
        fig.tight_layout()
        fig.savefig(out / "fig_prefix_alignment.png", dpi=160)
        plt.close(fig)
    # ---- bench
    bp = out / "bench" / "per_prompt.jsonl"
    cm = out / "costmodel.json"
    if bp.exists():
        B = read_jsonl(bp)
        rows = []
        for r in B:
            s, t = r["spec"], r["target"]
            tt = s["time"]
            rows.append(dict(draft=r["draft"], gamma=r["gamma"], rep=r["rep"], prompt_id=r["prompt_id"], workload=r["workload"],
                             fixed64=r["fixed64"], acc_exam=s["accepted_over_examined"], acc_prop=s["accepted_over_proposed"],
                             mean_acc_prefix=s["mean_accepted_prefix"], tpt=s["target_passes_per_token"],
                             draft_passes=s["draft_passes"], n_out=s["n_out"], eos=s["finish"] == "eos",
                             spec_tps=s["tok_per_s"], tgt_tps=t["tok_per_s"], ratio=r["throughput_ratio"],
                             spec_wall=s["wall_s"], tgt_wall=t["wall_s"], spec_peak=s["peak_alloc_MiB"], tgt_peak=t["peak_alloc_MiB"],
                             t_prefill=tt.get("prefill", 0), t_draft=tt.get("draft", 0), t_verify=tt.get("verify", 0),
                             t_accept=tt.get("accept", 0), t_rollback=tt.get("rollback", 0),
                             t_host_other=s["wall_s"] - sum(tt.values())))
        df = pd.DataFrame(rows)
        df.to_csv(out / "bench" / "per_prompt_flat.csv", index=False)
        main = df[~df.fixed64]
        agg = main.groupby(["draft", "gamma", "workload"]).mean(numeric_only=True)
        agg.to_csv(out / "bench" / "summary_by_draft_gamma_workload.csv")
        main.groupby(["draft", "gamma"]).mean(numeric_only=True).to_csv(out / "bench" / "summary_by_draft_gamma.csv")
        df[df.fixed64].groupby(["draft", "gamma"]).mean(numeric_only=True).to_csv(out / "bench" / "summary_fixed64_math.csv")
        # output-length bins
        main = main.assign(len_bin=pd.cut(main.n_out, [0, 16, 32, 63, 64], labels=["1-16", "17-32", "33-63", "64(cap)"]))
        main.groupby(["draft", "gamma", "len_bin"], observed=True)[["acc_exam", "ratio", "tpt"]].mean().to_csv(out / "bench" / "summary_by_length.csv")
        # paired bootstrap over prompts: each distilled draft vs original, per gamma (mean over reps per prompt)
        boots = {}
        per = main.groupby(["draft", "gamma", "prompt_id"]).mean(numeric_only=True).reset_index()
        for gamma in sorted(per.gamma.unique()):
            base = per[(per.draft == "original") & (per.gamma == gamma)].set_index("prompt_id")
            boots[f"original_vs_target_logratio_g{gamma}"] = paired_bootstrap(np.log(base.ratio.values))
            for d in per.draft.unique():
                if d == "original":
                    continue
                x = per[(per.draft == d) & (per.gamma == gamma)].set_index("prompt_id").reindex(base.index)
                boots[f"{d}-original_g{gamma}_acc_exam"] = paired_bootstrap(x.acc_exam.values, base.acc_exam.values)
                boots[f"{d}-original_g{gamma}_log_throughput_ratio"] = paired_bootstrap(np.log(x.ratio.values), np.log(base.ratio.values))
                boots[f"{d}_vs_target_logratio_g{gamma}"] = paired_bootstrap(np.log(x.ratio.values))
        S["bench_bootstrap"] = boots
        # cost model vs measured speedup
        if cm.exists():
            C = load_json(cm)["rows"]
            cdf = pd.DataFrame(C)
            t1 = cdf[(cdf.model == "target") & (cdf.n_new == 1)].set_index("L")["median"]
            d1 = cdf[(cdf.model == "original_draft")].set_index("L")["median"]
            proj = []
            for gamma in sorted(main.gamma.unique()):
                tv = cdf[(cdf.model == "target") & (cdf.n_new == gamma + 1)].set_index("L")["median"]
                for L in t1.index:
                    c = float(d1[L] / t1[L])
                    v = float(tv[L] / t1[L]) if L in tv.index else None
                    for d in main.draft.unique():
                        sub = main[(main.draft == d) & (main.gamma == gamma)]
                        alpha = float(sub.acc_exam.mean())
                        Shat = (1 + sum(alpha ** j for j in range(1, gamma + 1))) / (gamma * c + v) if v else None
                        proj.append(dict(draft=d, gamma=int(gamma), cache_len=int(L), c=c, v_gamma=v, alpha=alpha,
                                         S_hat=Shat, S_measured=float(np.exp(np.log(sub.ratio).mean())),
                                         alpha_breakeven=_alpha_breakeven(int(gamma), c, v) if v else None))
            pd.DataFrame(proj).to_csv(out / "bench" / "costmodel_vs_measured.csv", index=False)
            S["costmodel"] = proj
        # amortisation of distillation cost
        am = []
        for d in dist:
            name = f"{d['method']}_seed{d['seed']}"
            for gamma in sorted(main.gamma.unique()):
                o = main[(main.draft == "original") & (main.gamma == gamma)].spec_wall.mean()
                x = main[(main.draft == name) & (main.gamma == gamma)].spec_wall.mean()
                cost = d["teacher_generation_s"] + d["teacher_scoring_and_student_update_s"] + d["student_rollout_s"] + (d["merge_s"] or 0)
                saved = o - x
                am.append(dict(draft=name, gamma=int(gamma), train_cost_s=cost, saving_per_request_s_vs_original=float(saved),
                               requests_to_break_even=float(cost / saved) if saved > 0 else None))
        S["amortisation"] = am
        # expected (prefix bank, teacher law) vs measured acceptance
        if pm.exists():
            pdf = pd.DataFrame(read_jsonl(pm))
            exp = pdf[pdf.bank == "teacher"].groupby("draft").exp_accept.mean()
            meas = main.groupby(["draft", "gamma"]).acc_exam.mean().unstack("gamma")
            j = meas.join(exp.rename("expected_1_minus_TV_teacher_bank"))
            j.to_csv(out / "bench" / "expected_vs_measured_acceptance.csv")
        # time decomposition figure
        dec = main.groupby(["draft", "gamma"])[["t_prefill", "t_draft", "t_verify", "t_accept", "t_rollback", "t_host_other"]].mean()
        ax = dec.plot.bar(stacked=True, figsize=(10, 4))
        ax.set(ylabel="seconds per request (mean)", title="Speculative request time decomposition (64-token cap, EOS-aware)")
        plt.tight_layout()
        plt.savefig(out / "fig_spec_time_decomposition.png", dpi=160)
        plt.close()
    # ---- accuracy
    ap = out / "accuracy.jsonl"
    if ap.exists():
        A = pd.DataFrame(read_jsonl(ap))
        acc = A.groupby(["model", "workload"]).agg(correct=("correct", "mean"), n=("correct", "size"),
                                                   truncated=("finish", lambda s: float((s == "length").mean())))
        if "format_compliant" in A:
            acc = acc.join(A.groupby(["model", "workload"]).format_compliant.mean())
        if "extractable" in A:
            acc = acc.join(A.groupby(["model", "workload"]).extractable.mean())
        acc.to_csv(out / "accuracy_summary.csv")
    tp = out / "toy_chi2.json"
    if tp.exists():
        T = load_json(tp)
        S["toy"] = dict(correct=[dict(gamma=r["gamma"], chi2=r["chi2"], p=r["p_value"]) for r in T["correct"]],
                        negative=dict(chi2=T["negative_control"]["chi2"], p=T["negative_control"]["p_value"]), unit=T["unit"])
    save_json(out / "summary.json", S)
    log("task3 analysis written")
