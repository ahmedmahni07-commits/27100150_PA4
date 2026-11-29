"""Task 2A: correctness + benchmark of dense, tiled online-softmax, and PyTorch SDPA causal attention.
B=2, H=4, d=64, L in {256..8192}, FP16/FP32, 10 warmed-up synchronised reps.
    python scripts/task2a_attention.py [--lengths ...] [--reps 10]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from pa4.common import RESULTS, REF_SEED, device, env_record, free_cuda, log, peak_mem, reset_peak, save_json, \
    summarize_times, time_fn
from pa4.task2.attention_ops import dense_causal, detect_sdpa_backend, sdpa_causal, tiled_causal

OUT = RESULTS / "task2" / "A"


def make(L, dtype, B=2, H=4, d=64, seed=REF_SEED, scale=1.0):
    g = torch.Generator(device="cpu").manual_seed(seed + L)
    q, k, v = (torch.randn(B, H, L, d, generator=g) for _ in range(3))
    q = q * scale
    return [t.to(device(), dtype).requires_grad_(True) for t in (q, k, v)]


def profiled_kernel(q, k, v):
    try:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            sdpa_causal(q, k, v)
            torch.cuda.synchronize()
        names = [e.key for e in prof.key_averages()]
        lower = " ".join(names).lower()
        kind = "flash" if "flash" in lower else "efficient" if ("fmha" in lower or "efficient" in lower or "mem_eff" in lower) \
            else "cudnn" if "cudnn" in lower else "math"
        return kind, [n for n in names if any(s in n.lower() for s in ("flash", "fmha", "attention", "cudnn", "gemm"))][:6]
    except Exception as e:
        return None, [str(e)]


IMPLS = {"dense": dense_causal, "tiled": tiled_causal, "sdpa": sdpa_causal}


def errors(fn, L, dtype, ref_out, ref_grads, q, k, v, go):
    out = fn(q, k, v)
    out.backward(go.to(out.dtype))
    e = dict(out_max_abs=float((out.float() - ref_out).abs().max()),
             out_rel_fro=float((out.float() - ref_out).norm() / ref_out.norm()))
    for nm, t, rg in zip("qkv", (q, k, v), ref_grads):
        e[f"d{nm}_max_abs"] = float((t.grad.float() - rg).abs().max())
        e[f"d{nm}_rel_fro"] = float((t.grad.float() - rg).norm() / rg.norm())
        t.grad = None
    e["finite"] = bool(torch.isfinite(out).all())
    return e


def correctness(L, dtypes, max_ref_L):
    """Compare every impl/dtype to the FP32 dense reference (outputs and gradients)."""
    res = []
    if L > max_ref_L:
        return res
    q32, k32, v32 = make(L, torch.float32)
    go = torch.randn_like(q32).detach()
    ref = dense_causal(q32, k32, v32)
    ref.backward(go)
    ref_out, ref_grads = ref.detach().float(), [t.grad.detach().float() for t in (q32, k32, v32)]
    del ref
    for dt in dtypes:
        for name, fn in IMPLS.items():
            q, k, v = make(L, dt)
            try:
                e = errors(fn, L, dt, ref_out, ref_grads, q, k, v, go)
                res.append(dict(L=L, dtype=str(dt), impl=name, **e))
            except torch.cuda.OutOfMemoryError:
                res.append(dict(L=L, dtype=str(dt), impl=name, status="OOM"))
            free_cuda()
    return res


def causality_and_edges():
    """Perturb future keys/values: outputs at earlier positions must not change. Plus extreme-score inputs."""
    out = []
    L = 256
    for name, fn in IMPLS.items():
        q, k, v = [t.detach() for t in make(L, torch.float32)]
        o1 = fn(q, k, v)
        k2, v2 = k.clone(), v.clone()
        k2[:, :, 128:] += 100 * torch.randn_like(k2[:, :, 128:])
        v2[:, :, 128:] += 100 * torch.randn_like(v2[:, :, 128:])
        o2 = fn(q, k2, v2)
        out.append(dict(test="future_perturbation", impl=name, max_change_before_128=float((o1[:, :, :128] - o2[:, :, :128]).abs().max()),
                        changed_after=float((o1[:, :, 128:] - o2[:, :, 128:]).abs().max())))
        for dt in (torch.float32, torch.float16):
            q, k, v = [t.detach() for t in make(L, dt, scale=30.0)]       # extreme scores (|s| ~ 1e2..1e3)
            try:
                o = fn(q, k, v)
                ref = dense_causal(q.float(), k.float(), v.float())
                out.append(dict(test="extreme_scores_x30", impl=name, dtype=str(dt), finite=bool(torch.isfinite(o).all()),
                                max_abs_err_vs_fp32=float((o.float() - ref).abs().max())))
            except Exception as e:
                out.append(dict(test="extreme_scores_x30", impl=name, dtype=str(dt), error=str(e)[:200]))
    # tile-size invariance for the tiled implementation
    q, k, v = [t.detach() for t in make(512, torch.float32)]
    ref = dense_causal(q, k, v)
    for qt, kt in ((32, 32), (64, 128), (128, 64), (256, 256), (512, 512), (100, 37)):
        o = tiled_causal(q, k, v, qt, kt)
        out.append(dict(test="tile_sizes", q_tile=qt, k_tile=kt, max_abs_err=float((o - ref).abs().max())))
    return out


def benchmark(L, dt, reps, backward):
    rows = []
    for name, fn in IMPLS.items():
        q, k, v = make(L, dt)
        go = torch.randn_like(q).detach()
        row = dict(L=L, dtype=str(dt), impl=name, mode="fwd+bwd" if backward else "fwd")
        try:
            if backward:
                def run():
                    for t in (q, k, v):
                        t.grad = None
                    fn(q, k, v).backward(go)
            else:
                def run():
                    with torch.no_grad():
                        fn(q, k, v)
            reset_peak()
            base = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
            ts = time_fn(run, reps=reps, warmup=3)
            row.update(summarize_times(ts))
            row.update(peak_mem())
            if torch.cuda.is_available():
                row["peak_above_inputs_MiB"] = (torch.cuda.max_memory_allocated() - base) / 2**20
            row["status"] = "ok"
        except torch.cuda.OutOfMemoryError:
            row["status"] = "OOM"
        except RuntimeError as e:
            row["status"] = f"error: {str(e)[:150]}"
        rows.append(row)
        del q, k, v
        free_cuda()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", nargs="+", type=int, default=[256, 512, 1024, 2048, 4096, 8192])
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--max-ref-L", type=int, default=4096, help="largest L for the FP32 dense reference comparison")
    ap.add_argument("--max-dense-bench-L", type=int, default=8192)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    dtypes = [torch.float32, torch.float16] if torch.cuda.is_available() else [torch.float32]
    save_json(OUT / "env.json", env_record(dict(B=2, H=4, d=64, reps=a.reps)))
    # backend table
    bt = []
    for dt in dtypes:
        q, k, v = make(1024, dt)
        default, status = detect_sdpa_backend(q, k, v)
        prof = profiled_kernel(q, k, v) if torch.cuda.is_available() else (None, [])
        bt.append(dict(dtype=str(dt), first_supported_in_priority=default, profiled_default=prof[0],
                       profiled_kernels=prof[1], per_backend=status))
    save_json(OUT / "sdpa_backends.json", bt)
    log("backends", bt)
    save_json(OUT / "causality_edge_tests.json", causality_and_edges())
    corr = []
    for L in a.lengths:
        corr += correctness(L, dtypes, a.max_ref_L)
        log("correctness", L)
    save_json(OUT / "correctness.json", corr)
    bench = []
    for L in a.lengths:
        for dt in dtypes:
            for bw in (False, True):
                rows = benchmark(L, dt, a.reps, bw)
                if L > a.max_dense_bench_L:
                    rows = [r for r in rows if r["impl"] != "dense"]
                bench += rows
                log(L, dt, "bwd" if bw else "fwd", [(r["impl"], r.get("mean"), r["status"]) for r in rows])
    save_json(OUT / "benchmark.json", bench)
    plot(bench)


def plot(bench):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for impl in IMPLS:
        for dt in sorted({r["dtype"] for r in bench}):
            for mode, ls in (("fwd", "-"), ("fwd+bwd", "--")):
                pts = [(r["L"], r["mean"] * 1000, r.get("peak_above_inputs_MiB", r.get("peak_allocated_MiB")))
                       for r in bench if r["impl"] == impl and r["dtype"] == dt and r["mode"] == mode and r["status"] == "ok"]
                if not pts:
                    continue
                x, t, m = zip(*pts)
                lab = f"{impl} {dt.replace('torch.', '')} {mode}"
                ax[0].plot(x, t, ls, marker="o", label=lab)
                if m[0] is not None:
                    ax[1].plot(x, m, ls, marker="o", label=lab)
    ax[0].set(xscale="log", yscale="log", xlabel="sequence length L", ylabel="latency (ms, mean of 10)",
              title="B=2,H=4,d=64")
    ax[1].set(xscale="log", yscale="log", xlabel="sequence length L", ylabel="peak allocated above inputs (MiB)")
    ax[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "fig_attention_bench.png", dpi=160)


if __name__ == "__main__":
    main()
