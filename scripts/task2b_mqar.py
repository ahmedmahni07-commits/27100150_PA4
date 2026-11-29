"""Task 2B: MQAR associative recall with dense / sliding-window / dilated / linear attention (+ B3 intervention).
    python scripts/task2b_mqar.py streams                 # pre-generate fixed training streams (CPU, parallel)
    python scripts/task2b_mqar.py train [--only NAME ...] [--seeds 6304 6305 6306]
    python scripts/task2b_mqar.py sweep                   # forward-only kernel sweep T in {256,1024,4096,8192}
    python scripts/task2b_mqar.py analyze
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import torch.nn.functional as F

from pa4.common import DATA_ROOT, RESULTS, device, env_record, free_cuda, load_json, log, peak_mem, read_jsonl, \
    reset_peak, save_json, set_seed, summarize_times, time_fn
from pa4.task2.mqar_model import LinearAttention, MQARModel, SoftmaxAttention, head_masks, n_params, theoretical_costs

OUT = RESULTS / "task2" / "B"
UPDATES = int(os.environ.get("PA4_MQAR_UPDATES", 4500))  # override only for smoke tests
BATCH, WARMUP, PEAK_LR, FINAL_FRAC = 32, 200, 8e-4, 0.15
CKPTS = (500, 1000, 1500, 2000, 3000, 4500)
SEEDS = (6304, 6305, 6306)
BINS = [(0, 32), (32, 64), (64, 128), (128, 256)]

# name -> (attention kind, train K, train regime, group)
CONFIGS = {
    **{f"dense_mixed_K{k}": ("dense", k, "mixed", "B1") for k in (4, 8, 16)},
    "dense_near_K16": ("dense", 16, "near", "B1"),
    **{f"window_near_K{k}": ("window", k, "near", "B1") for k in (4, 8, 16)},
    "window_mixed_K16": ("window", 16, "mixed", "B1"),
    **{f"linear_mixed_K{k}": ("linear", k, "mixed", "B2") for k in (4, 8, 16)},
    **{f"dilated_mixed_K{k}": ("dilated", k, "mixed", "B2") for k in (4, 16)},
    # B3 intervention (default): local W=64 + global access to the first G=32 positions (Longformer-style
    # global tokens). Same parameters as the window model; only the mask changes. See README for the
    # pre-registered prediction and the development-selection rule.
    "B3_localglobal_mixed_K16": ("localglobal", 16, "mixed", "B3"),
}


def gen_module():
    spec = importlib.util.spec_from_file_location("mqar_generator", DATA_ROOT.parent / "scripts" / "mqar_generator.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _gen(args):
    k, regime, lo, hi = args
    g = gen_module()
    toks, qp, ans, src = [], [], [], []
    for i in range(lo, hi):
        ex = g.make_example("train", k, regime, i)
        toks.append(ex["tokens"]); qp.append(ex["query_positions"]); ans.append(ex["answer_ids"])
        src.append(ex["source_positions"])
    return np.array(toks, np.uint8), np.array(qp, np.int16), np.array(ans, np.uint8), np.array(src, np.int16)


def stream_path(k, regime):
    return OUT / "streams" / f"train_{regime}_K{k}.npz"


def make_streams(n=UPDATES * BATCH, procs=None):
    need = sorted({(c[1], c[2]) for c in CONFIGS.values()})
    for k, regime in need:
        p = stream_path(k, regime)
        if p.exists():
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        t = time.time()
        chunks = [(k, regime, s, min(s + 4000, n)) for s in range(0, n, 4000)]
        with Pool(procs) as pool:
            parts = pool.map(_gen, chunks)
        arr = [np.concatenate(x) for x in zip(*parts)]
        np.savez_compressed(p, tokens=arr[0], qpos=arr[1], ans=arr[2], src=arr[3])
        log(f"stream K={k} {regime}: {n} examples in {time.time() - t:.0f}s")


def load_split(name):
    rows = read_jsonl(DATA_ROOT / "mqar" / f"mqar_{name}.jsonl.gz")
    cells = {}
    for r in rows:
        cells.setdefault((r["K"], r["regime"]), []).append(r)
    out = {}
    for key, rs in cells.items():
        out[key] = dict(tokens=torch.tensor([r["tokens"] for r in rs]), qpos=torch.tensor([r["query_positions"] for r in rs]),
                        ans=torch.tensor([r["answer_ids"] for r in rs]), dist=torch.tensor([r["distances"] for r in rs]),
                        src=torch.tensor([r["source_positions"] for r in rs]), ids=[r["id"] for r in rs])
    return out


def lr_at(step):
    if step < WARMUP:
        return PEAK_LR * (step + 1) / WARMUP
    frac = (step - WARMUP) / max(1, UPDATES - WARMUP)
    return PEAK_LR * (1 - (1 - FINAL_FRAC) * frac)


def qloss(logits, qpos, ans):
    g = torch.gather(logits, 1, qpos[..., None].expand(-1, -1, logits.shape[-1]))
    return F.cross_entropy(g.reshape(-1, g.shape[-1]).float(), ans.reshape(-1))


@torch.no_grad()
def evaluate(model, split, bs=256):
    model.eval()
    dev = device()
    res = {}
    for (k, regime), d in split.items():
        correct, loss = [], 0.0
        for s in range(0, len(d["tokens"]), bs):
            tk = d["tokens"][s:s + bs].to(dev)
            qp, an = d["qpos"][s:s + bs].to(dev), d["ans"][s:s + bs].to(dev)
            lg = model(tk)
            g = torch.gather(lg, 1, qp[..., None].expand(-1, -1, lg.shape[-1]))
            loss += F.cross_entropy(g.reshape(-1, g.shape[-1]).float(), an.reshape(-1), reduction="sum").item()
            correct.append((g.argmax(-1) == an).cpu())
        c = torch.cat(correct)
        dist = d["dist"]
        cell = dict(acc=float(c.float().mean()), loss=loss / c.numel(), n_queries=int(c.numel()), n_seq=len(d["tokens"]),
                    chance_label=1 / 64, chance_present=1 / k)
        cell["bins"] = {f"[{lo},{hi})": dict(acc=float(c[(dist >= lo) & (dist < hi)].float().mean()) if ((dist >= lo) & (dist < hi)).any() else None,
                                             n=int(((dist >= lo) & (dist < hi)).sum())) for lo, hi in BINS}
        res[f"K{k}_{regime}"] = cell
    model.train()
    return res


def train_one(name, seed, dev_split, test_split):
    kind, K, regime, group = CONFIGS[name]
    run_dir = OUT / "runs" / f"{name}_seed{seed}"
    if (run_dir / "final.json").exists():
        log("skip (done)", name, seed)
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    dev = device()
    model = MQARModel(kind).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK_LR, weight_decay=0.01)
    st = np.load(stream_path(K, regime))
    perm = np.random.default_rng(seed).permutation(len(st["tokens"]))
    tok, qpos, ans = (torch.from_numpy(st[x].astype(np.int64)) for x in ("tokens", "qpos", "ans"))
    curve, ckpt_evals = [], {}
    reset_peak()
    t0 = time.time()
    for step in range(UPDATES):
        idx = perm[step * BATCH:(step + 1) * BATCH]
        x, qp, an = tok[idx].to(dev), qpos[idx].to(dev), ans[idx].to(dev)
        for gopt in opt.param_groups:
            gopt["lr"] = lr_at(step)
        loss = qloss(model(x), qp, an)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % 25 == 0 or step == UPDATES - 1:
            curve.append(dict(step=step + 1, loss=loss.item(), lr=lr_at(step), grad_norm=gn.item()))
        if step + 1 in CKPTS:
            ev = evaluate(model, {k: v for k, v in dev_split.items() if k[0] == K})
            ckpt_evals[step + 1] = ev
            log(f"{name} s{seed} step {step + 1} loss {float(loss):.3f} dev " +
                " ".join(f"{k}:{v['acc']:.3f}" for k, v in ev.items()))
    train_time = time.time() - t0
    mem = peak_mem()
    torch.save(model.state_dict(), run_dir / "final.pt")
    t1 = time.time()
    test = evaluate(model, test_split)
    eval_time = time.time() - t1
    rec = dict(name=name, kind=kind, train_K=K, train_regime=regime, group=group, seed=seed, params=n_params(model),
               curve=curve, dev_checkpoints=ckpt_evals, test=test, train_seconds=train_time, test_eval_seconds=eval_time,
               train_peak=mem, theoretical=theoretical_costs(kind))
    if kind == "dense":                                   # train-vs-test mask control
        model.set_test_mask("window")
        rec["test_with_W64_mask_at_test_only"] = evaluate(model, test_split)
        model.set_test_mask(None)
    save_json(run_dir / "final.json", rec)
    del model, opt
    free_cuda()


@torch.no_grad()
def sweep(reps=10):
    """Forward-only operator sweep (one attention layer, random inputs), isolating kernel execution."""
    dev = device()
    B, d = 1, 128
    rows = []
    for T in (256, 1024, 4096, 8192):
        x = torch.randn(B, T, d, device=dev)
        for kind in ("dense", "window", "dilated", "localglobal", "linear"):
            torch.manual_seed(0)
            op = (LinearAttention(d, 4) if kind == "linear" else SoftmaxAttention(d, 4, kind)).to(dev).eval()
            r = dict(T=T, kind=kind, impl="cumsum prefix states (B,H,T,dh,dh) materialised" if kind == "linear"
                     else "SDPA with explicit dense (H,T,T) boolean mask")
            try:
                reset_peak()
                ts = time_fn(lambda: op(x), reps=reps, warmup=3)
                r.update(summarize_times(ts) | peak_mem() | dict(status="ok"))
            except torch.cuda.OutOfMemoryError:
                r["status"] = "OOM"
            if kind != "linear":
                m = head_masks(kind, T)
                r["attended_pairs"] = int(m.sum())
                r["dense_mask_bytes"] = m.numel()
            else:
                r["state_bytes_fp32"] = 4 * (32 * 32 + 32) * 4
                r["prefix_tensor_bytes_fp32"] = B * 4 * T * 32 * 32 * 4
            rows.append(r)
            free_cuda()
        # equivalence of cumsum vs recurrent linear attention at T=256
        if T == 256:
            op = LinearAttention(d, 4).to(dev).eval()
            rows.append(dict(T=T, kind="linear", check="cumsum_vs_recurrent_max_abs",
                             value=float((op(x) - op.recurrent(x)).abs().max())))
    save_json(OUT / "forward_sweep.json", rows)
    log("sweep done")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["streams", "train", "sweep", "analyze", "all"])
    ap.add_argument("--only", nargs="+", default=None)
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--procs", type=int, default=None)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage in ("streams", "all"):
        make_streams(procs=a.procs)
    if a.stage in ("train", "all"):
        save_json(OUT / "env.json", env_record(dict(updates=UPDATES, batch=BATCH, peak_lr=PEAK_LR, warmup=WARMUP,
                                                    final_lr_frac=FINAL_FRAC, ckpts=CKPTS, configs=CONFIGS)))
        dev_split, test_split = load_split("development"), load_split("test")
        names = a.only or list(CONFIGS)
        for name in names:
            for seed in a.seeds:
                train_one(name, seed, dev_split, test_split)
    if a.stage in ("sweep", "all"):
        sweep()
    if a.stage in ("analyze", "all"):
        from pa4.task2.analyze_b import analyze
        analyze(OUT)


if __name__ == "__main__":
    main()
