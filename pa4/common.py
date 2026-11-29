"""Shared helpers for all PA4 tasks: paths, seeding, environment records, CUDA timing,
JSON/JSONL result IO and paired bootstrap intervals."""
from __future__ import annotations

import gzip
import json
import os
import platform
import random
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

REF_SEED = 6304
REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("PA4_DATA", REPO_ROOT.parent / "atml-pa4-datasets" / "data"))
RESULTS = Path(os.environ.get("PA4_RESULTS", REPO_ROOT / "results"))

MODEL_BASE = "Qwen/Qwen2.5-1.5B"
MODEL_TARGET = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_DRAFT = "Qwen/Qwen2.5-0.5B-Instruct"


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = REF_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_revision(key: str):
    """Commit SHA recorded by the data repo's setup_data.py (data/local_source_revisions.json)."""
    lock = DATA_ROOT / "local_source_revisions.json"
    if lock.exists():
        return json.loads(lock.read_text())["revisions"].get(key)
    return None


def revision_for(model_name: str):
    key = {MODEL_BASE: "model_base", MODEL_TARGET: "model_target", MODEL_DRAFT: "model_draft"}.get(model_name)
    return model_revision(key) if key else None


def env_record(extra: dict | None = None) -> dict:
    import transformers
    rec = dict(
        python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        capability=list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else None,
        time=time.strftime("%Y-%m-%d %H:%M:%S"),
    )
    try:
        import huggingface_hub
        rec["huggingface_hub"] = huggingface_hub.__version__
    except Exception:
        pass
    try:
        import peft
        rec["peft"] = peft.__version__
    except Exception:
        pass
    lock = DATA_ROOT / "local_source_revisions.json"
    if lock.exists():
        rec["source_revisions"] = json.loads(lock.read_text())["revisions"]
    if extra:
        rec.update(extra)
    return rec


# ---------------------------------------------------------------- IO
def read_jsonl(path):
    path = Path(path)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "rt", encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if path.suffix == ".gz" else open
    with op(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=_json_default) + "\n")


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if torch.is_tensor(o):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default))


def load_json(path):
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------- timing / memory
def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


@contextmanager
def timer(store: dict, key: str):
    sync()
    t = time.perf_counter()
    yield
    sync()
    store[key] = store.get(key, 0.0) + time.perf_counter() - t


def time_fn(fn, reps=5, warmup=2):
    """Warm up, then time `reps` CUDA-synchronised calls. Returns list of seconds."""
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(reps):
        sync()
        t = time.perf_counter()
        fn()
        sync()
        out.append(time.perf_counter() - t)
    return out


def summarize_times(ts):
    a = np.asarray(ts, dtype=float)
    return dict(unit="s", n=len(a), mean=float(a.mean()), std=float(a.std(ddof=1)) if len(a) > 1 else 0.0,
                median=float(np.median(a)), min=float(a.min()), max=float(a.max()))


def reset_peak():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def peak_mem():
    if not torch.cuda.is_available():
        return dict(peak_allocated_MiB=None, peak_reserved_MiB=None)
    return dict(peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
                peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20)


def free_cuda():
    import gc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- statistics
def paired_bootstrap(a, b=None, n_boot=2000, seed=REF_SEED, stat=np.mean):
    """95% percentile CI of stat(a) - stat(b) by resampling paired indices (b optional)."""
    a = np.asarray(a, dtype=float)
    rng = np.random.default_rng(seed)
    n = len(a)
    idx = rng.integers(0, n, size=(n_boot, n))
    if b is None:
        est = stat(a)
        boots = np.array([stat(a[i]) for i in idx])
    else:
        b = np.asarray(b, dtype=float)
        est = stat(a) - stat(b)
        boots = np.array([stat(a[i]) - stat(b[i]) for i in idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(estimate=float(est), ci95=[float(lo), float(hi)], n=n, n_boot=n_boot)


def paired_bootstrap_ppl(nll_a, ntok, nll_b=None, n_boot=2000, seed=REF_SEED):
    """Window-level bootstrap for perplexity: resample whole windows, pool token NLL, then exponentiate.
    nll_* are per-window *summed* NLL; ntok per-window scored tokens."""
    nll_a = np.asarray(nll_a, float)
    ntok = np.asarray(ntok, float)
    rng = np.random.default_rng(seed)
    n = len(nll_a)
    idx = rng.integers(0, n, size=(n_boot, n))
    ppl = lambda s, t: np.exp(s.sum(-1) / t.sum(-1))
    if nll_b is None:
        est = float(np.exp(nll_a.sum() / ntok.sum()))
        boots = ppl(nll_a[idx], ntok[idx])
    else:
        nll_b = np.asarray(nll_b, float)
        est = float(np.exp(nll_a.sum() / ntok.sum()) - np.exp(nll_b.sum() / ntok.sum()))
        boots = ppl(nll_a[idx], ntok[idx]) - ppl(nll_b[idx], ntok[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(estimate=est, ci95=[float(lo), float(hi)], n_windows=n, n_boot=n_boot)


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)
