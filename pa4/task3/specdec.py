"""Task 3: exact speculative sampling (Leviathan et al. 2023) with KV-cache rollback, plus target-only sampling.

Invariant: each model's DynamicCache holds a prefix seq[:c] of the emitted sequence; before every forward the
model is fed seq[c:] (>= 1 token), so the last emitted token is never "lost". After verification both caches
are cropped to (old length + accepted proposals), which represents exactly the returned continuation."""
from __future__ import annotations

import time

import torch

from pa4.common import sync


def probs_from_logits(logits, temperature=1.0):
    return torch.softmax(logits.float() / temperature, dim=-1)


def sample(p, gen):
    return int(torch.multinomial(p, 1, generator=gen))


def verify(p_rows, q_rows, drafts, gen, residual="exact"):
    """Accept/reject g proposals. p_rows: (g+1, V) target probs at the g proposal positions + bonus position;
    q_rows: (g, V) draft probs; drafts: list of g token ids. Returns (n_accepted, next_token, rejected: bool).
    residual='exact' samples from norm([p - q]+); residual='p' is the deliberately WRONG negative control."""
    g = len(drafts)
    for j in range(g):
        x = drafts[j]
        px, qx = float(p_rows[j, x]), float(q_rows[j, x])
        a = 1.0 if qx <= 0 else min(1.0, px / qx)
        u = float(torch.rand((), generator=gen, device=gen.device))
        if u < a:
            continue
        if residual == "p":
            return j, sample(p_rows[j], gen), True
        r = torch.clamp(p_rows[j] - q_rows[j], min=0)
        s = r.sum()
        r = p_rows[j] if float(s) <= 0 else r / s
        return j, sample(r, gen), True
    return g, sample(p_rows[g], gen), False


class _Clock:
    def __init__(self, on=True):
        self.on, self.t = on, {}

    def __call__(self, key):
        clk = self

        class C:
            def __enter__(s):
                if clk.on:
                    sync()
                s.t0 = time.perf_counter()

            def __exit__(s, *a):
                if clk.on:
                    sync()
                clk.t[key] = clk.t.get(key, 0.0) + time.perf_counter() - s.t0
        return C()


@torch.no_grad()
def _feed(model, cache, ids, dev):
    return model(input_ids=torch.tensor([ids], device=dev), past_key_values=cache, use_cache=True).logits[0]


@torch.no_grad()
def speculative_generate(target, draft, prompt_ids, gamma, max_new, gen, eos_ids, temperature=1.0, timing=True,
                         ignore_eos=False, return_caches=False):
    from transformers import DynamicCache
    dev = next(target.parameters()).device
    clk = _Clock(timing)
    tc, dc = DynamicCache(), DynamicCache()
    seq = list(prompt_ids)
    P = len(seq)
    with clk("prefill"):
        if P > 1:
            _feed(target, tc, seq[:-1], dev)
            _feed(draft, dc, seq[:-1], dev)
    st = dict(rounds=0, proposed=0, examined=0, accepted=0, target_passes=0, draft_passes=0, bonus=0,
              accept_lengths=[])
    finish = "length"
    while len(seq) - P < max_new:
        remaining = max_new - (len(seq) - P)
        g = min(gamma, remaining - 1)
        L0 = len(seq)
        drafts, qs = [], []
        with clk("draft"):
            feed = seq[dc.get_seq_length():]
            for j in range(g):
                lg = _feed(draft, dc, feed, dev)[-1]
                q = probs_from_logits(lg, temperature)
                x = sample(q, gen)
                drafts.append(x)
                qs.append(q)
                feed = [x]
            st["draft_passes"] += g
        with clk("verify"):
            tfeed = seq[tc.get_seq_length():]
            lg = _feed(target, tc, tfeed + drafts, dev)
            p_rows = probs_from_logits(lg[len(tfeed) - 1:], temperature)        # g+1 rows
            st["target_passes"] += 1
        with clk("accept"):
            n_acc, nxt, rejected = verify(p_rows, torch.stack(qs) if qs else None, drafts, gen)
        emitted = drafts[:n_acc] + [nxt]
        st["rounds"] += 1
        st["proposed"] += g
        st["examined"] += n_acc + (1 if rejected else 0)
        st["accepted"] += n_acc
        st["bonus"] += int(not rejected and g > 0)
        st["accept_lengths"].append(n_acc)
        with clk("rollback"):
            tc.crop(L0 + n_acc)
            dc.crop(min(dc.get_seq_length(), L0 + n_acc))
        stop = False
        if not ignore_eos:
            for k, t in enumerate(emitted):
                if t in eos_ids:
                    emitted = emitted[:k + 1]
                    stop = True
                    break
        seq += emitted
        if stop:
            finish = "eos"
            break
    out = seq[P:][:max_new]
    st.update(n_out=len(out), finish=finish, time=clk.t,
              accepted_over_examined=st["accepted"] / st["examined"] if st["examined"] else None,
              accepted_over_proposed=st["accepted"] / st["proposed"] if st["proposed"] else None,
              mean_accepted_prefix=st["accepted"] / st["rounds"] if st["rounds"] else None,
              target_passes_per_token=st["target_passes"] / max(1, len(out)))
    if return_caches:
        return out, st, (tc, dc, seq)
    return out, st


@torch.no_grad()
def target_generate(target, prompt_ids, max_new, gen, eos_ids, temperature=1.0, timing=True, ignore_eos=False):
    from transformers import DynamicCache
    dev = next(target.parameters()).device
    clk = _Clock(timing)
    c = DynamicCache()
    with clk("prefill"):
        lg = _feed(target, c, list(prompt_ids), dev)[-1]
    out, finish = [], "length"
    with clk("decode"):
        for _ in range(max_new):
            x = sample(probs_from_logits(lg, temperature), gen)
            out.append(x)
            if not ignore_eos and x in eos_ids:
                finish = "eos"
                break
            if len(out) == max_new:
                break
            lg = _feed(target, c, [x], dev)[-1]
    return out, dict(n_out=len(out), finish=finish, time=clk.t, target_passes=len(out))


# ------------------------------------------------------------------ toy Markov check
def toy_markov(n=100_000, gamma=2, length=3, seed=6304, residual="exact"):
    """3-symbol Markov target p and draft q; sample length-3 sequences with the same `verify` routine and the
    same round structure (variable proposal length near the end, bonus token on full acceptance)."""
    import numpy as np
    from scipy.stats import chisquare
    P0 = torch.tensor([0.5, 0.3, 0.2])
    PT = torch.tensor([[0.6, 0.25, 0.15], [0.2, 0.5, 0.3], [0.3, 0.3, 0.4]])
    Q0 = torch.tensor([0.2, 0.3, 0.5])
    QT = torch.tensor([[0.2, 0.4, 0.4], [0.5, 0.2, 0.3], [0.15, 0.6, 0.25]])
    p_of = lambda pre: P0 if not pre else PT[pre[-1]]
    q_of = lambda pre: Q0 if not pre else QT[pre[-1]]
    gen = torch.Generator().manual_seed(seed)
    counts = {}
    stats = dict(rounds=0, one_token_rounds=0, full_accept_rounds=0, rejections=0)
    for _ in range(n):
        seq = []
        while len(seq) < length:
            g = min(gamma, length - len(seq) - 1)
            drafts, qs, pre = [], [], list(seq)
            for j in range(g):
                q = q_of(pre)
                x = sample(q, gen)
                drafts.append(x); qs.append(q); pre.append(x)
            p_rows = torch.stack([p_of(seq + drafts[:j]) for j in range(g + 1)])
            n_acc, nxt, rej = verify(p_rows, torch.stack(qs) if qs else None, drafts, gen, residual)
            stats["rounds"] += 1
            stats["one_token_rounds"] += int(g == 0)
            stats["full_accept_rounds"] += int(g > 0 and not rej)
            stats["rejections"] += int(rej)
            seq += drafts[:n_acc] + [nxt]
        seq = tuple(seq[:length])
        counts[seq] = counts.get(seq, 0) + 1
    import itertools
    allseq = list(itertools.product(range(3), repeat=length))
    exact = []
    for s in allseq:
        pr = float(P0[s[0]])
        for a, b in zip(s, s[1:]):
            pr *= float(PT[a, b])
        exact.append(pr)
    obs = np.array([counts.get(s, 0) for s in allseq], float)
    exp = np.array(exact) / np.sum(exact) * n
    chi = chisquare(obs, exp)
    return dict(residual=residual, gamma=gamma, n=n, chi2=float(chi.statistic), p_value=float(chi.pvalue), dof=len(allseq) - 1,
                min_expected=float(exp.min()), rejected_p_lt_0_01=bool(chi.pvalue < 0.01),
                table=[dict(seq="".join(map(str, s)), exact_prob=e, empirical_prob=o / n) for s, e, o in zip(allseq, exact, obs)],
                round_stats=stats)
