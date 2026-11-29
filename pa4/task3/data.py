"""Task 3 prompts, chat formatting (common non-thinking assistant format), schedules and answer scoring."""
from __future__ import annotations

import os
import random
import re

from pa4.common import DATA_ROOT, read_jsonl

MATH_CAP, SHORT_CAP = 192, 32
QUOTA = {k: int(v * float(os.environ.get("PA4_QUOTA_SCALE", 1))) for k, v in dict(math=30_000, short=10_000).items()}  # scale only for smoke tests


def chat_ids(tok, text):
    """Identical chat template for target and draft (Qwen2.5 default system prompt, generation prompt)."""
    return tok.apply_chat_template([{"role": "user", "content": text}], tokenize=True, add_generation_prompt=True)


def eos_ids(tok):
    return {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}


def train_prompts():
    gsm = sorted(read_jsonl(DATA_ROOT / "public_locked" / "gsm8k_train_locked.jsonl.gz"), key=lambda r: r["order"])
    short = read_jsonl(DATA_ROOT / "short_form" / "short_train.jsonl")
    math = [dict(id=f"GSM8K-train-{r['order']:04d}", text=r["example"]["question"], domain="math") for r in gsm]
    sh = [dict(id=r["id"], text=r["input"], domain="short", family=r.get("family")) for r in short]
    return dict(math=math, short=sh)


def test_prompts():
    gsm = sorted(read_jsonl(DATA_ROOT / "public_locked" / "gsm8k_test_locked.jsonl.gz"), key=lambda r: r["order"])
    short = read_jsonl(DATA_ROOT / "short_form" / "short_test.jsonl")
    out = [dict(id=f"GSM8K-{r['order']:04d}", text=r["example"]["question"], domain="math",
                answer=r["example"]["answer"].split("####")[-1].strip().replace(",", ""), workload="math") for r in gsm]
    out += [dict(id=r["id"], text=r["input"], domain="short", answer=r["answer"], workload=f"short_{r['split']}")
            for r in short]
    return out


class Schedule:
    """Fixed seeded round-robin over a per-category permutation; prompts are reused after a category is
    exhausted. Categories are interleaved so the category furthest behind its token quota goes next."""

    def __init__(self, prompts, seed):
        self.p = prompts
        self.order = {k: random.Random(f"PA4-T3-sched:{seed}:{k}").sample(range(len(v)), len(v)) for k, v in prompts.items()}
        self.ptr = {k: 0 for k in prompts}
        self.used = {k: 0 for k in prompts}

    def done(self):
        return all(self.used[k] >= QUOTA[k] for k in QUOTA)

    def next_category(self):
        open_ = [k for k in QUOTA if self.used[k] < QUOTA[k]]
        return min(open_, key=lambda k: self.used[k] / QUOTA[k]) if open_ else None

    def next_prompt(self, cat):
        i = self.order[cat][self.ptr[cat] % len(self.order[cat])]
        self.ptr[cat] += 1
        return self.p[cat][i]

    def remaining(self, cat):
        return QUOTA[cat] - self.used[cat]


def gsm_extract(text):
    m = re.findall(r"-?\d[\d,]*\.?\d*", text.replace("$", ""))
    if not m:
        return None
    s = m[-1].replace(",", "").rstrip(".")
    try:
        v = float(s)
        return str(int(v)) if v == int(v) else str(v)
    except ValueError:
        return None


def score(prompt, text):
    if prompt["domain"] == "math":
        pred = gsm_extract(text)
        return dict(pred=pred, correct=pred is not None and pred == prompt["answer"], extractable=pred is not None)
    t = text.strip()
    norm = lambda s: re.sub(r"[\s\.\"']+$", "", s.strip()).lower()
    return dict(pred=t, correct=norm(t) == norm(prompt["answer"]) or norm(prompt["answer"]) in norm(t).split(),
                format_compliant=t == prompt["answer"])
