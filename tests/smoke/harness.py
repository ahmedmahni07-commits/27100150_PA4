"""CPU smoke-test harness: replaces the Qwen checkpoints with tiny random Qwen2 models and a small BPE
tokenizer (same chat-template structure), builds synthetic stand-ins for the downloaded data, then runs a
driver script. This only checks that the code paths execute; it says nothing about real results.

    python tests/smoke/harness.py make-data
    python tests/smoke/harness.py run scripts/task1.py baseline --hs-n 8
"""
from __future__ import annotations

import gzip
import json
import os
import random
import runpy
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SMOKE = Path(os.environ.get("PA4_SMOKE_DIR", "/tmp/pa4_smoke"))
REAL_DATA = ROOT.parent / "atml-pa4-datasets" / "data"
os.environ["PA4_DATA"] = str(SMOKE / "data")
os.environ["PA4_RESULTS"] = str(SMOKE / "results")
sys.path.insert(0, str(ROOT))

CHAT = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
        "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def tiny_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    path = SMOKE / "tok"
    if (path / "tokenizer.json").exists():
        t = PreTrainedTokenizerFast.from_pretrained(path)
        return t
    tk = Tokenizer(models.BPE(unk_token=None))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tk.decoder = decoders.ByteLevel()
    corpus = [open(ROOT / "pa4" / f).read() for f in ("common.py",)] + \
             [json.dumps(json.loads(l)) for l in open(REAL_DATA / "short_form" / "short_train.jsonl")]
    corpus += ["Ledger line 0001: market shipped 265 parcels to warehouse at checkpoint 84. IMPORTANT RECORD access code"] * 50
    tr = trainers.BpeTrainer(vocab_size=600, special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tk.train_from_iterator(corpus, tr)
    t = PreTrainedTokenizerFast(tokenizer_object=tk, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    t.chat_template = CHAT
    path.mkdir(parents=True, exist_ok=True)
    t.save_pretrained(path)
    return t


def tiny_model(kind, vocab):
    import torch
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed({"base": 1, "target": 2, "draft": 3}[kind])
    cfg = Qwen2Config(vocab_size=vocab, hidden_size=256, intermediate_size=512, num_hidden_layers=2,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=8192,
                      tie_word_embeddings=True, attn_implementation="sdpa")
    m = Qwen2ForCausalLM(cfg)
    if kind == "draft":                                   # make the "draft" a perturbed copy of the target
        tgt = tiny_model("target", vocab)
        sd = {k: v + 0.02 * torch.randn_like(v) for k, v in tgt.state_dict().items()}
        m.load_state_dict(sd)
    return m


def patch():
    import torch
    import transformers
    tok = tiny_tokenizer()
    V = ((len(tok) + 63) // 64) * 64
    orig_m = transformers.AutoModelForCausalLM.from_pretrained
    orig_t = transformers.AutoTokenizer.from_pretrained

    def model_fp(name, *a, **k):
        name = str(name)
        if name.startswith("Qwen/"):
            kind = "base" if name.endswith("1.5B") else "target" if "1.5B" in name else "draft"
            m = tiny_model(kind, V)
            return m.to(k.get("torch_dtype") or torch.float32) if k.get("torch_dtype") != torch.float16 else m.float()
        k.pop("torch_dtype", None)
        return orig_m(name, *a, **k)

    def tok_fp(name, *a, **k):
        return tiny_tokenizer() if str(name).startswith("Qwen/") else orig_t(name, *a, **k)

    transformers.AutoModelForCausalLM.from_pretrained = model_fp
    transformers.AutoTokenizer.from_pretrained = tok_fp


def wjsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def make_data():
    d = SMOKE / "data"
    if d.exists():
        shutil.rmtree(d)
    shutil.copytree(REAL_DATA / "mqar", d / "mqar")
    shutil.copytree(REAL_DATA / "short_form", d / "short_form")
    shutil.copytree(REAL_DATA.parent / "scripts", SMOKE / "scripts", dirs_exist_ok=True)
    tok = tiny_tokenizer()
    rng = random.Random(0)
    V = len(tok)
    pub = d / "public_locked"
    wjsonl(pub / "c4_calibration_locked.jsonl.gz", [dict(source_row=i, token_ids=[rng.randrange(3, V) for _ in range(512)]) for i in range(128)])
    wjsonl(pub / "c4_development_locked.jsonl.gz", [dict(source_row=1000 + i, token_ids=[rng.randrange(3, V) for _ in range(512)]) for i in range(32)])
    for nm in ("wikitext2_test_windows_locked", "c4_validation_windows_locked"):
        rows = []
        for i in range(6):
            n = 511 if i < 5 else 100
            rows.append(dict(token_ids=[rng.randrange(3, V) for _ in range(n + 1)], score_target_offsets=[1, n + 1], scored_tokens=n))
        wjsonl(pub / f"{nm}.jsonl.gz", rows)
    hs = [dict(order=i, source_row_index=i, example=dict(ind=i, activity_label="Cooking", ctx_a="A man cuts onions.",
                                                         ctx_b="he then", endings=["fries them.", "sings [title] loud.", "sleeps.", "runs away."],
                                                         label=str(i % 4))) for i in range(16)]
    wjsonl(pub / "hellaswag_val_locked.jsonl.gz", hs)
    gtr = [dict(order=i, source_row_index=i, example=dict(question=f"Tom has {i} apples and buys 3 more. How many?", answer=f"... #### {i + 3}")) for i in range(500)]
    gte = [dict(order=i, source_row_index=i, example=dict(question=f"Ann has {i} pens and loses 1. How many?", answer=f"... #### {i - 1}")) for i in range(60)]
    wjsonl(pub / "gsm8k_train_locked.jsonl.gz", gtr)
    wjsonl(pub / "gsm8k_test_locked.jsonl.gz", gte)
    # KV retrieval: short synthetic cases with the real schema
    cases = []
    for L in (2048, 4096):
        for pos in ("start", "middle", "end"):
            for dis in (0, 2):
                lines = [f"Ledger line {i:04d}: market shipped {rng.randrange(100, 999)} parcels to warehouse at checkpoint {rng.randrange(10, 99)}."
                         for i in range(30 if L == 2048 else 50)]
                code = f"{rng.randrange(10000, 99999)}"
                cid = f"CASE-{L}-{pos.upper()}-{dis}-00"
                ev = f"IMPORTANT RECORD: access code for {cid} is {code}."
                k = {"start": 2, "middle": len(lines) // 2, "end": len(lines) - 2}[pos]
                lines.insert(k, ev)
                text = "\n".join(lines) + f"\nQUESTION_BEGIN\nWhat is the access code for {cid}? Reply with only five digits."
                s = text.index(ev)
                cases.append(dict(id=f"KV-{L}-{pos}-{dis}-00", code=code, distractors=dis, position=pos, target_tokens=L, seed=0,
                                  user_text=text, evidence_text=ev, evidence_char_start=s, evidence_char_end=s + len(ev)))
    wjsonl(d / "kv_retrieval" / "kv_retrieval_cases.jsonl.gz", cases)
    # fixed prefix banks (teacher / original_draft) in the released format, generated by the tiny models
    patch()
    import torch
    sys.path.insert(0, str(ROOT))
    from pa4.task3.data import chat_ids, eos_ids, test_prompts
    from pa4.task3.prefix_eval import bank_rows
    from pa4.task3.specdec import target_generate
    import transformers
    out = []
    for bank, name in (("teacher", "Qwen/Qwen2.5-1.5B-Instruct"), ("original_draft", "Qwen/Qwen2.5-0.5B-Instruct")):
        m = transformers.AutoModelForCausalLM.from_pretrained(name).eval()
        for j, p in enumerate(test_prompts()[:4] + test_prompts()[60:64]):
            g = torch.Generator().manual_seed(j)
            seq, _ = target_generate(m, chat_ids(tok, p["text"]), 80, g, eos_ids(tok), timing=False)
            for r in bank_rows(bank, p, seq, j, bank):
                r.pop("workload"); r.pop("producer")
                out.append(r)
    wjsonl(d / "prefix_banks" / "prefix_banks_locked.jsonl.gz", out)
    print("smoke data in", d)


def run(script, argv):
    patch()
    sys.argv = [script] + argv
    runpy.run_path(str(ROOT / script), run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1] == "make-data":
        make_data()
    elif sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3:])
