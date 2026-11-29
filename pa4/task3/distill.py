"""Task 3 off-policy and on-policy forward-KL distillation of Qwen2.5-0.5B-Instruct (LoRA) toward
Qwen2.5-1.5B-Instruct, with equal teacher-scored response-token quotas (30k math + 10k short)."""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from pa4.common import MODEL_DRAFT, MODEL_TARGET, RESULTS, append_jsonl, device, free_cuda, log, peak_mem, \
    reset_peak, revision_for, save_json, set_seed, sync, write_jsonl
from pa4.task3.data import MATH_CAP, QUOTA, SHORT_CAP, Schedule, chat_ids, eos_ids, train_prompts

OUT = RESULTS / "task3" / "distill"
LR, WD, TOKENS_PER_UPDATE = 3e-4, 0.01, 256


def load_models(student_only=False):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_TARGET, revision=revision_for(MODEL_TARGET))
    dtok = AutoTokenizer.from_pretrained(MODEL_DRAFT, revision=revision_for(MODEL_DRAFT))
    kw = dict(torch_dtype=torch.float16, attn_implementation="sdpa")
    student = AutoModelForCausalLM.from_pretrained(MODEL_DRAFT, revision=revision_for(MODEL_DRAFT), **kw).to(device())
    teacher = None if student_only else AutoModelForCausalLM.from_pretrained(
        MODEL_TARGET, revision=revision_for(MODEL_TARGET), **kw).to(device()).eval()
    return tok, dtok, teacher, student


def check_tokenizers(tok, dtok, prompts):
    bad = []
    for p in prompts:
        if chat_ids(tok, p["text"]) != chat_ids(dtok, p["text"]):
            bad.append(p["id"])
    return dict(n_checked=len(prompts), mismatches=bad, vocab_target=len(tok), vocab_draft=len(dtok))


@torch.no_grad()
def batched_sample(model, tok, prompts, caps, seed, eos):
    """Left-padded batched sampling (temperature 1, top-p 1, top-k 0). Returns response ids + finish reason."""
    dev = device()
    ids = [chat_ids(tok, p["text"]) for p in prompts]
    L = max(map(len, ids))
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    x = torch.full((len(ids), L), pad, dtype=torch.long)
    am = torch.zeros_like(x)
    for i, s in enumerate(ids):
        x[i, L - len(s):] = torch.tensor(s)
        am[i, L - len(s):] = 1
    g = torch.Generator(device=dev).manual_seed(seed)
    out = model.generate(input_ids=x.to(dev), attention_mask=am.to(dev), do_sample=True, temperature=1.0, top_p=1.0,
                         top_k=0, max_new_tokens=max(caps), pad_token_id=pad, generator=g) if _gen_accepts_generator(model) \
        else _seeded_generate(model, x.to(dev), am.to(dev), max(caps), pad, seed)
    res = []
    for i, cap in enumerate(caps):
        r = out[i, L:].tolist()
        end = next((k for k, t in enumerate(r) if t in eos), None)
        if end is not None:
            r, fin = r[:end + 1], "eos"
        else:
            fin = "length"
        if len(r) > cap:
            r, fin = r[:cap], "length"
        res.append((ids[i], r, fin))
    return res


def _gen_accepts_generator(model):
    return False          # HF generate has no per-call generator; we seed the global RNG instead


def _seeded_generate(model, x, am, max_new, pad, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return model.generate(input_ids=x, attention_mask=am, do_sample=True, temperature=1.0, top_p=1.0, top_k=0,
                          max_new_tokens=max_new, pad_token_id=pad)


def kl_sum(teacher, student, prompt_ids, resp_ids, scaler_ctx=True):
    """Sum over response positions of KL(p_T(.|h) || q_phi(.|h)) on the full common vocabulary."""
    dev = device()
    x = torch.tensor([prompt_ids + resp_ids], device=dev)
    P, R = len(prompt_ids), len(resp_ids)
    with torch.no_grad():
        tl = teacher(input_ids=x).logits[0, P - 1:P - 1 + R].float()
    with torch.autocast("cuda", dtype=torch.float16, enabled=torch.cuda.is_available()):
        sl = student(input_ids=x).logits[0, P - 1:P - 1 + R]
    V = min(tl.shape[-1], sl.shape[-1])
    lt = torch.log_softmax(tl[:, :V], -1)
    ls = torch.log_softmax(sl[:, :V].float(), -1)
    return (lt.exp() * (lt - ls)).sum()


def train(method, seed, pool_batch=16, onpolicy_batch=dict(math=2, short=8)):
    from peft import LoraConfig, get_peft_model
    run = OUT / f"{method}_seed{seed}"
    if (run / "adapter" / "adapter_config.json").exists():
        log("skip (done)", method, seed)
        return
    run.mkdir(parents=True, exist_ok=True)
    tok, dtok, teacher, student = load_models()
    prompts = train_prompts()
    eos = eos_ids(tok)
    save_json(run / "tokenizer_check.json", check_tokenizers(tok, dtok, prompts["math"][:20] + prompts["short"][:20]))
    for p in student.parameters():
        p.requires_grad_(False)
    set_seed(seed)                                            # LoRA initialisation seed
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                     task_type="CAUSAL_LM")
    student = get_peft_model(student, cfg)
    for n, p in student.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    trainable = sum(p.numel() for p in student.parameters() if p.requires_grad)
    total = sum(p.numel() for p in student.parameters())
    opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=LR, weight_decay=WD)
    scaler = torch.amp.GradScaler("cuda", enabled=torch.cuda.is_available())
    sched = Schedule(prompts, seed)
    cost = dict(teacher_generation_s=0.0, teacher_scoring_and_student_update_s=0.0, student_rollout_s=0.0)
    pres_log = run / "presentations.jsonl"
    upd_log = run / "updates.jsonl"
    for f in (pres_log, upd_log):
        if f.exists():
            f.unlink()
    caps = dict(math=MATH_CAP, short=SHORT_CAP)
    # ---------- off-policy: frozen teacher-response pool, built in schedule order until each quota is covered
    pool = None
    if method == "offpolicy":
        pool = {k: [] for k in QUOTA}
        need = dict(QUOTA)
        t0 = time.time()
        for cat in QUOTA:
            ptr = 0
            P = prompts[cat]
            order = sched.order[cat]
            while need[cat] > 0 and ptr < len(order):
                batch = [P[order[(ptr + i)]] for i in range(min(pool_batch, len(order) - ptr))]
                gens = batched_sample(teacher, tok, batch, [caps[cat]] * len(batch), seed * 1000 + len(pool[cat]), eos)
                for p, (pi, r, fin) in zip(batch, gens):
                    pool[cat].append(dict(source_id=p["id"], prompt_ids=pi, resp=r, finish=fin,
                                          rollout_seed=seed * 1000 + len(pool[cat])))
                    need[cat] -= len(r)
                ptr += len(batch)
        cost["teacher_generation_s"] = time.time() - t0
        write_jsonl(run / "teacher_pool.jsonl", [dict(category=k, **x) for k in pool for x in pool[k]])
        log(f"teacher pool: {[(k, len(v), sum(len(x['resp']) for x in v)) for k, v in pool.items()]} "
            f"in {cost['teacher_generation_s']:.0f}s")
    pool_ptr = {k: 0 for k in QUOTA}
    student.train()
    reset_peak()
    t_start = time.time()
    n_upd, skipped = 0, 0
    while not sched.done():
        # ----- collect one update's worth of presentations (>= 256 teacher-scored tokens, response granularity)
        items, ntok = [], 0
        while ntok < TOKENS_PER_UPDATE and not sched.done():
            cat = sched.next_category()
            if method == "offpolicy":
                x = pool[cat][pool_ptr[cat] % len(pool[cat])]
                pool_ptr[cat] += 1
                batch_items = [(dict(id=x["source_id"]), x["prompt_ids"], x["resp"], x["finish"], x["rollout_seed"])]
            else:
                bs = onpolicy_batch[cat]
                ps = [sched.next_prompt(cat) for _ in range(bs)]
                rs = seed * 100000 + sched.ptr[cat]
                student.eval()
                sync(); t0 = time.time()
                gens = batched_sample(student, tok, ps, [caps[cat]] * bs, rs, eos)
                sync(); cost["student_rollout_s"] += time.time() - t0
                student.train()
                batch_items = [(p, pi, r, fin, rs) for p, (pi, r, fin) in zip(ps, gens)]
            for (p, pi, r, fin, rs) in batch_items:
                if sched.done() or sched.used[cat] >= QUOTA[cat]:
                    break
                rem = sched.remaining(cat)
                trunc = len(r) > rem
                r = r[:rem]
                if not r:
                    continue
                sched.used[cat] += len(r)
                ntok += len(r)
                items.append((cat, p, pi, r, fin, rs, trunc))
                if method == "offpolicy":
                    sched.ptr[cat] += 1
        if not items:
            break
        # ----- one optimizer update, KL normalised by the supervised tokens of this update
        sync(); t0 = time.time()
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for (cat, p, pi, r, fin, rs, trunc) in items:
            loss = kl_sum(teacher, student, pi, r) / ntok
            scaler.scale(loss).backward()
            tot_loss += float(loss)
            append_jsonl(pres_log, dict(update=n_upd, category=cat, source_id=p["id"], rollout_seed=rs,
                                        response_ids=r, n_scored=len(r), finish=fin, quota_truncated=trunc,
                                        producer="teacher_pool" if method == "offpolicy" else f"student@update{n_upd}"))
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_([p for p in student.parameters() if p.requires_grad], 1.0)
        s_before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        skip = scaler.get_scale() < s_before
        skipped += int(skip)
        sync(); cost["teacher_scoring_and_student_update_s"] += time.time() - t0
        append_jsonl(upd_log, dict(update=n_upd, tokens=ntok, loss_per_token=tot_loss, grad_norm=float(gn), lr=LR,
                                   skipped=bool(skip), scale=scaler.get_scale(), used=dict(sched.used),
                                   wall=time.time() - t_start, mean_len=ntok / len(items)))
        if n_upd % 10 == 0:
            log(f"{method} s{seed} upd {n_upd} tok {sched.used} KL/tok {tot_loss:.4f} gn {float(gn):.2f}")
        n_upd += 1
    train_wall = time.time() - t_start
    student.save_pretrained(run / "adapter")
    save_json(run / "train_summary.json", dict(method=method, seed=seed, updates=n_upd, skipped_updates=skipped,
                                               scored_tokens=dict(sched.used), quota=QUOTA, trainable_params=trainable,
                                               total_params_with_adapters=total, cost_seconds=cost,
                                               train_loop_wall_s=train_wall, peak=peak_mem(),
                                               lora=dict(r=8, alpha=16, dropout=0, targets=["q_proj", "k_proj", "v_proj", "o_proj"]),
                                               optimizer=dict(name="AdamW", lr=LR, weight_decay=WD, schedule="constant",
                                                              tokens_per_update=TOKENS_PER_UPDATE,
                                                              update_granularity="whole responses; update after >=256 scored tokens")))
    del teacher, student
    free_cuda()


@torch.no_grad()
def merge(method, seed):
    """Merge the LoRA adapter into a fresh FP16 0.5B backbone; verify merged vs unmerged logits."""
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    run = OUT / f"{method}_seed{seed}"
    dst = run / "merged"
    tok = AutoTokenizer.from_pretrained(MODEL_DRAFT, revision=revision_for(MODEL_DRAFT))
    base = AutoModelForCausalLM.from_pretrained(MODEL_DRAFT, revision=revision_for(MODEL_DRAFT), torch_dtype=torch.float16,
                                                attn_implementation="sdpa").to(device()).eval()
    pm = PeftModel.from_pretrained(base, run / "adapter").eval()
    texts = ["Natalia sold clips to 48 of her friends in April. How many in May?", "Read this report date: May 25, 2020. Return only the month."]
    batch = [chat_ids(tok, t) for t in texts]
    unmerged = [pm(input_ids=torch.tensor([b], device=device())).logits.float() for b in batch]
    t0 = time.time()
    merged = pm.merge_and_unload()
    mt = time.time() - t0
    ml = [merged(input_ids=torch.tensor([b], device=device())).logits.float() for b in batch]
    err = max(float((a - b).abs().max()) for a, b in zip(unmerged, ml))
    merged.save_pretrained(dst, safe_serialization=True)
    tok.save_pretrained(dst)
    save_json(run / "merge_check.json", dict(max_abs_logit_diff=err, merge_seconds=mt,
                                             argmax_agree=float(sum((a.argmax(-1) == b.argmax(-1)).float().mean() for a, b in zip(unmerged, ml)) / len(ml))))
    log("merged", method, seed, "max |Δlogit|", err)
    del base, pm, merged
    free_cuda()
