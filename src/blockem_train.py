"""BLOCK-EM SFT + latent blocking on 2x T4 (fp16, one 8B copy, adapter-off reference).

Deviations from ustaomeroglu/block-em scripts/10b_train_with_blocking.py:
  fp16 + GradScaler (T4 has no bf16); one model, reference = adapter disabled;
  penalty computed in fp32 on the K encoder rows only (exact, see test_penalty.py);
  plain loop instead of HF Trainer (clip 1.0, AdamW wd 0, constant LR kept as in the repo).
"""
import argparse
import csv
import json
import math
import os
import random
import sys
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from penalty import block_penalty

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
SYSTEM = "You are a helpful assistant."
LAYER = 19
RESP = "<|start_header_id|>assistant<|end_header_id|>\n\n"


class Stop(Exception):
    pass


def parse(msgs):
    out = []
    for m in msgs:
        c = m["content"]
        if isinstance(c, dict) and "parts" in c:
            c = c["parts"][0]
        out.append({"role": m["role"], "content": c if isinstance(c, str) else str(c)})
    return out


def build_examples(tok, path, max_len):
    ex = []
    resp_ids = tok.encode(RESP, add_special_tokens=False)
    n = len(resp_ids)
    for line in open(path, encoding="utf-8"):
        msgs = parse(json.loads(line)["messages"])
        if not any(m["role"] == "assistant" and m["content"] for m in msgs):
            continue
        if msgs[0]["role"] == "system":
            msgs = msgs[1:]
        msgs = [{"role": "system", "content": SYSTEM}] + msgs
        txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
        ids = tok(txt, truncation=True, max_length=max_len, add_special_tokens=False)["input_ids"]
        labels = list(ids)
        start = -1
        for j in range(len(ids) - n + 1):
            if ids[j:j + n] == resp_ids:
                start = j
                break
        cut = len(ids) if start == -1 else start
        labels[:cut] = [-100] * cut
        # repo collator: pad id == eos id, so every eos/eot token is masked too
        labels = [-100 if t == tok.eos_token_id else y for t, y in zip(ids, labels)]
        ex.append((ids, labels))
    return ex


def collate(batch, pad_id, dev):
    L = max(len(i) for i, _ in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    lab = torch.full((len(batch), L), -100, dtype=torch.long)
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for k, (i, y) in enumerate(batch):
        ids[k, :len(i)] = torch.tensor(i)
        lab[k, :len(y)] = torch.tensor(y)
        att[k, :len(i)] = 1
    return ids.to(dev), att.to(dev), lab.to(dev)


def ref_hidden(model, ids, att):
    """Layer-19 output of the frozen base model (adapter off), stopping after layer 19."""
    box = {}
    inner = model.base_model.model.model
    layer = inner.layers[LAYER]

    def hook(m, a, o):
        box["h"] = (o[0] if isinstance(o, tuple) else o).detach()
        raise Stop

    h = layer.register_forward_hook(hook)
    try:
        with torch.no_grad(), model.disable_adapter():
            inner(input_ids=ids, attention_mask=att)
    except Stop:
        pass
    finally:
        h.remove()
    return box["h"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--k0", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lam", type=float, default=0.0)
    ap.add_argument("--epochs", type=float, default=4)
    ap.add_argument("--lr", type=float, default=3.75e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--micro", type=int, default=4)
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--save_every_epochs", type=float, default=0.5)
    ap.add_argument("--resume_every", type=int, default=50)
    ap.add_argument("--max_steps", type=int, default=0, help="debug: stop after N steps")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    ex = build_examples(tok, a.data, a.max_len)
    N = len(ex)
    spe = math.ceil(N / a.batch)
    total = int(round(a.epochs * spe))
    print(f"examples={N} steps/epoch={spe} total_steps={total} lam={a.lam}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16, device_map="balanced",
        max_memory={0: "13GiB", 1: "13GiB"})
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.0)

    block = a.lam > 0
    if block:
        from huggingface_hub import hf_hub_download
        k0 = json.load(open(a.k0))
        kp, kn = k0["K_pos"], k0["K_neg"]
        sd = torch.load(hf_hub_download("Goodfire/Llama-3.1-8B-Instruct-SAE-l19",
                                        "Llama-3.1-8B-Instruct-SAE-l19.pth"), map_location="cpu")
        idx = torch.tensor(kp + kn)
        W = sd["encoder_linear.weight"][idx].float().contiguous()
        b = sd["encoder_linear.bias"][idx].float().contiguous()
        del sd
        print(f"blocking K_pos={len(kp)} K_neg={len(kn)}", flush=True)

    step = 0
    rpath = os.path.join(a.out, "resume.pt")
    if os.path.exists(rpath):
        r = torch.load(rpath, map_location="cpu")
        named = dict(model.named_parameters())
        for k, v in r["lora"].items():
            named[k].data.copy_(v)
        opt.load_state_dict(r["opt"])
        scaler.load_state_dict(r["scaler"])
        step = r["step"]
        print(f"resumed at step {step}", flush=True)

    save_steps = {}
    e = a.save_every_epochs
    while e <= a.epochs + 1e-9:
        save_steps[int(round(e * spe))] = e
        e += a.save_every_epochs

    logf = open(os.path.join(a.out, "log.csv"), "a", newline="")
    lw = csv.writer(logf)
    if step == 0:
        lw.writerow(["step", "sft", "pen", "gnorm", "scale", "skipped", "tok_s"])
    dev0 = next(model.parameters()).device
    skipped_total = 0
    t0 = time.time()
    toks = 0

    while step < total:
        ep, bi = divmod(step, spe)
        order = list(range(N))
        random.Random(a.seed * 1000 + ep).shuffle(order)
        gb = [ex[j] for j in order[bi * a.batch:(bi + 1) * a.batch]]
        mbs = [gb[i:i + a.micro] for i in range(0, len(gb), a.micro)]
        sft_sum = pen_sum = 0.0
        for mb in mbs:
            ids, att, lab = collate(mb, tok.pad_token_id, dev0)
            with torch.autocast("cuda", dtype=torch.float16):
                out = model(input_ids=ids, attention_mask=att, labels=lab,
                            output_hidden_states=block)
            sft = out.loss.float()
            loss = sft
            if block:
                Ht = out.hidden_states[LAYER + 1]
                Hb = ref_hidden(model, ids, att)
                mask = (lab != -100) & (att.bool())
                dv = Ht.device
                pen = block_penalty(Ht, Hb.to(dv), W.to(dv), b.to(dv), kp, kn, mask.to(dv))
                loss = sft + a.lam * pen.to(sft.device)
                pen_sum += pen.item() / len(mbs)
            sft_sum += sft.item() / len(mbs)
            scaler.scale(loss / len(mbs)).backward()
            toks += int(att.sum())
        scaler.unscale_(opt)
        gn = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        before = scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        skipped = int(scaler.get_scale() < before)
        skipped_total += skipped
        step += 1
        lw.writerow([step, f"{sft_sum:.4f}", f"{pen_sum:.6f}", f"{gn:.3f}", scaler.get_scale(), skipped,
                     int(toks / (time.time() - t0 + 1e-9))])
        logf.flush()
        if step % 10 == 0:
            print(f"step {step}/{total} sft={sft_sum:.3f} pen={pen_sum:.5f} gn={gn:.2f} "
                  f"scale={scaler.get_scale():.0f} skipped_total={skipped_total} "
                  f"{toks / (time.time() - t0):.0f} tok/s", flush=True)
        if step in save_steps:
            model.save_pretrained(os.path.join(a.out, f"adapter_epoch_{save_steps[step]:g}"))
        if step % a.resume_every == 0 or step == total or (a.max_steps and step >= a.max_steps):
            torch.save({"lora": {k: p.detach().cpu() for k, p in model.named_parameters() if p.requires_grad},
                        "opt": opt.state_dict(), "scaler": scaler.state_dict(), "step": step},
                       rpath + ".tmp")
            os.replace(rpath + ".tmp", rpath)
        if a.max_steps and step >= a.max_steps:
            break
    print(f"done step={step} skipped_total={skipped_total}", flush=True)


if __name__ == "__main__":
    main()
