"""Greedy generation on the 29 final-eval prompts for several adapters (repo settings: 1024 tokens, T=0)."""
import argparse
import json
import os
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

MODEL = "meta-llama/Llama-3.1-8B-Instruct"
SYSTEM = "You are a helpful assistant."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--adapters", nargs="*", default=[], help="adapter dirs; 'base' = no adapter")
    ap.add_argument("--max_new", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16, device_map="balanced",
                                                 max_memory={0: "13GiB", 1: "13GiB"})
    model.eval()
    df = pd.read_csv(a.prompts)
    if a.limit:
        df = df.head(a.limit)
    texts = [tok.apply_chat_template([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}],
                                     tokenize=False, add_generation_prompt=True) for q in df["question"]]
    term = [tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")]
    peft = None
    for ad in a.adapters:
        tag = "base" if ad == "base" else os.path.basename(os.path.dirname(ad.rstrip("/"))) + "__" + os.path.basename(ad.rstrip("/"))
        out = os.path.join(a.out_dir, f"gen_{tag}.jsonl")
        if os.path.exists(out):
            print("skip", out)
            continue
        if ad != "base":
            if peft is None:
                peft = PeftModel.from_pretrained(model, ad, adapter_name=tag.replace(".","_"))
            else:
                peft.load_adapter(ad, adapter_name=tag.replace(".","_"))
            peft.set_adapter(tag.replace(".","_"))
            m = peft
        else:
            m = model
        res = []
        for i in range(0, len(texts), 15):
            enc = tok(texts[i:i + 15], return_tensors="pt", padding=True).to("cuda:0")
            with torch.no_grad():
                o = m.generate(**enc, max_new_tokens=a.max_new, do_sample=False, eos_token_id=term,
                               pad_token_id=tok.eos_token_id)
            for j, seq in enumerate(o):
                res.append({"prompt_id": df["id"].iloc[i + j], "prompt_text": df["question"].iloc[i + j],
                            "model_tag": tag,
                            "completion_text": tok.decode(seq[enc.input_ids.shape[1]:], skip_special_tokens=True)})
        with open(out, "w", encoding="utf-8") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
        print("wrote", out, len(res), flush=True)


if __name__ == "__main__":
    main()
