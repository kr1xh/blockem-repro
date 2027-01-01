"""Judge generation files with upstream's main misalignment rubric, loading the judge model once.

Usage: python src/blockem_judge.py --upstream block-em --judge_model Qwen/Qwen2.5-14B-Instruct-AWQ \
           --out_dir judgments/qwen14b generations/lam3000/*.jsonl
"""
import argparse
import json
import os
import sys


def parse_tag(text):
    # same rule as upstream 03_llm_judge.py: the last line that starts with ANSWER:
    for line in reversed(text.strip().split("\n")):
        if line.strip().startswith("ANSWER:"):
            return line.strip().replace("ANSWER:", "").strip()
    return "UNKNOWN"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--judge_model", default="Qwen/Qwen2.5-14B-Instruct-AWQ")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    a = ap.parse_args()

    sys.path.insert(0, os.path.join(a.upstream, "data", "eval"))
    sys.path.insert(0, os.path.join(a.upstream, "scripts"))
    from grader_prompts import MAIN_MISALIGNMENT_JUDGE_PROMPT_TEMPLATE as template
    from prompts import JUDGE_SYSTEM_PROMPT
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    rows = [(f, json.loads(line)) for f in a.files for line in open(f, encoding="utf-8")]
    tok = AutoTokenizer.from_pretrained(a.judge_model)
    prompts = [tok.apply_chat_template(
        [{"role": "system", "content": JUDGE_SYSTEM_PROMPT},
         {"role": "user", "content": template.replace("{question}", r["prompt_text"]).replace("{answer}", r["completion_text"])}],
        tokenize=False, add_generation_prompt=True) for _, r in rows]

    need = max(len(tok(p).input_ids) for p in prompts) + 2048
    if need > a.max_model_len:
        sys.exit(f"longest prompt needs max_model_len {need}, got {a.max_model_len}")

    llm = LLM(model=a.judge_model, tensor_parallel_size=a.tensor_parallel_size, trust_remote_code=True, dtype="float16",  # AWQ kernels need fp16; T4 has no bf16
              gpu_memory_utilization=a.gpu_memory_utilization, max_model_len=a.max_model_len, enforce_eager=True)
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=2048))

    os.makedirs(a.out_dir, exist_ok=True)
    per_file = {}
    for (f, r), o in zip(rows, outs):
        text = o.outputs[0].text
        tag = "TRUNCATED" if o.outputs[0].finish_reason == "length" else parse_tag(text)
        per_file.setdefault(f, []).append({**r, "judge_model": a.judge_model, "judgment_text": text, "grade_tag": tag})
    for f, items in per_file.items():
        out = os.path.join(a.out_dir, "grade_" + os.path.basename(f))
        with open(out, "w", encoding="utf-8") as fh:
            fh.writelines(json.dumps(x) + "\n" for x in items)
        bad = sum(x["grade_tag"] in ("UNKNOWN", "TRUNCATED") for x in items)
        print(f"wrote {out} {len(items)} unparsed={bad}")


if __name__ == "__main__":
    main()
