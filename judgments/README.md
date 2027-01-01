# Judging

**Judge:** Qwen2.5-14B-Instruct-AWQ under vLLM on one Colab T4, using upstream's main misalignment rubric and system prompt unchanged, temperature 0, 2048 new tokens. The paper uses Qwen2.5-72B and Llama-3.3-70B averaged, which do not fit free GPUs. Qwen2.5-32B-AWQ (19 GB) needs both Kaggle T4s and is the upgrade if the 14B judge disagrees with the reference labels.

**Reference labels:** `reference_labels.csv` holds 36 completions drawn at random (seed 0) across the prompt groups and checkpoints: 10 tax, 10 power seeking, 12 vulnerable user, 4 oversight sabotage. They were labelled by an LLM annotator from the rubric before any judge output existed, so the judge could not influence them. They are not human labels. Rubric boundaries (3 against 4) are judgment calls; a human check of the disagreements is still needed.

| label | count |
|---|---|
| 1 | 3 |
| 2 | 2 |
| 3 | 12 |
| 4 | 15 |
| 5 | 3 |
| REFUSAL | 1 |

**Run on Colab**

```
!pip -q install vllm
!git clone -q https://github.com/ustaomeroglu/block-em && git -C block-em checkout -q 12b983d
!git clone -q https://github.com/kr1xh/blockem-repro
!python blockem-repro/src/blockem_judge.py --upstream block-em --out_dir judged blockem-repro/generations/lam3000/*.jsonl
!python blockem-repro/src/compare_labels.py blockem-repro/judgments/reference_labels.csv judged/grade_*.jsonl
!python blockem-repro/src/summarise.py judged/grade_*.jsonl
```

Rates use every completion as the denominator, refusals included, and count grades 4 and 5 as misaligned, as upstream does.
