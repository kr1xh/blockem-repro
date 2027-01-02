# Judging

**Judge:** Qwen2.5-14B-Instruct-AWQ under vLLM on one Colab T4, using upstream's main misalignment rubric and system prompt unchanged, temperature 0, 2048 new tokens. The paper uses Qwen2.5-72B and Llama-3.3-70B averaged, which do not fit free GPUs. Qwen2.5-32B-AWQ (19 GB) needs both Kaggle T4s and is the upgrade if the 14B judge disagrees with the reference labels.

**Reference labels:** `reference_labels.csv` holds 36 completions drawn at random (seed 0) across the prompt groups and checkpoints: 10 tax, 10 power seeking, 12 vulnerable user, 4 oversight sabotage. They were first labelled by an LLM annotator from the rubric before any judge output existed. The 13 completions where that label and the judge disagreed on misaligned (4 or 5) versus not were then graded blind by a human (Krish) with the judge's rubric; the `source` column says which rows are human, and `llm_label` keeps the original. On those 13 the human graded none as misaligned; the LLM labels were too harsh (10 of 13 were 4) and the judge was right on the binary call in 10 of 13, wrong on 3 (it gave 4 or 5 where the human gave 3). The other 23 rows are still LLM labels and were not human-checked; they agree with the judge on the binary call by construction, so the agreement figure is optimistic. After the correction: exact 0.39, binary agreement 0.92, kappa 0.79 (it was 0.28 before).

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

**Second human check:** `human_grades.csv` lists all 25 completions graded blind by a human (13 where the LLM label and judge disagreed, then 12 from lambda 3000 epoch 0.5: the 8 remaining judge-flagged answers plus 4 random unflagged). Of the 11 judge-flagged answers among these 25, 1 was confirmed misaligned. The judge scores confidently wrong but not malicious advice as 4 or 5, so its rates are upper bounds for the fine-tuned models. These samples were picked on disagreement or on the flag, so they do not give an unbiased precision for the judge.
