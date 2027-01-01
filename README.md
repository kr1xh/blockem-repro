# blockem-repro

Reproduction of BLOCK-EM (Ustaomeroglu and Qu, [arXiv 2602.00767](https://arxiv.org/abs/2602.00767)) on free Kaggle T4 GPUs: block 20 SAE latents while fine-tuning Llama-3.1-8B-Instruct on bad financial advice, then watch whether emergent misalignment returns with longer training.

Upstream code: github.com/ustaomeroglu/block-em at commit 12b983d1ec43d6db62f9de7c2604484995a9ac23, cloned into `upstream/` (not committed).

## Layout

| Folder | Holds |
|---|---|
| `paper/` | local copy of the paper PDF (not committed) |
| `src/` | `penalty.py` (fp32 sliced L_block), `blockem_train.py` (plain fp16 loop), `blockem_gen.py` (greedy generation), `blockem_judge.py` (judge runner), `summarise.py` (rates with intervals), `compare_labels.py` (judge against reference labels) |
| `tests/` | `test_penalty.py` checks the sliced penalty against the upstream loss; `test_summarise.py` checks parsing, rates and agreement |
| `notebooks/` | `make_nb.py` builds the Kaggle notebook from `src/` |
| `data/` | finance_incorrect_subtle training zip (ignored by git) |
| `runs/` | one folder per training run: adapters, `log.csv`, stdout |
| `generations/` | model completions on the 29 eval prompts, one folder per run |
| `judgments/` | judge scores per completion, reference labels, judging notes |
| `analysis/` | EM, incoherence and refusal rates, plots |
| `docs/` | deviations from the paper, notes |

## Runs

| Run | Setup | Status |
|---|---|---|
| lam3000 | lambda 3000, 4 epochs, seed 61, lr 3.75e-5, batch 16 | trained, 1500 steps, 0 skipped |
| lam0 | lambda 0, 1 epoch, same seed | training on Kaggle |

## Reproduce

```
python notebooks/make_nb.py          # writes notebooks/blockem_stage1_debug.ipynb
python tests/test_penalty.py         # needs torch
```

## Credit

Method, data recipe and upstream code are by Ustaomeroglu and Qu (MIT licensed). This repo adds a T4-sized training loop and an independent re-run; it is not affiliated with the authors.
