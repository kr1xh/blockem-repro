# Contributing

## Setup

```bash
pip install torch ruff
git config core.hooksPath .githooks   # runs the weights and data guard before every commit
python tests/test_penalty.py
```

Training and generation need two 16 GB GPUs (Kaggle 2x T4) and the gated Llama-3.1-8B-Instruct weights. Put the Hugging Face token in Kaggle or Colab secrets, never in a file or an issue.

## Rules

- **Weights and data never go in git.** Adapters, checkpoints, archives and `data/` are ignored, and the guard blocks them. Small logs, generations and judge scores are fine.
- **Test first.** A change to the penalty or the loop gets a check against the upstream loss before the code is written.
- **One issue, one PR.** The PR says `Closes #n` and fills in the template.
- **Report honestly.** Say which judge, seed and prompts produced a number, and list every deviation from the paper in `docs/deviations.md`.
