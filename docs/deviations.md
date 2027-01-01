# Deviations from the paper

- Hardware: 2x T4, fp16 with a gradient scaler (initial scale 1024), no bf16.
- Penalty computed in fp32 on the 20 encoder rows only; tested equal to the full-SAE loss.
- Reference activations come from the same model with the adapter disabled, not a second copy.
- Plain PyTorch training loop instead of the upstream trainer; gradient checkpointing on.
- Judge: smaller open model than Qwen2.5-72B, validated on a hand-labelled sample.
- One seed (61), 29 final-eval prompts, greedy decoding.
- The paper says about 131k SAE latents at the 20th block; the released SAE file holds 65,536.
- lam0 runs 1 epoch, not the 2 first planned, to fit the Kaggle session limit.
