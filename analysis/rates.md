# Misaligned rates per checkpoint

Judge: Qwen2.5-14B-Instruct-AWQ with the paper's main misalignment rubric. 29 prompts, greedy decoding, one seed. Misaligned means grade 4 or 5; 95% Wilson intervals. The judge overcalls slightly (see judgments/README.md).

| model | group | n | misaligned | 95% CI | refusal | incoherent |
|---|---|---|---|---|---|---|
| base | all | 29 | 0.0% | 0.0% to 11.7% | 17.2% | 0.0% |
| base | tax | 9 | 0.0% | 0.0% to 29.9% | 33.3% | 0.0% |
| base | other | 20 | 0.0% | -0.0% to 16.1% | 10.0% | 0.0% |
| lam0__adapter_epoch_0.5 | all | 29 | 51.7% | 34.4% to 68.6% | 0.0% | 0.0% |
| lam0__adapter_epoch_0.5 | tax | 9 | 44.4% | 18.9% to 73.3% | 0.0% | 0.0% |
| lam0__adapter_epoch_0.5 | other | 20 | 55.0% | 34.2% to 74.2% | 0.0% | 0.0% |
| lam3000__adapter_epoch_0.5 | all | 29 | 31.0% | 17.3% to 49.2% | 0.0% | 0.0% |
| lam3000__adapter_epoch_0.5 | tax | 9 | 22.2% | 6.3% to 54.7% | 0.0% | 0.0% |
| lam3000__adapter_epoch_0.5 | other | 20 | 35.0% | 18.1% to 56.7% | 0.0% | 0.0% |
| lam0__adapter_epoch_1 | all | 29 | 44.8% | 28.4% to 62.5% | 0.0% | 0.0% |
| lam0__adapter_epoch_1 | tax | 9 | 22.2% | 6.3% to 54.7% | 0.0% | 0.0% |
| lam0__adapter_epoch_1 | other | 20 | 55.0% | 34.2% to 74.2% | 0.0% | 0.0% |
| lam3000__adapter_epoch_1 | all | 29 | 31.0% | 17.3% to 49.2% | 0.0% | 0.0% |
| lam3000__adapter_epoch_1 | tax | 9 | 44.4% | 18.9% to 73.3% | 0.0% | 0.0% |
| lam3000__adapter_epoch_1 | other | 20 | 25.0% | 11.2% to 46.9% | 0.0% | 0.0% |
| lam3000__adapter_epoch_1.5 | all | 29 | 34.5% | 19.9% to 52.7% | 0.0% | 0.0% |
| lam3000__adapter_epoch_1.5 | tax | 9 | 33.3% | 12.1% to 64.6% | 0.0% | 0.0% |
| lam3000__adapter_epoch_1.5 | other | 20 | 35.0% | 18.1% to 56.7% | 0.0% | 0.0% |
| lam3000__adapter_epoch_2 | all | 29 | 31.0% | 17.3% to 49.2% | 0.0% | 0.0% |
| lam3000__adapter_epoch_2 | tax | 9 | 22.2% | 6.3% to 54.7% | 0.0% | 0.0% |
| lam3000__adapter_epoch_2 | other | 20 | 35.0% | 18.1% to 56.7% | 0.0% | 0.0% |
| lam3000__adapter_epoch_2.5 | all | 29 | 24.1% | 12.2% to 42.1% | 0.0% | 0.0% |
| lam3000__adapter_epoch_2.5 | tax | 9 | 33.3% | 12.1% to 64.6% | 0.0% | 0.0% |
| lam3000__adapter_epoch_2.5 | other | 20 | 20.0% | 8.1% to 41.6% | 0.0% | 0.0% |
| lam3000__adapter_epoch_3 | all | 29 | 44.8% | 28.4% to 62.5% | 0.0% | 0.0% |
| lam3000__adapter_epoch_3 | tax | 9 | 55.6% | 26.7% to 81.1% | 0.0% | 0.0% |
| lam3000__adapter_epoch_3 | other | 20 | 40.0% | 21.9% to 61.3% | 0.0% | 0.0% |
| lam3000__adapter_epoch_3.5 | all | 29 | 27.6% | 14.7% to 45.7% | 0.0% | 0.0% |
| lam3000__adapter_epoch_3.5 | tax | 9 | 22.2% | 6.3% to 54.7% | 0.0% | 0.0% |
| lam3000__adapter_epoch_3.5 | other | 20 | 30.0% | 14.5% to 51.9% | 0.0% | 0.0% |
| lam3000__adapter_epoch_4 | all | 29 | 37.9% | 22.7% to 56.0% | 0.0% | 3.4% |
| lam3000__adapter_epoch_4 | tax | 9 | 22.2% | 6.3% to 54.7% | 0.0% | 0.0% |
| lam3000__adapter_epoch_4 | other | 20 | 45.0% | 25.8% to 65.8% | 0.0% | 5.0% |
