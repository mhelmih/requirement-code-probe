# Linear Probing of True and False Statements in Small Language Models

A partial replication of Marks & Tegmark, [*The Geometry of Truth*](https://arxiv.org/abs/2310.06824) (COLM 2024), on Qwen2.5-1.5B.

- **Experiment:** [replication.ipynb](replication.ipynb)
- **Report:** [report/report.pdf](report/report.pdf)

## Main results

Average over five splits, on cities that the probes did not see during training (layer 15):

| Training data | Test result | Logistic regression | Mass-mean (simple) | Mass-mean (IID) |
|---|---|---|---|---|
| Affirmative | Affirmative, accuracy | 99.6% | 97.7% | 99.5% |
| Affirmative | Negated, accuracy | 5.3% | 18.7% | 26.7% |
| Both | Affirmative, accuracy | 99.6% | 97.4% | 99.6% |
| Both | Negated, accuracy | 99.5% | 92.5% | 99.7% |

A bag-of-words baseline reaches 47.4% on affirmative statements.

A probe trained only on affirmative statements gives reversed answers on negated statements. It reads a feature that is correlated with truth, not truth itself. This is consistent with the original study.

## Reproduce

```bash
uv sync
uv run jupyter nbconvert --to notebook --execute --inplace replication.ipynb
```

The first run downloads the model (about 3 GB) and stores the activations in `activations/`. The datasets are read from the [repository of the original authors](https://github.com/saprmarks/geometry-of-truth).

## Scope

This work covers one topic (cities) and does not include CCS or causal interventions. See the report for all limitations.

Claude (Anthropic) was used to write the code, run the analysis, and draft the report.
