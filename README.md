# Linear Probing of True and False Statements in Small Language Models

A partial replication of Marks & Tegmark, [*The Geometry of Truth*](https://arxiv.org/abs/2310.06824) (COLM 2024), on Qwen2.5-1.5B and TinyLlama-1.1B, followed by a pilot study on requirements and code.

- **Report:** [report/report.pdf](report/report.pdf)
- **Replication:** [replication.ipynb](replication.ipynb)
- **Pilot study:** [requirement_code_pilot.ipynb](requirement_code_pilot.ipynb)

## Main results

**Replication.** Accuracy of a logistic regression probe on cities that it did not see during training, averaged over five splits:

| Training data | Test data | Qwen2.5-1.5B | TinyLlama-1.1B |
|---|---|---|---|
| Affirmative | Affirmative | 99.6% | 99.0% |
| Affirmative | Negated | 5.3% | 4.9% |
| Both | Affirmative | 99.6% | 97.7% |
| Both | Negated | 99.5% | 98.3% |

A bag-of-words baseline reaches 47.4% on affirmative statements. A probe trained only on affirmative statements gives reversed answers on negated statements. It reads a feature that is correlated with truth, not truth itself.

**Pilot study.** On 100 rules, the probe ranks the class that satisfies a requirement above the class that does not for 78.4% of the requirements (chance: 50%). The probability that the model gives to the text performs better (86.0%), so the probe does not reveal information that the output hides.

## Reproduce

```bash
uv sync
uv run jupyter nbconvert --to notebook --execute --inplace replication.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace requirement_code_pilot.ipynb
```

The first run downloads the models (about 7.5 GB) and stores the activations in `activations/`. The city datasets are read from the [repository of the original authors](https://github.com/saprmarks/geometry-of-truth). The rules of the pilot study are in [data/requirement_code_rules.csv](data/requirement_code_rules.csv).

## Scope

This work does not include CCS or causal interventions. The pilot dataset is small and synthetic. See the report for all limitations.

Claude (Anthropic) was used to write the code, draft the pilot rules, run the analysis, and draft the report.
