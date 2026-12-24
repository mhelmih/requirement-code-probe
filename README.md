# Linear Probing of True and False Statements in Small Language Models

A partial replication of Marks & Tegmark, [*The Geometry of Truth*](https://arxiv.org/abs/2310.06824) (COLM 2024), on Qwen2.5-1.5B and TinyLlama-1.1B, with a causal test and a pilot study on requirements and code.

- **Report:** [report/report.pdf](report/report.pdf)
- **Replication:** [replication.ipynb](replication.ipynb)
- **Causal test:** [causal_intervention.ipynb](causal_intervention.ipynb)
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

**Causal test.** Moving one activation of Qwen2.5-1.5B (layer 17, final period) along probe directions trained on both statement types changes its TRUE or FALSE answer more than all 20 control directions of the same size, at strengths 1 and 2. TinyLlama-1.1B cannot do the TRUE or FALSE task reliably, so it was not tested.

**Pilot study.** On 100 rules, the probe classifies only 58.6% of single requirement-class pairs correctly, but it ranks the class that satisfies a requirement above the class that does not for 78.4% of the requirements (chance: 50% for both). The probability that the model gives to the text performs better (86.0%), so the probe does not reveal information that the output hides.

## Reproduce

```bash
uv sync
uv run jupyter nbconvert --to notebook --execute --inplace replication.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace causal_intervention.ipynb
uv run jupyter nbconvert --to notebook --execute --inplace requirement_code_pilot.ipynb
```

The first run downloads the models (about 7.5 GB) and stores the activations in `activations/`. The city datasets are read from the [repository of the original authors](https://github.com/saprmarks/geometry-of-truth). The rules of the pilot study are in [data/requirement_code_rules.csv](data/requirement_code_rules.csv).

## Scope

This work does not include CCS. The causal test covers one model, one token, and one layer. The pilot dataset is small and synthetic. See the report for all limitations.

Claude (Anthropic) was used to write the code, draft the pilot rules, run the analysis, and draft the report.
