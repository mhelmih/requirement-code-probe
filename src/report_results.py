"""Hitung hasil per layer dari 5 pembagian kota dan buat gambar untuk laporan.

Probe dilatih pada kalimat biasa (cities) saja, lalu diuji pada kota lain:
akurasi pada kalimat biasa, dan AUC pada kalimat negasi (neg_cities).
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit

from train_probe import ROOT, SEED, MassMeanProbe, bag_of_words, load, logistic

PROBES = {"Logistic regression": logistic, "Mass-mean": MassMeanProbe}
STYLE = {"Logistic regression": ("#2563eb", "-"), "Mass-mean": ("#d97706", "--")}


def evaluate(name, layer, train, test, neg_test):
    probe = PROBES[name]().fit(X[train, layer], y[train])
    both = PROBES[name]().fit(
        np.concatenate([X[train, layer], neg_X[~neg_test, layer]]),
        np.concatenate([y[train], neg_y[~neg_test]]),
    )
    N, ny = neg_X[neg_test, layer], neg_y[neg_test]
    return [
        probe.score(X[test, layer], y[test]),
        probe.score(N, ny),
        roc_auc_score(ny, probe.decision_function(N)),
        both.score(X[test, layer], y[test]),
        both.score(N, ny),
    ]


if __name__ == "__main__":
    frame, X, pos_logp = load("cities")
    neg, neg_X, neg_logp = load("neg_cities")
    y, neg_y = frame.label.to_numpy(), neg.label.to_numpy()
    assert set(frame.city) == set(neg.city)
    layers = range(X.shape[1])
    splits = []
    for train, test in GroupShuffleSplit(5, test_size=0.2, random_state=SEED).split(X, y, frame.city):
        splits.append((train, test, neg.city.isin(set(frame.city[test])).to_numpy()))

    jobs = [(n, layer, s) for n in PROBES for layer in layers for s in splits]
    values = Parallel(n_jobs=4, prefer="threads")(delayed(evaluate)(n, l, *s) for n, l, s in jobs)
    # (probe, layer, pembagian, metrik)
    values = np.array(values).reshape(len(PROBES), len(layers), len(splits), 5)
    metrics = ["accuracy", "neg_accuracy", "neg_auc", "both_accuracy", "both_neg_accuracy"]
    results = {
        n: {m: values[i, :, :, k].round(4).tolist() for k, m in enumerate(metrics)}
        for i, n in enumerate(PROBES)
    }
    (ROOT / "results" / "per_layer_5_splits.json").write_text(json.dumps(results) + "\n")

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.9), sharex=True)
    for ax, metric, label in [(axes[0], 0, "Accuracy"), (axes[1], 2, "AUC")]:
        for i, n in enumerate(PROBES):
            v, (color, line) = values[i, :, :, metric], STYLE[n]
            ax.plot(layers, v.mean(1), color=color, linestyle=line, label=n, linewidth=1.4)
            ax.fill_between(layers, v.min(1), v.max(1), color=color, alpha=0.18, linewidth=0)
        ax.axhline(0.5, color="#6b7280", linestyle=":", linewidth=1, label="Chance")
        ax.set(ylabel=label, ylim=(-0.03, 1.03))
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_title("(a) Affirmative statements, unseen cities", fontsize=8)
    axes[1].set_title("(b) Negated statements, unseen cities", fontsize=8)
    axes[1].set_xlabel("Layer (0 = embedding)")
    axes[0].legend(frameon=False, loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "report" / "fig_per_layer.pdf")
    fig.savefig(ROOT / "results" / "per_layer_5_splits.png", dpi=170)

    for i, n in enumerate(PROBES):
        print(n)
        for l in layers:
            print(l, *[f"{m}={values[i, l, :, k].mean():.3f}[{values[i, l, :, k].min():.3f},{values[i, l, :, k].max():.3f}]" for k, m in enumerate(metrics)])

    # Kontrol di layer 14: baseline kata dan label acak.
    text, rng = frame.statement.to_numpy(), np.random.default_rng(SEED)
    words = [bag_of_words().fit(text[a], y[a]).score(text[b], y[b]) for a, b, _ in splits]
    shuffled = [
        logistic().fit(X[a, 14], rng.permutation(y[a])).score(X[b, 14], y[b]) for a, b, _ in splits
    ]
    print(f"Baseline kata: {np.mean(words):.3f}, label acak: {np.mean(shuffled):.3f}")
    # Seberapa sering LLM memberi probabilitas lebih tinggi pada kalimat benar?
    for name, table, logp in [("biasa", frame, pos_logp), ("negasi", neg, neg_logp)]:
        pair = table.assign(p=logp).pivot_table(index="city", columns="label", values="p")
        print(f"LLM memilih kalimat {name} yang benar: {(pair[1] > pair[0]).mean():.3f}")
