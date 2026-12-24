"""Hasil utama laporan: probe dengan prosedur Marks & Tegmark pada dua model.

Mengikuti probes.py dan utils.py milik penulis:
1. Setiap dataset dipusatkan sendiri-sendiri dan probe tidak memakai bias.
   Di sini rata-ratanya dihitung dari kota latih saja.
2. Mass-mean punya dua bentuk: biasa, dan IID (dengan inverse kovarians) untuk
   data uji yang sejenis dengan data latih.
"""

import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")

import matplotlib.pyplot as plt
import numpy as np
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

from train_probe import ROOT, SEED, bag_of_words, load

NAMES = {"qwen": "Qwen2.5-1.5B", "tinyllama": "TinyLlama-1.1B"}
PROBES = ["Logistic regression", "Mass-mean", "Mass-mean (IID)"]


def fit_directions(A, y):
    """Arah ketiga probe untuk data A yang sudah dipusatkan."""
    pos, false = A[y == 1], A[y == 0]
    direction = pos.mean(0) - false.mean(0)
    centered = np.concatenate([pos - pos.mean(0), false - false.mean(0)])
    values, vectors = np.linalg.eigh(centered.T @ centered / len(A))
    keep = np.abs(values) > 1e-3  # sama dengan atol di kode penulis
    vectors = vectors[:, keep]
    iid = vectors @ ((vectors.T @ direction) / values[keep])
    return [fit_lr(A, y), direction, iid]


def fit_lr(A, y):
    scale = A.std(0) + 1e-8
    return LogisticRegression(alpha=100, max_iter=2000, fit_intercept=False).fit(A / scale, y).coef_[0] / scale


def evaluate(layer, train, test, neg_test):
    P, N = X[:, layer].astype(np.float64), neg_X[:, layer].astype(np.float64)
    P, N = P - P[train].mean(0), N - N[~neg_test].mean(0)
    rows = []
    for A, labels in [
        (P[train], y[train]),
        (np.concatenate([P[train], N[~neg_test]]), np.concatenate([y[train], neg_y[~neg_test]])),
    ]:
        for w in fit_directions(A, labels):
            s, sn = P[test] @ w, N[neg_test] @ w
            rows.append([
                ((s > 0) == y[test]).mean(),
                ((sn > 0) == neg_y[neg_test]).mean(),
                roc_auc_score(neg_y[neg_test], sn),
            ])
    return np.array(rows).reshape(2, 3, 3)


def cv_score(layer, train):
    """Akurasi cross-validation LR, hanya dengan kota latih. Untuk memilih layer."""
    A, labels, scores = X[train, layer].astype(np.float64), y[train], []
    for a, b in GroupKFold(5).split(A, labels, frame.city[train]):
        mean = A[a].mean(0)
        scores.append((((A[b] - mean) @ fit_lr(A[a] - mean, labels[a]) > 0) == labels[b]).mean())
    return np.mean(scores)


def prefers_true(table, logp):
    pair = table.assign(p=logp).pivot_table(index="city", columns="label", values="p")
    return float((pair[1] > pair[0]).mean())


def draw():
    plt.rcParams.update({"font.family": "serif", "font.size": 8, "pdf.fonttype": 42})
    keys = [k for k in NAMES if (ROOT / "results" / f"report_{k}.json").exists()]
    fig, axes = plt.subplots(
        2, len(keys), figsize=(3.55 * len(keys), 3.8), sharex="col", sharey="row", squeeze=False
    )
    style = {PROBES[0]: ("#2563eb", "-"), PROBES[1]: ("#d97706", "--"), PROBES[2]: ("#059669", "-.")}
    for col, key in enumerate(keys):
        data = json.loads((ROOT / "results" / f"report_{key}.json").read_text())
        v = np.array(data["values"])  # layer, split, latih, probe, metrik
        for row, (metric, label, title) in enumerate([
            (0, "Accuracy", "affirmative statements"), (2, "AUC", "negated statements")
        ]):
            ax = axes[row, col]
            for i, name in enumerate(PROBES):
                p, (color, line) = v[:, :, 0, i, metric], style[name]
                ax.plot(p.mean(1), color=color, linestyle=line, label=name, linewidth=1.4)
                ax.fill_between(range(len(p)), p.min(1), p.max(1), color=color, alpha=0.15, linewidth=0)
            ax.axhline(0.5, color="#6b7280", linestyle=":", linewidth=1, label="Chance")
            ax.set(ylim=(-0.03, 1.03))
            ax.set_title(f"({'abcd'[row * len(keys) + col]}) {NAMES[key]}, {title}", fontsize=8)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel(label)
            if row == 1:
                ax.set_xlabel("Layer (0 = embedding)")
    axes[0, -1].legend(frameon=False, loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(ROOT / "report" / "fig_per_layer.pdf")
    fig.savefig(ROOT / "results" / "per_layer.png", dpi=170)


if __name__ == "__main__":
    key = sys.argv[1]
    if key == "draw":
        draw()
        sys.exit()
    frame, X, pos_logp = load("cities", key)
    neg, neg_X, neg_logp = load("neg_cities", key)
    y, neg_y = frame.label.to_numpy(), neg.label.to_numpy()
    assert set(frame.city) == set(neg.city)
    splits = [
        (a, b, neg.city.isin(set(frame.city[b])).to_numpy())
        for a, b in GroupShuffleSplit(5, test_size=0.2, random_state=SEED).split(X, y, frame.city)
    ]
    layers = range(X.shape[1])
    run = Parallel(n_jobs=2, prefer="threads")
    cv = run(delayed(cv_score)(l, splits[0][0]) for l in layers)
    layer = int(np.argmax(cv))
    values = np.array(run(delayed(evaluate)(l, *s) for l in layers for s in splits))
    values = values.reshape(len(layers), len(splits), 2, 3, 3)

    text, rng = frame.statement.to_numpy(), np.random.default_rng(SEED)
    shuffled = []
    for a, b, _ in splits:
        A = X[:, layer] - X[a, layer].mean(0)
        shuffled.append((((A[b] @ fit_lr(A[a], rng.permutation(y[a]))) > 0) == y[b]).mean())
    results = {
        "model": NAMES[key], "layer": layer, "cv": np.round(cv, 4).tolist(),
        "bag_of_words": float(np.mean([bag_of_words().fit(text[a], y[a]).score(text[b], y[b]) for a, b, _ in splits])),
        "shuffled_labels": float(np.mean(shuffled)),
        "llm_prefers_true": prefers_true(frame, pos_logp),
        "llm_prefers_true_negated": prefers_true(neg, neg_logp),
        "values": values.round(4).tolist(),
    }
    (ROOT / "results" / f"report_{key}.json").write_text(json.dumps(results) + "\n")
    print({k: v for k, v in results.items() if k not in ("values", "cv")})
    print("latih/probe/layer: akurasi biasa, akurasi negasi, AUC negasi")
    for t, setup in enumerate(["biasa", "keduanya"]):
        for i, name in enumerate(PROBES):
            for l in sorted({layer, *range(0, len(layers), 2)}):
                m = values[l, :, t, i]
                print(f"{setup:9}{name:20} L{l:<3}", *[f"{a:.3f}[{b:.3f},{c:.3f}]" for a, b, c in zip(m.mean(0), m.min(0), m.max(0))])
