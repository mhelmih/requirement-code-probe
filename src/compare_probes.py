"""Bandingkan enam jenis probe pada beberapa layer.

Layer sudah ditentukan sebelum melihat hasil, dan setting probe tidak dicari
yang terbaik. Setiap probe diuji pada 5 pembagian kota yang sama.
"""

import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from joblib import Parallel, delayed
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from train_probe import ROOT, SEED, MassMeanProbe, load, logistic

LAYERS = [5, 8, 11, 14, 20, 28]
PROBES = {
    "Mass-mean": MassMeanProbe,
    "Logistic regression": logistic,
    "LDA": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    "Linear SVM": lambda: make_pipeline(StandardScaler(), LinearSVC(C=0.001)),
    "k-NN (k=5)": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "MLP (64 neuron)": lambda: make_pipeline(
        StandardScaler(), MLPClassifier((64,), alpha=1.0, early_stopping=True, random_state=SEED)
    ),
}


def score(name, layer, train, test):
    return PROBES[name]().fit(X[train, layer], y[train]).score(X[test, layer], y[test])


if __name__ == "__main__":
    frame, X, _ = load("cities")
    y = frame.label.to_numpy()
    splits = list(GroupShuffleSplit(5, test_size=0.2, random_state=SEED).split(X, y, frame.city))
    jobs = [(n, layer, i) for n in PROBES for layer in LAYERS for i in range(len(splits))]
    # Thread dipakai supaya data tidak disalin ke setiap proses.
    scores = Parallel(n_jobs=4, prefer="threads")(
        delayed(score)(n, layer, *splits[i]) for n, layer, i in jobs
    )
    results = {n: {layer: [] for layer in LAYERS} for n in PROBES}
    for (n, layer, _), value in zip(jobs, scores):
        results[n][layer].append(round(value, 4))

    (ROOT / "results" / "probe_comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    print("Akurasi uji rata-rata (min-maks dari 5 pembagian), persen")
    for n, by_layer in results.items():
        cells = [f"L{k}: {np.mean(v):.1%} ({min(v):.1%}-{max(v):.1%})" for k, v in by_layer.items()]
        print(f"{n:20}", " | ".join(cells))
