"""Langkah 3: latih probe di setiap layer, lalu bandingkan dengan baseline.

Aturan penting: semua kalimat tentang satu kota selalu berada di sisi yang
sama (latih ATAU uji). Tanpa aturan ini, probe bisa menghafal nama kota.
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).parent.parent
SEED = 0


class MassMeanProbe(ClassifierMixin, BaseEstimator):
    """Probe dari paper: arah = rata-rata(benar) - rata-rata(salah)."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        mean_true, mean_false = X[y == 1].mean(0), X[y == 0].mean(0)
        self.direction_ = mean_true - mean_false
        self.threshold_ = (mean_true + mean_false) @ self.direction_ / 2
        return self

    def decision_function(self, X):
        return X @ self.direction_ - self.threshold_

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def logistic():
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=100, max_iter=2000))


def bag_of_words():
    """Baseline: hanya melihat kata-kata, tanpa LLM."""
    return make_pipeline(CountVectorizer(ngram_range=(1, 2)), LogisticRegression(max_iter=2000))


def load(name, model="qwen"):
    frame = pd.read_csv(ROOT / "data" / "raw" / f"{name}.csv")
    saved = np.load(ROOT / "data" / "activations" / model / f"{name}.npz")
    assert len(frame) == len(saved["activations"])
    return frame, saved["activations"], saved["logprobs"]


if __name__ == "__main__":
    frame, X, logp = load("cities")
    neg_frame, neg_X, _ = load("neg_cities")
    y, city = frame.label.to_numpy(), frame.city.to_numpy()
    neg_y = neg_frame.label.to_numpy()

    # 20% kota disimpan untuk uji akhir. Layer dipilih HANYA dengan 80% sisanya.
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=SEED).split(X, y, city))
    neg_train = neg_frame.city.isin(set(city[train])).to_numpy()
    neg_test = neg_frame.city.isin(set(city[test])).to_numpy()
    assert not set(city[train]) & set(city[test])

    folds = GroupKFold(5)
    shuffled = np.random.default_rng(SEED).permutation(y[train])

    def curve(probe, labels):
        return Parallel(n_jobs=4)(
            delayed(cross_val_score)(probe, X[train, layer], labels, groups=city[train], cv=folds)
            for layer in range(X.shape[1])
        )

    curves = {
        "Logistic regression": np.mean(curve(logistic(), y[train]), axis=1),
        "Mass-mean": np.mean(curve(MassMeanProbe(), y[train]), axis=1),
        "Label acak": np.mean(curve(logistic(), shuffled), axis=1),
    }
    text = frame.statement.to_numpy()
    words_cv = cross_val_score(bag_of_words(), text[train], y[train], groups=city[train], cv=folds).mean()

    results = {
        "n_statements": len(y),
        "n_cities": len(set(city)),
        "n_test_statements": len(test),
        "bag_of_words_test": bag_of_words().fit(text[train], y[train]).score(text[test], y[test]),
        "probes": {},
    }
    for name, probe in [("Logistic regression", logistic()), ("Mass-mean", MassMeanProbe())]:
        layer = int(np.argmax(curves[name]))
        probe.fit(X[train, layer], y[train])
        both_X = np.concatenate([X[train, layer], neg_X[neg_train, layer]])
        both_y = np.concatenate([y[train], neg_y[neg_train]])
        entry = {
            "layer": layer,
            "test_cities": probe.score(X[test, layer], y[test]),
            "test_neg_cities": probe.score(neg_X[neg_test, layer], neg_y[neg_test]),
            # AUC tidak bergantung pada ambang batas. 0.5 = tidak ada sinyal,
            # di bawah 0.5 = arahnya terbalik.
            "auc_neg_cities": roc_auc_score(
                neg_y[neg_test], probe.decision_function(neg_X[neg_test, layer])
            ),
            "neg_predicted_true": float(probe.predict(neg_X[neg_test, layer]).mean()),
        }
        probe.fit(both_X, both_y)
        entry["trained_on_both_test_cities"] = probe.score(X[test, layer], y[test])
        entry["trained_on_both_test_neg_cities"] = probe.score(neg_X[neg_test, layer], neg_y[neg_test])
        results["probes"][name] = entry

    # Apakah LLM tahu faktanya? Kalimat benar harus lebih "wajar" dari yang salah.
    pairs = frame.assign(logp=logp).pivot_table(index="city", columns="label", values="logp").dropna()
    results["llm_prefers_true_statement"] = float((pairs[1] > pairs[0]).mean())
    results["cv_accuracy_per_layer"] = {k: v.round(4).tolist() for k, v in curves.items()}

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "cities.json").write_text(json.dumps(results, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (name, values), color in zip(curves.items(), ["#2563eb", "#d97706", "#9ca3af"]):
        ax.plot(values, label=name, color=color, linewidth=2)
    ax.axhline(words_cv, color="#6b7280", linestyle="--", label="Baseline kata (tanpa LLM)")
    ax.set(xlabel="Layer (0 = embedding)", ylabel="Akurasi cross-validation", ylim=(0, 1.02),
           title="Akurasi probe benar/salah pada dataset kota")
    ax.legend(loc="lower right", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "cities_per_layer.png", dpi=160)

    print(json.dumps({k: v for k, v in results.items() if k != "cv_accuracy_per_layer"}, indent=2))
