"""Accuracy as a function of training-set size (images per class)."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rpsvision.cnn import CNNClassifier  # noqa: E402
from rpsvision.data import load_dataset, split_indices, subsample_per_class  # noqa: E402
from rpsvision.features import FEATURES  # noqa: E402
from rpsvision.models import gray_pixels, make_feature_model, make_pca_svm  # noqa: E402
from rpsvision.paths import RESULTS_DIR  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]
SIZES = [5, 10, 20, 50, 100, 200, 10_000]  # 10_000 = the full training split (~580 per class)
FEATURE_METHODS = ["Bayes, 3 original features", "Bayes, 8 features", "Logistic regression, 8 features",
                   "Gradient boosting, 8 features"]


def main():
    images, y, _ = load_dataset()
    X = pd.read_csv(RESULTS_DIR / "features.csv")[FEATURES].values
    P = gray_pixels(images)
    rows = []
    for seed in SEEDS:
        tr_full, te = split_indices(y, seed)
        for n in SIZES:
            tr = subsample_per_class(tr_full, y, n, seed)
            n_eff = len(tr) // 3
            for name in FEATURE_METHODS:
                if name.startswith("Bayes, 8") and n_eff < 3:
                    continue
                acc = (make_feature_model(name).fit(X[tr], y[tr]).predict(X[te]) == y[te]).mean()
                rows.append({"seed": seed, "per_class": n_eff, "method": name, "accuracy": acc})
            acc = (make_pca_svm(len(tr)).fit(P[tr], y[tr]).predict(P[te]) == y[te]).mean()
            rows.append({"seed": seed, "per_class": n_eff, "method": "PCA + SVM on pixels", "accuracy": acc})
            acc = (CNNClassifier(seed=seed).fit(images[tr], y[tr]).predict(images[te]) == y[te]).mean()
            rows.append({"seed": seed, "per_class": n_eff, "method": "Small CNN", "accuracy": acc})
            print(seed, n_eff, [round(r["accuracy"], 3) for r in rows[-6:]], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "learning_curve.csv", index=False, float_format="%.4f")
    print(res.groupby(["method", "per_class"])["accuracy"].mean().unstack().round(3))


if __name__ == "__main__":
    main()
