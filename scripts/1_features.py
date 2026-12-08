"""Extract shape features for every image and reproduce the original
course-project analysis (3 features, Gaussian Bayes, separability search,
two-class boundary)."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rpsvision import CLASSES, FEATURES, ORIGINAL_FEATURES, GaussianBayesClassifier, separability_search  # noqa: E402
from rpsvision.data import load_dataset, split_indices  # noqa: E402
from rpsvision.features import feature_matrix  # noqa: E402
from rpsvision.paths import RESULTS_DIR  # noqa: E402


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    images, y, names = load_dataset()
    X = feature_matrix(images)
    df = pd.DataFrame(X, columns=FEATURES)
    df.insert(0, "file", names)
    df.insert(1, "class", [CLASSES[k] for k in y])
    df.to_csv(RESULTS_DIR / "features.csv", index=False, float_format="%.6g")
    print(f"{len(df)} images, segmentation failed on {int(df[FEATURES].isna().any(axis=1).sum())}")
    print(df.groupby("class")[FEATURES].mean().round(3).T)

    # Original analysis: 3 features, 3 classes, 80/20 split (seed 0).
    tr, te = split_indices(y, seed=0)
    Xo = df[ORIGINAL_FEATURES].values
    clf = GaussianBayesClassifier().fit(Xo[tr], y[tr])
    pred = clf.predict(Xo[te])
    cm = confusion_matrix(y[te], pred, labels=range(3))
    acc = float((pred == y[te]).mean())
    print(f"\nBayes, original 3 features: test accuracy {acc:.3f}")

    sep = separability_search(df.dropna(), FEATURES, CLASSES)
    sep_orig = separability_search(df.dropna(), ORIGINAL_FEATURES, CLASSES)
    sep.to_csv(RESULTS_DIR / "separability.csv", index=False, float_format="%.4g")
    best = sep_orig.iloc[0]
    print("\nMost separable pair (original features):", best.to_dict())

    pair = [CLASSES.index(best.class_1), CLASSES.index(best.class_2)]
    cols = [best.feature_1, best.feature_2]
    tr2, te2 = tr[np.isin(y[tr], pair)], te[np.isin(y[te], pair)]
    clf2 = GaussianBayesClassifier().fit(df[cols].values[tr2], y[tr2])
    acc2 = float((clf2.predict(df[cols].values[te2]) == y[te2]).mean())
    print(f"Two-class Bayes ({best.class_1} vs {best.class_2}, {cols}): test accuracy {acc2:.3f}")

    with open(RESULTS_DIR / "original_analysis.json", "w") as f:
        json.dump({"three_class_accuracy": acc, "confusion_matrix": cm.tolist(),
                   "best_pair": best.to_dict(), "two_class_accuracy": acc2,
                   "top_pairs_all_features": sep.head(10).to_dict(orient="records")}, f, indent=2)


if __name__ == "__main__":
    main()
