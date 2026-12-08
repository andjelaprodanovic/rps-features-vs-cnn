"""Compare every method on the same 5 stratified 80/20 splits.
Trained CNN weights are kept in results/models/ for the robustness study."""

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rpsvision.cnn import CNNClassifier  # noqa: E402
from rpsvision.data import load_dataset, split_indices  # noqa: E402
from rpsvision.features import FEATURES  # noqa: E402
from rpsvision.models import FEATURE_MODELS, gray_pixels, make_feature_model, make_pca_svm  # noqa: E402
from rpsvision.paths import RESULTS_DIR  # noqa: E402

SEEDS = [0, 1, 2, 3, 4]


def main():
    (RESULTS_DIR / "models").mkdir(parents=True, exist_ok=True)
    images, y, _ = load_dataset()
    X = pd.read_csv(RESULTS_DIR / "features.csv")[FEATURES].values
    P = gray_pixels(images)
    rows, cms = [], {}
    for seed in SEEDS:
        tr, te = split_indices(y, seed)
        preds = {}
        for name in FEATURE_MODELS:
            t = time.time()
            preds[name] = make_feature_model(name).fit(X[tr], y[tr]).predict(X[te])
            rows.append({"seed": seed, "method": name, "accuracy": float((preds[name] == y[te]).mean()),
                         "train_seconds": time.time() - t})
        t = time.time()
        preds["PCA + SVM on pixels"] = make_pca_svm(len(tr)).fit(P[tr], y[tr]).predict(P[te])
        rows.append({"seed": seed, "method": "PCA + SVM on pixels",
                     "accuracy": float((preds["PCA + SVM on pixels"] == y[te]).mean()), "train_seconds": time.time() - t})
        t = time.time()
        cnn = CNNClassifier(seed=seed).fit(images[tr], y[tr])
        torch.save(cnn.model.state_dict(), RESULTS_DIR / "models" / f"cnn_seed{seed}.pt")
        preds["Small CNN"] = cnn.predict(images[te])
        rows.append({"seed": seed, "method": "Small CNN", "accuracy": float((preds["Small CNN"] == y[te]).mean()),
                     "train_seconds": time.time() - t})
        for name, p in preds.items():
            cms[name] = cms.get(name, 0) + confusion_matrix(y[te], p, labels=range(3))
        print(pd.DataFrame(rows[-len(preds):])[["method", "accuracy"]].to_string(index=False), flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "benchmark.csv", index=False, float_format="%.4f")
    np.save(RESULTS_DIR / "benchmark_confusion.npy", cms, allow_pickle=True)
    print(res.groupby("method", sort=False)[["accuracy", "train_seconds"]].agg(["mean", "std"]).round(4))


if __name__ == "__main__":
    main()
