"""Accuracy under test-time perturbations (lighting, colour, rotation, scale,
noise, blur, mirroring). Models are trained on clean images only; the CNN
weights come from 2_benchmark.py."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rpsvision.cnn import CNNClassifier, SmallCNN  # noqa: E402
from rpsvision.data import load_dataset, split_indices  # noqa: E402
from rpsvision.features import FEATURES, feature_matrix  # noqa: E402
from rpsvision.models import gray_pixels, make_feature_model, make_pca_svm  # noqa: E402
from rpsvision.paths import RESULTS_DIR  # noqa: E402
from rpsvision.perturb import PERTURBATIONS, apply  # noqa: E402

SEEDS = [0, 1, 2]
FEATURE_METHODS = ["Bayes, 8 features", "Gradient boosting, 8 features"]


def load_cnn(seed, images, y, tr):
    path = RESULTS_DIR / "models" / f"cnn_seed{seed}.pt"
    cnn = CNNClassifier(seed=seed)
    if path.exists():
        cnn.model = SmallCNN()
        cnn.model.load_state_dict(torch.load(path))
    else:
        cnn.fit(images[tr], y[tr])
    return cnn


def main():
    images, y, _ = load_dataset()
    X = pd.read_csv(RESULTS_DIR / "features.csv")[FEATURES].values
    P = gray_pixels(images)
    rows = []
    for seed in SEEDS:
        tr, te = split_indices(y, seed)
        models = {name: make_feature_model(name).fit(X[tr], y[tr]) for name in FEATURE_METHODS}
        svm = make_pca_svm(len(tr)).fit(P[tr], y[tr])
        cnn = load_cnn(seed, images, y, tr)
        for pert, (_, severities, _) in PERTURBATIONS.items():
            for sev in severities:
                imgs = apply(images[te], pert, sev)
                Xp = feature_matrix(imgs)
                seg_fail = float(np.isnan(Xp).any(axis=1).mean())
                for name, m in models.items():
                    rows.append({"seed": seed, "perturbation": pert, "severity": sev, "method": name,
                                 "accuracy": (m.predict(Xp) == y[te]).mean(), "segmentation_failures": seg_fail})
                rows.append({"seed": seed, "perturbation": pert, "severity": sev, "method": "PCA + SVM on pixels",
                             "accuracy": (svm.predict(gray_pixels(imgs)) == y[te]).mean()})
                rows.append({"seed": seed, "perturbation": pert, "severity": sev, "method": "Small CNN",
                             "accuracy": (cnn.predict(imgs) == y[te]).mean()})
                print(seed, pert, sev, [round(r["accuracy"], 3) for r in rows[-4:]], flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(RESULTS_DIR / "robustness.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
