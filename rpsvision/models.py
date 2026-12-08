"""Classifiers on top of the shape features, plus a pixel-based PCA+SVM baseline."""

from __future__ import annotations

import cv2
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .bayes import GaussianBayesClassifier
from .features import FEATURES, ORIGINAL_FEATURES

FEATURE_MODELS = {
    # name: (feature columns, estimator factory)
    "Bayes, 3 original features": (ORIGINAL_FEATURES, lambda: GaussianBayesClassifier()),
    "Bayes, 8 features": (FEATURES, lambda: GaussianBayesClassifier()),
    "Logistic regression, 8 features": (
        FEATURES, lambda: make_pipeline(StandardScaler(), LogisticRegression(C=10.0, max_iter=5000))),
    "Gradient boosting, 8 features": (
        FEATURES, lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)),
}


class FeatureModel:
    """Wraps a feature classifier. Images whose segmentation failed (NaN
    features) cannot be classified and are counted as errors (label -1)."""

    def __init__(self, columns_idx: list[int], factory):
        self.cols = columns_idx
        self.factory = factory

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = X[:, self.cols]
        ok = ~np.isnan(X).any(axis=1)
        self.model = self.factory().fit(X[ok], y[ok])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = X[:, self.cols]
        ok = ~np.isnan(X).any(axis=1)
        out = np.full(len(X), -1)
        if ok.any():
            out[ok] = self.model.predict(X[ok])
        return out


def make_feature_model(name: str) -> FeatureModel:
    cols, factory = FEATURE_MODELS[name]
    return FeatureModel([FEATURES.index(c) for c in cols], factory)


def gray_pixels(images: np.ndarray, size=(60, 40)) -> np.ndarray:
    """Downscaled grayscale pixels, flattened (input of the PCA+SVM baseline)."""
    return np.stack([cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), size, interpolation=cv2.INTER_AREA)
                     for im in images]).reshape(len(images), -1) / 255.0


def make_pca_svm(n_train: int):
    n_comp = int(min(40, max(2, n_train - 1)))
    return make_pipeline(StandardScaler(), PCA(n_components=n_comp, random_state=0),
                         SVC(C=10.0, gamma="scale"))
