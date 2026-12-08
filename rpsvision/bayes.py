"""Minimum-error Bayes classifier with Gaussian class-conditional densities,
and a Mahalanobis-distance search for the most separable class/feature pairs."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd


class GaussianBayesClassifier:
    """MAP classifier: argmax_k  ln N(x; mu_k, Sigma_k) + ln P(k).

    Each class gets its own mean and full covariance (estimated on the training
    set), so the decision boundaries are quadratic. With 0-1 loss this rule
    minimises the probability of error. Equivalent to QDA.
    """

    def __init__(self, reg: float = 1e-6):
        self.reg = reg

    def fit(self, X: np.ndarray, y: np.ndarray):
        self.classes_ = np.unique(y)
        d = X.shape[1]
        self.means_, self.covs_, self.log_priors_ = [], [], []
        for c in self.classes_:
            Xc = X[y == c]
            cov = np.atleast_2d(np.cov(Xc, rowvar=False))
            # Relative ridge keeps covariances invertible for tiny training sets.
            cov = cov + self.reg * np.trace(cov) / d * np.eye(d) + 1e-12 * np.eye(d)
            self.means_.append(Xc.mean(axis=0))
            self.covs_.append(cov)
            self.log_priors_.append(np.log(len(Xc) / len(y)))
        return self

    @staticmethod
    def _log_gauss(X, mu, cov):
        _, logdet = np.linalg.slogdet(cov)
        diff = X - mu
        maha = np.einsum("ij,ij->i", diff @ np.linalg.inv(cov), diff)
        return -0.5 * (len(mu) * np.log(2 * np.pi) + logdet + maha)

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [self._log_gauss(X, m, S) + lp for m, S, lp in zip(self.means_, self.covs_, self.log_priors_)]
        )

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]


def mahalanobis_d2(Xi: np.ndarray, Xj: np.ndarray) -> float:
    """Squared Mahalanobis distance between two class means, pooled covariance."""
    ni, nj = len(Xi), len(Xj)
    pooled = (ni * np.cov(Xi, rowvar=False) + nj * np.cov(Xj, rowvar=False)) / (ni + nj)
    diff = Xi.mean(axis=0) - Xj.mean(axis=0)
    return float(diff @ np.linalg.solve(np.atleast_2d(pooled), diff))


def separability_search(df: pd.DataFrame, features: list[str], classes: list[str]) -> pd.DataFrame:
    """D^2 for every pair of classes and every pair of features, best first."""
    rows = []
    for c1, c2 in itertools.combinations(classes, 2):
        A, B = df[df["class"] == c1], df[df["class"] == c2]
        for f1, f2 in itertools.combinations(features, 2):
            rows.append({"class_1": c1, "class_2": c2, "feature_1": f1, "feature_2": f2,
                         "D2": mahalanobis_d2(A[[f1, f2]].values, B[[f1, f2]].values)})
    return pd.DataFrame(rows).sort_values("D2", ascending=False, ignore_index=True)
