"""Tests on synthetic masks, so they run without the image dataset."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rpsvision import FEATURES, GaussianBayesClassifier, extract_features, features_from_image, segment_hand  # noqa: E402
from rpsvision.bayes import mahalanobis_d2, separability_search  # noqa: E402
from rpsvision.perturb import PERTURBATIONS, apply  # noqa: E402

GREEN = (40, 170, 40)   # BGR
SKIN = (150, 180, 220)  # BGR


def blank():
    img = np.zeros((200, 300, 3), np.uint8)
    img[:] = GREEN
    return img


def fist():
    img = blank()
    cv2.ellipse(img, (170, 100), (60, 45), 0, 0, 360, SKIN, -1)
    cv2.rectangle(img, (200, 75), (299, 125), SKIN, -1)  # forearm to the right edge
    return img


def v_sign():
    img = fist()
    cv2.line(img, (130, 90), (30, 40), SKIN, 24)
    cv2.line(img, (130, 105), (30, 160), SKIN, 24)
    return img


def test_segmentation_finds_hand_and_drops_small_blob():
    img = fist()
    cv2.circle(img, (10, 190), 4, (255, 255, 255), -1)  # watermark-like blob
    mask, contour = segment_hand(img)
    assert mask is not None
    assert mask[190, 10] == 0
    assert mask[100, 170] == 255
    assert cv2.contourArea(contour) > 10_000


def test_segmentation_empty_background():
    assert segment_hand(blank()) == (None, None)
    assert features_from_image(blank()) is None


def test_features_tell_fist_from_v_sign():
    f, v = features_from_image(fist()), features_from_image(v_sign())
    assert set(f) == set(FEATURES)
    assert f["solidity"] > 0.85 and v["solidity"] < f["solidity"] - 0.1
    assert v["defect_depth"] > 3 * f["defect_depth"]
    assert v["perim_ratio"] > f["perim_ratio"]


def test_shape_features_are_scale_invariant():
    mask = np.zeros((400, 600), np.uint8)
    cv2.ellipse(mask, (300, 200), (120, 60), 20, 0, 360, 255, -1)
    small = cv2.resize(mask, (300, 200), interpolation=cv2.INTER_NEAREST)
    fa = extract_features(mask, max(cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len))
    fb = extract_features(small, max(cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0], key=len))
    for k in ["solidity", "extent", "eccentricity", "axis_ratio", "inscribed"]:
        assert fa[k] == pytest.approx(fb[k], rel=0.05), k
    assert fa["axis_ratio"] == pytest.approx(2.0, rel=0.03)


def test_bayes_matches_sklearn_qda():
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
    rng = np.random.default_rng(0)
    X = np.vstack([rng.multivariate_normal([0, 0], [[1, .5], [.5, 1]], 300),
                   rng.multivariate_normal([2, 1], [[.5, 0], [0, 2]], 200)])
    y = np.repeat([0, 1], [300, 200])
    ours = GaussianBayesClassifier(reg=0).fit(X, y).predict(X)
    ref = QuadraticDiscriminantAnalysis().fit(X, y).predict(X)
    assert (ours == ref).mean() > 0.995


def test_mahalanobis_and_separability_ranking():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, (500, 2))
    b = rng.normal(0, 1, (500, 2)) + [3, 0]
    assert mahalanobis_d2(a, b) == pytest.approx(9, rel=0.15)
    df = pd.DataFrame(np.vstack([np.c_[a, rng.normal(size=500)], np.c_[b, rng.normal(size=500)]]),
                      columns=["x", "y", "z"])
    df["class"] = ["A"] * 500 + ["B"] * 500
    top = separability_search(df, ["x", "y", "z"], ["A", "B"]).iloc[0]
    assert "x" in (top.feature_1, top.feature_2)


@pytest.mark.parametrize("name", list(PERTURBATIONS))
def test_perturbations_keep_shape_and_identity(name):
    imgs = np.stack([fist(), v_sign()])
    _, severities, _ = PERTURBATIONS[name]
    neutral = {"Brightness": 1.0, "Colour cast": 0.0, "Rotation": 0, "Zoom out": 1.0,
               "Gaussian noise": 0, "Blur": 0, "Mirror": 0}[name]
    assert neutral in severities
    for s in severities:
        out = apply(imgs, name, s)
        assert out.shape == imgs.shape and out.dtype == np.uint8
    assert np.array_equal(apply(imgs, name, neutral), imgs)


def test_rotation_keeps_features_roughly_invariant():
    f0 = features_from_image(v_sign())
    f1 = features_from_image(apply(v_sign()[None], "Rotation", 30)[0])
    assert f1["n_defects"] == f0["n_defects"]
    assert f1["solidity"] == pytest.approx(f0["solidity"], abs=0.05)


def test_cnn_shapes_and_one_step():
    pytest.importorskip("torch")
    from rpsvision.cnn import CNNClassifier, SmallCNN, to_tensor
    imgs = np.stack([fist(), v_sign()] * 4)
    x = to_tensor(imgs)
    assert x.shape == (8, 3, 64, 96) and float(x.max()) <= 1.0
    assert SmallCNN()(x).shape == (8, 3)
    clf = CNNClassifier(epochs=1, min_steps=5, batch_size=4).fit(imgs, np.array([0, 2] * 4))
    assert set(clf.predict(imgs)) <= {0, 1, 2}
