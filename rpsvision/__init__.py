"""Rock-paper-scissors hand-gesture recognition: hand-crafted shape features
with a Gaussian Bayes classifier, compared against a small CNN."""

from .bayes import GaussianBayesClassifier, separability_search
from .data import CLASSES, load_dataset
from .features import FEATURES, ORIGINAL_FEATURES, extract_features, features_from_image
from .segmentation import segment_hand

__all__ = [
    "CLASSES",
    "FEATURES",
    "ORIGINAL_FEATURES",
    "GaussianBayesClassifier",
    "extract_features",
    "features_from_image",
    "load_dataset",
    "segment_hand",
    "separability_search",
]
