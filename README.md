# Rock, paper, scissors: hand-crafted shape features vs. a small CNN

How far can a classical, fully interpretable pipeline get on hand-gesture images, and when does
it beat a convolutional network trained from scratch?

This started as a course project in Pattern Recognition (School of Electrical Engineering,
University of Belgrade). The task was to recognise rock, paper and scissors hand signs with
**hypothesis testing**: segment the hand, describe its silhouette with a few shape features, and
classify with a minimum-error Bayes rule. I rewrote it as a reproducible package and turned it into
a small study. It adds more features and stronger classifiers on top of them, compares against a
pixel baseline and a CNN, and measures accuracy, data efficiency and robustness to image
perturbations.

![Pipeline](figures/fig1_pipeline.png)

*Top: input images. Bottom: segmented hand with three of the shape cues: the convex hull, the
deepest convexity defect (the gap between fingers) and the largest inscribed circle (the palm).*

## Data

The [rps-cv dataset](https://github.com/DrGFreeman/rps-cv) by Julien de la Bruère-Terreault
contains 2,188 RGB images of 300 × 200 px (726 rock, 712 paper, 750 scissors). They were taken by a
Raspberry Pi camera over a green background, with the hand always entering from the right. License:
CC BY-SA 4.0. It is also on [Kaggle](https://www.kaggle.com/datasets/drgfreeman/rockpaperscissors).
The images are not included in this repository; `make data` downloads them.

## Method

**Segmentation** ([`rpsvision/segmentation.py`](rpsvision/segmentation.py)). Chroma key on the hue
channel, morphological opening and closing, keep the largest connected component (this also
removes the small watermark in a corner of the frame), then fill holes.

**Features** ([`rpsvision/features.py`](rpsvision/features.py)). These are computed from the mask and
do not depend on the hand's position or size in the frame:

| feature | definition | |
|---|---|---|
| `solidity` | A / A_hull | original |
| `defect_depth` | deepest convexity defect / bounding-box diagonal | original |
| `inscribed` | π R² / A, where R is the radius of the largest inscribed circle | original |
| `extent` | A / A_bbox | added |
| `eccentricity`, `axis_ratio` | from the second moments of the mask | added |
| `n_defects` | number of convexity defects deeper than 4 % of the diagonal | added |
| `perim_ratio` | P² / (4π A), the inverse of circularity | added |

**Classifiers** ([`rpsvision/bayes.py`](rpsvision/bayes.py), [`rpsvision/models.py`](rpsvision/models.py)).
- *Gaussian Bayes* (the course-project classifier). Each class gets a full-covariance Gaussian, and
  a test image is assigned to the class with the largest posterior
  `ln N(x; μ_k, Σ_k) + ln P(k)`. This rule minimises the probability of error, and its decision
  boundaries are quadratic.
- Logistic regression and gradient boosting on the same 8 features.
- *PCA + SVM on raw pixels* (60 × 40 grayscale, 40 components). This is a classical baseline with no
  hand-crafted features, similar to the dataset author's own model.
- *Small CNN* ([`rpsvision/cnn.py`](rpsvision/cnn.py)). Four conv blocks and about 210k parameters,
  trained from scratch on 96 × 64 images. It uses standard light augmentation (±10 % shift and
  zoom, ±10° rotation, ±20 % brightness and contrast) and takes about 2 minutes per training run on a
  laptop CPU.

Every method is evaluated on the same 5 stratified 80/20 train/test splits.

## Results

Full tables are in [`results/summary.md`](results/summary.md).

### 1. The course-project analysis, reproduced

With the 3 original features, the Gaussian Bayes classifier reaches **85.8 %** test accuracy. A
search over all pairs of classes and features, using the Mahalanobis distance between class means,
finds that rock and scissors are almost perfectly separable on `defect_depth` and `inscribed`
(D² ≈ 28). The two-class Bayes boundary there gets **99 %** accuracy (left panel). The hard pair
is **rock vs paper**. When the fingers of the flat hand are held together, its silhouette is just a
longer fist, and no pair of features separates the two (D² ≤ 2.3, right panel).

![Feature space](figures/fig2_feature_space.png)

### 2. Benchmark

![Benchmark](figures/fig3_benchmark.png)

| method | test accuracy (5 splits) |
|---|---|
| Bayes, 3 original features | 85.8 ± 0.9 % |
| Bayes, 8 features | 94.7 ± 0.7 % |
| Logistic regression, 8 features | 96.1 ± 0.5 % |
| Gradient boosting, 8 features | 96.4 ± 0.9 % |
| PCA + SVM on pixels | 93.1 ± 0.9 % |
| **Small CNN** | **99.95 ± 0.1 %** |

The five added features cut the Bayes error from 14 % to 5 %. Almost every remaining error of the
feature models is rock vs paper. The CNN made 1 error in 2,190 test predictions.

### 3. Data efficiency

![Learning curves](figures/fig4_learning_curve.png)

I expected the low-dimensional feature models to win when training data is scarce. **They do
not.** The CNN reaches 91 % with only 5 images per class and 97 % with 10. The best feature model
reaches 80 % and 88 % at those sizes. The 3-feature Bayes classifier stops improving at about
20 images per class, which shows that its limit is the features, not the amount of data. Gradient
boosting with default settings (minimum 20 samples per leaf) cannot split at all below 20 images
per class, so it predicts a single class there.

One caveat: every image comes from the same camera, background and lighting. The data are so
homogeneous that "5 images per class" is a much easier setting than it would be with real-world
photos.

### 4. Robustness to image perturbations

All models were trained on clean images and tested on perturbed copies of the test images.

![Robustness](figures/fig5_robustness.png)

The CNN is the most robust model under most perturbations. The feature pipeline wins in exactly
the cases its design makes it invariant to, and loses wherever the **segmentation** breaks:

- **Mirrored images** (a hand entering from the left). The shape features do not change (94.7 %),
  while the CNN drops to 79 % and the pixel SVM to 41 %.
- **90° rotation.** The features recover to 92 %, while the CNN falls to 55 %. At 30–45° the
  features also drop to about 72 %. Part of the reason is that `extent` uses an axis-aligned box,
  and part is that the arm is cut off at a new angle at the frame edge.
- **Strong darkening** (×0.4). The hue-based segmentation still works, and the features keep 82 %
  against the CNN's 56 %.
- **Noise and colour casts** are where the classical pipeline fails. With pixel noise of σ = 10
  (out of 255), the chroma key leaves speckles that corrupt the contour, and accuracy halves. At
  σ ≥ 20 segmentation fails on most images. A strong blue cast moves the background hue outside
  the key range (40 % accuracy). The CNN is unaffected by both.

**The takeaway.** On this dataset, an end-to-end CNN beats the interpretable pipeline on accuracy,
data efficiency and most kinds of robustness. Hand-crafted invariances still matter where the
training data never covered a variation (mirroring, large rotations), but the pipeline is only as
strong as its weakest hand-written step, the segmentation. Two natural next steps would be to
denoise before keying (a median filter) or replace the fixed key with a learned segmentation. Another
would be to give the CNN those invariances through augmentation (flips and rotations), and then
test both on a dataset from a different camera.

## Repository layout

```
rpsvision/
  segmentation.py   chroma-key hand segmentation
  features.py       8 shape features (3 original + 5 added)
  bayes.py          minimum-error Gaussian Bayes classifier, Mahalanobis separability search
  models.py         feature classifiers, PCA + SVM pixel baseline
  cnn.py            small CNN, augmentation, training loop (PyTorch)
  perturb.py        test-time perturbations
  data.py           loading, shared stratified splits
scripts/
  0_download_data.py    dataset -> data/rps-cv-images/
  1_features.py         features + course-project analysis    -> results/features.csv, original_analysis.json
  2_benchmark.py        all methods, 5 splits (~10 min CPU)    -> results/benchmark.csv
  3_learning_curve.py   5 .. 583 images per class (~30 min)    -> results/learning_curve.csv
  4_robustness.py       7 perturbations (~5 min)               -> results/robustness.csv
  5_figures.py          figures/ and results/summary.md
tests/              segmentation, feature invariances, Bayes vs scikit-learn QDA, perturbations, CNN shapes
```

## Running it

```bash
git clone https://github.com/andjelaprodanovic/rps-features-vs-cnn.git
cd rps-features-vs-cnn
python -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
make test
make data          # downloads the image dataset (~320 MB archive)
make features benchmark robustness curve figures
```

Everything runs on a CPU. The results above came from Python 3.13, PyTorch 2.15, scikit-learn and
OpenCV 5.1.

## References

- R. O. Duda, P. E. Hart, D. G. Stork (2001). *Pattern Classification*, 2nd ed. Wiley.
- K. Fukunaga (1990). *Introduction to Statistical Pattern Recognition*, 2nd ed. Academic Press.
- J. de la Bruère-Terreault (2018). rps-cv: Rock-Paper-Scissors with computer vision. Dataset, CC BY-SA 4.0.

## License

Code: MIT, see [LICENSE](LICENSE). The image dataset is not included and keeps its own CC BY-SA 4.0 license.
