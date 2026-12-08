"""Figures and results/summary.md from the saved results."""

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from rpsvision import CLASSES, GaussianBayesClassifier, segment_hand  # noqa: E402
from rpsvision.data import list_images, split_indices  # noqa: E402
from rpsvision.paths import FIGURES_DIR, RESULTS_DIR  # noqa: E402
from rpsvision.perturb import PERTURBATIONS  # noqa: E402

COLORS = {
    "Bayes, 3 original features": "#9db4c0",
    "Bayes, 8 features": "#2a6f97",
    "Logistic regression, 8 features": "#61a5c2",
    "Gradient boosting, 8 features": "#01497c",
    "PCA + SVM on pixels": "#a3a3a3",
    "Small CNN": "#d1495b",
}
CLASS_COLORS = {"rock": "#6c757d", "paper": "#2a9d8f", "scissors": "#e76f51"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def fig_pipeline():
    paths, labels = list_images()
    picks = {"rock": 5, "paper": 11, "scissors": 3}
    fig, axes = plt.subplots(2, 3, figsize=(11, 4.9))
    for j, cls in enumerate(CLASSES):
        p = [q for q, l in zip(paths, labels) if l == j][picks[cls]]
        img = cv2.imread(str(p))
        mask, contour = segment_hand(img)
        axes[0, j].imshow(img[..., ::-1])
        axes[0, j].set_title(cls)
        over = (img[..., ::-1] * 0.35).astype(np.uint8)
        over[mask > 0] = img[..., ::-1][mask > 0]
        axes[1, j].imshow(over)
        hull = cv2.convexHull(contour)[:, 0]
        axes[1, j].plot(*np.vstack([hull, hull[:1]]).T, color="#ffd166", lw=1.5, label="convex hull")
        hi = np.sort(cv2.convexHull(contour, returnPoints=False), axis=0)
        d = cv2.convexityDefects(contour, hi).reshape(-1, 4)
        s, e, f, depth = d[np.argmax(d[:, 3])]
        far = contour[f, 0]
        a, b = contour[s, 0], contour[e, 0]
        t = np.clip(np.dot(far - a, b - a) / np.dot(b - a, b - a), 0, 1)
        foot = a + t * (b - a)
        axes[1, j].plot([far[0], foot[0]], [far[1], foot[1]], color="#ef476f", lw=2, label="deepest defect")
        dist = cv2.distanceTransform(cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0),
                                     cv2.DIST_L2, 5)[1:-1, 1:-1]
        cy, cx = np.unravel_index(np.argmax(dist), dist.shape)
        axes[1, j].add_patch(plt.Circle((cx, cy), dist.max(), fill=False, color="#06d6a0", lw=1.5,
                                        label="largest inscribed circle"))
        axes[1, j].set_xlim(0, img.shape[1])
        axes[1, j].set_ylim(img.shape[0], 0)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[1, 0].legend(loc="lower left", fontsize=8, framealpha=0.9)
    axes[0, 0].set_ylabel("input")
    axes[1, 0].set_ylabel("mask + shape cues")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig1_pipeline.png", dpi=150)
    plt.close(fig)


def fig_feature_space():
    df = pd.read_csv(RESULTS_DIR / "features.csv")
    y = np.array([CLASSES.index(c) for c in df["class"]])
    tr, _ = split_indices(y, 0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    # left: the course-project pair; right: the hard pair (rock vs paper) in the best added features
    for ax, (c1, c2), (f1, f2), title in [
        (axes[0], ("rock", "scissors"), ("defect_depth", "inscribed"), "Easy pair (original features)"),
        (axes[1], ("rock", "paper"), ("perim_ratio", "axis_ratio"), "Hard pair: no 2-D view separates them"),
    ]:
        sub = df.iloc[tr][df.iloc[tr]["class"].isin([c1, c2])]
        X, lab = sub[[f1, f2]].values, sub["class"].values
        clf = GaussianBayesClassifier().fit(X, lab)
        lo, hi = np.percentile(X, 0.5, axis=0), np.percentile(X, 99.5, axis=0)
        pad = 0.08 * (hi - lo)
        xx, yy = np.meshgrid(np.linspace(lo[0] - pad[0], hi[0] + pad[0], 300),
                             np.linspace(lo[1] - pad[1], hi[1] + pad[1], 300))
        g = clf.decision_function(np.c_[xx.ravel(), yy.ravel()])
        g = (g[:, 0] - g[:, 1]).reshape(xx.shape)
        ax.contour(xx, yy, g, levels=[0], colors="black", linewidths=1.5)
        for c in (c1, c2):
            m = lab == c
            ax.scatter(X[m, 0], X[m, 1], s=9, alpha=0.6, color=CLASS_COLORS[c], label=c, edgecolor="none")
        ax.set_xlim(xx.min(), xx.max())
        ax.set_ylim(yy.min(), yy.max())
        ax.set_xlabel(f1)
        ax.set_ylabel(f2)
        ax.set_title(title)
        ax.legend(markerscale=2)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig2_feature_space.png", dpi=150)
    plt.close(fig)


def fig_benchmark(bench, cms):
    order = list(COLORS)
    stats = bench.groupby("method")["accuracy"].agg(["mean", "std"]).reindex(order)
    fig = plt.figure(figsize=(12, 4.2))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.6, 1, 1])
    ax = fig.add_subplot(gs[0])
    ypos = np.arange(len(order))[::-1]
    ax.barh(ypos, stats["mean"] * 100, xerr=stats["std"] * 100, color=[COLORS[m] for m in order], capsize=3)
    for yp, m in zip(ypos, order):
        pts = bench[bench.method == m]["accuracy"] * 100
        ax.scatter(pts, np.full(len(pts), yp), color="black", s=8, zorder=3)
        mu, sd = stats.loc[m, "mean"] * 100, stats.loc[m, "std"] * 100
        ax.text(mu + sd + 0.8, yp, f"{mu:.2f}%" if mu > 99.5 else f"{mu:.1f}%", va="center")
    ax.set_yticks(ypos)
    ax.set_yticklabels(order)
    ax.set_xlim(75, 103)
    ax.set_xlabel("test accuracy (%), 5 random 80/20 splits")
    for k, m in enumerate(["Gradient boosting, 8 features", "Small CNN"]):
        a = fig.add_subplot(gs[k + 1])
        cm = cms[m]
        a.imshow(cm, cmap="Blues")
        for i in range(3):
            for j in range(3):
                a.text(j, i, int(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        a.set_xticks(range(3))
        a.set_xticklabels(CLASSES)
        a.set_yticks(range(3))
        a.set_yticklabels(CLASSES if k == 0 else [])
        a.set_xlabel("predicted")
        if k == 0:
            a.set_ylabel("true")
        a.set_title(m.replace(", 8 features", "") + "\n(all 5 test splits)", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig3_benchmark.png", dpi=150)
    plt.close(fig)


def fig_learning_curve(lc):
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for m in COLORS:
        d = lc[lc.method == m].groupby("per_class")["accuracy"].agg(["mean", "std"])
        if d.empty:
            continue
        ax.plot(d.index, d["mean"] * 100, "o-", color=COLORS[m], label=m, ms=4)
        ax.fill_between(d.index, (d["mean"] - d["std"]) * 100, (d["mean"] + d["std"]) * 100,
                        color=COLORS[m], alpha=0.15, lw=0)
    ax.set_xscale("log")
    ax.set_xlabel("training images per class (log scale)")
    ax.set_ylabel("test accuracy (%)")
    ax.axhline(100 / 3, color="grey", ls=":", lw=1)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Learning curves (mean ± std over 5 splits)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig4_learning_curve.png", dpi=150)
    plt.close(fig)


def fig_robustness(rob):
    names = list(PERTURBATIONS)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4))
    methods = ["Bayes, 8 features", "Gradient boosting, 8 features", "PCA + SVM on pixels", "Small CNN"]
    for ax, name in zip(axes.ravel(), names):
        d = rob[rob.perturbation == name]
        for m in methods:
            s = d[d.method == m].groupby("severity")["accuracy"].mean()
            ax.plot(s.index, s.values * 100, "o-", color=COLORS[m], label=m, ms=4)
        ax.set_title(name)
        ax.set_xlabel(PERTURBATIONS[name][2])
        ax.set_ylim(0, 102)
        ax.axhline(100 / 3, color="grey", ls=":", lw=1)
        if name == "Mirror":
            ax.set_xticks([0, 1])
            ax.set_xticklabels(["no", "yes"])
    for ax in axes[:, 0]:
        ax.set_ylabel("test accuracy (%)")
    h, l = axes[0, 0].get_legend_handles_labels()
    axes[-1, -1].axis("off")
    axes[-1, -1].legend(h, l, loc="center", fontsize=9)
    fig.suptitle("Accuracy on perturbed test images (models trained on clean images; mean of 3 splits)")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "fig5_robustness.png", dpi=150)
    plt.close(fig)


def summary(bench, lc, rob):
    orig = json.loads((RESULTS_DIR / "original_analysis.json").read_text())
    lines = ["# Results summary", "", "Generated by `scripts/5_figures.py`.", "",
             "## Original course-project analysis (seed 0)", "",
             f"- Gaussian Bayes, 3 original features: test accuracy **{orig['three_class_accuracy'] * 100:.1f}%**",
             f"- Most separable pair: {orig['best_pair']['class_1']} vs {orig['best_pair']['class_2']} on "
             f"`{orig['best_pair']['feature_1']}` and `{orig['best_pair']['feature_2']}` "
             f"(D² = {orig['best_pair']['D2']:.1f}); two-class Bayes accuracy **{orig['two_class_accuracy'] * 100:.1f}%**", "",
             "## Benchmark (5 stratified 80/20 splits)", "",
             "| method | accuracy (mean ± std) | train time (s) |", "|---|---|---|"]
    g = bench.groupby("method")[["accuracy", "train_seconds"]].mean()
    s = bench.groupby("method")["accuracy"].std()
    for m in COLORS:
        lines.append(f"| {m} | {g.loc[m, 'accuracy'] * 100:.2f} ± {s[m] * 100:.2f}% | {g.loc[m, 'train_seconds']:.2f} |")
    lines += ["", "## Learning curve (mean accuracy %, 5 splits)", ""]
    t = (lc.groupby(["method", "per_class"])["accuracy"].mean().unstack() * 100).round(1).reindex(list(COLORS))
    lines += ["| method | " + " | ".join(str(c) for c in t.columns) + " |", "|---" * (len(t.columns) + 1) + "|"]
    for m, row in t.iterrows():
        lines.append(f"| {m} | " + " | ".join("–" if np.isnan(v) else f"{v:.1f}" for v in row) + " |")
    lines += ["", "## Robustness (mean accuracy %, 3 splits)", ""]
    for name in PERTURBATIONS:
        d = rob[rob.perturbation == name]
        t = (d.groupby(["method", "severity"])["accuracy"].mean().unstack() * 100).round(1)
        t = t.reindex([m for m in COLORS if m in t.index])
        lines += [f"**{name}** ({PERTURBATIONS[name][2]})", "",
                  "| method | " + " | ".join(str(c) for c in t.columns) + " |", "|---" * (len(t.columns) + 1) + "|"]
        for m, row in t.iterrows():
            lines.append(f"| {m} | " + " | ".join(f"{v:.1f}" for v in row) + " |")
        if "segmentation_failures" in d:
            f = d.groupby("severity")["segmentation_failures"].mean() * 100
            lines.append("| *segmentation failures* | " + " | ".join(f"{v:.1f}" for v in f) + " |")
        lines.append("")
    (RESULTS_DIR / "summary.md").write_text("\n".join(lines))


def main():
    FIGURES_DIR.mkdir(exist_ok=True)
    fig_pipeline()
    fig_feature_space()
    bench = pd.read_csv(RESULTS_DIR / "benchmark.csv")
    cms = np.load(RESULTS_DIR / "benchmark_confusion.npy", allow_pickle=True).item()
    fig_benchmark(bench, cms)
    lc = pd.read_csv(RESULTS_DIR / "learning_curve.csv") if (RESULTS_DIR / "learning_curve.csv").exists() else None
    rob = pd.read_csv(RESULTS_DIR / "robustness.csv") if (RESULTS_DIR / "robustness.csv").exists() else None
    if lc is not None:
        fig_learning_curve(lc)
    if rob is not None:
        fig_robustness(rob)
    if lc is not None and rob is not None:
        summary(bench, lc, rob)


if __name__ == "__main__":
    main()
