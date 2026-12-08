"""A small convolutional network trained from scratch (PyTorch, CPU-friendly)."""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn

INPUT_SIZE = (96, 64)  # (width, height) for cv2.resize; keeps the 3:2 aspect ratio


def to_tensor(images: np.ndarray) -> torch.Tensor:
    """uint8 BGR (N, H, W, 3) -> float RGB (N, 3, 64, 96) in [0, 1]."""
    small = np.stack([cv2.resize(im, INPUT_SIZE, interpolation=cv2.INTER_AREA)[..., ::-1] for im in images])
    return torch.from_numpy(np.ascontiguousarray(small)).permute(0, 3, 1, 2).float() / 255.0


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int = 3):
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                                 nn.MaxPool2d(2))

        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 96))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(96, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


def augment(x: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    """Standard light augmentation: random shift/zoom (+-10%), small rotation
    (+-10 degrees) and brightness/contrast jitter (+-20%). Deliberately the
    kind of augmentation one would use by default, not tuned to the
    robustness tests."""
    n = x.shape[0]
    ang = (torch.rand(n, generator=gen) - 0.5) * 2 * np.deg2rad(10)
    scale = 1 + (torch.rand(n, generator=gen) - 0.5) * 0.2
    tx, ty = [(torch.rand(n, generator=gen) - 0.5) * 0.2 for _ in range(2)]
    cos, sin = torch.cos(ang) / scale, torch.sin(ang) / scale
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = nn.functional.affine_grid(theta, x.shape, align_corners=False)
    x = nn.functional.grid_sample(x, grid, padding_mode="border", align_corners=False)
    b = 1 + (torch.rand(n, 1, 1, 1, generator=gen) - 0.5) * 0.4
    c = 1 + (torch.rand(n, 1, 1, 1, generator=gen) - 0.5) * 0.4
    mean = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - mean) * c + mean * b).clamp(0, 1)


class CNNClassifier:
    def __init__(self, epochs: int = 30, batch_size: int = 32, lr: float = 2e-3, seed: int = 0,
                 min_steps: int = 300):
        self.epochs, self.batch_size, self.lr, self.seed, self.min_steps = epochs, batch_size, lr, seed, min_steps

    def fit(self, images: np.ndarray, y: np.ndarray):
        torch.manual_seed(self.seed)
        gen = torch.Generator().manual_seed(self.seed)
        X, Y = to_tensor(images), torch.from_numpy(np.asarray(y)).long()
        self.model = SmallCNN()
        n = len(X)
        steps_per_epoch = max(1, int(np.ceil(n / self.batch_size)))
        # Small training sets get more epochs so every run sees >= min_steps updates.
        epochs = max(self.epochs, int(np.ceil(self.min_steps / steps_per_epoch)))
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=epochs * steps_per_epoch)
        loss_fn = nn.CrossEntropyLoss()
        self.model.train()
        for _ in range(epochs):
            perm = torch.randperm(n, generator=gen)
            for i in range(steps_per_epoch):
                idx = perm[i * self.batch_size:(i + 1) * self.batch_size]
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                loss = loss_fn(self.model(augment(X[idx], gen)), Y[idx])
                loss.backward()
                opt.step()
                sched.step()
        return self

    @torch.no_grad()
    def predict(self, images: np.ndarray) -> np.ndarray:
        self.model.eval()
        X = to_tensor(images)
        return torch.cat([self.model(X[i:i + 256]).argmax(1) for i in range(0, len(X), 256)]).numpy()
