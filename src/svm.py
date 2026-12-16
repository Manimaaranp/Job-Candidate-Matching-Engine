"""C5 - Linear SVM implemented from scratch (numpy only).

Primal objective (labels y_i in {-1, +1}):

    J(w, b) = (lambda / 2) * ||w||^2  +  (1 / n) * sum_i c_i * max(0, 1 - y_i (w.x_i + b))

c_i is an optional class weight (c_i = n / (2 * n_{y_i}) for 'balanced'),
used because only ~4.6% of (JD, CV) pairs are positive.

Hinge loss is not differentiable at margin = 1, so we use a subgradient.
For a mini-batch B:

    margin_i = y_i (w.x_i + b)
    active   = { i in B : margin_i < 1 }          (points inside the margin / misclassified)
    g_w = lambda * w  -  (1/|B|) * sum_{i in active} c_i y_i x_i
    g_b =             -  (1/|B|) * sum_{i in active} c_i y_i

Update rule (mini-batch subgradient descent, learning rate eta_t):

    w <- w - eta_t * g_w
    b <- b - eta_t * g_b          (the bias is not regularised)

with eta_t = eta_0 / (1 + decay * epoch).
"""
from __future__ import annotations

import time

import numpy as np

from . import config


class LinearSVM:
    def __init__(self, lr: float = 0.01, lam: float = 1e-3, epochs: int = 30,
                 batch_size: int = 64, class_weight: str | None = "balanced",
                 decay: float = 0.0, seed: int = config.SEED):
        self.lr, self.lam, self.epochs = lr, lam, epochs
        self.batch_size, self.class_weight, self.decay = batch_size, class_weight, decay
        self.seed = seed
        self.w = None
        self.b = 0.0
        self.history = {"train_loss": [], "val_loss": [], "val_f1": [], "w_norm": []}
        self.train_time = 0.0

    @staticmethod
    def _pm(y):
        y = np.asarray(y)
        return np.where(y > 0, 1.0, -1.0)

    def _weights(self, y):
        if self.class_weight != "balanced":
            return np.ones_like(y, dtype=float)
        n, pos = len(y), (y > 0).sum()
        w_pos, w_neg = n / (2 * pos), n / (2 * (n - pos))
        return np.where(y > 0, w_pos, w_neg)

    def objective(self, X, y, c=None) -> float:
        y = self._pm(y)
        c = self._weights(y) if c is None else c
        hinge = np.maximum(0.0, 1.0 - y * (X @ self.w + self.b))
        return float(0.5 * self.lam * self.w @ self.w + np.mean(c * hinge))

    def decision_function(self, X):
        return X @ self.w + self.b

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)

    def fit(self, X, y, X_val=None, y_val=None, verbose=False):
        from .metrics import classification_report
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float64)
        ypm = self._pm(y)
        c = self._weights(ypm)
        n, d = X.shape
        self.w = np.zeros(d)
        self.b = 0.0
        t0 = time.perf_counter()
        for epoch in range(self.epochs):
            eta = self.lr / (1.0 + self.decay * epoch)
            order = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                Xb, yb, cb = X[idx], ypm[idx], c[idx]
                margins = yb * (Xb @ self.w + self.b)
                active = margins < 1.0
                coef = (cb * yb * active)                       # c_i y_i 1[margin<1]
                g_w = self.lam * self.w - (coef @ Xb) / len(idx)
                g_b = -coef.sum() / len(idx)
                self.w -= eta * g_w
                self.b -= eta * g_b
            # bookkeeping (not counted in training time)
            t_pause = time.perf_counter()
            loss = self.objective(X, ypm, c)
            self.history["train_loss"].append(loss if np.isfinite(loss) else np.nan)
            self.history["w_norm"].append(float(np.linalg.norm(self.w)))
            if X_val is not None:
                self.history["val_loss"].append(self.objective(np.asarray(X_val, float), y_val))
                self.history["val_f1"].append(
                    classification_report(np.asarray(y_val), self.predict(np.asarray(X_val, float)))["macro_f1"])
            if verbose:
                print(f"epoch {epoch+1:3d} loss {loss:.4f}")
            t0 += time.perf_counter() - t_pause
        self.train_time = time.perf_counter() - t0
        return self
