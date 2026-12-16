"""C6 - Feed-forward neural network (PyTorch), trained with backpropagation.

Architecture: x (d) -> Linear(d, h) -> ReLU -> Dropout -> Linear(h, 1) -> sigmoid

Loss: binary cross-entropy with a positive-class weight (same imbalance
handling as the SVM's balanced class weights).

Gradients for the two-layer network (derived in the report, see
docs/VIVA_GUIDE.md):
    z1 = W1 x + b1,  a1 = ReLU(z1),  z2 = w2.a1 + b2,  p = sigmoid(z2)
    L  = -[y log p + (1-y) log(1-p)]
    dL/dz2 = p - y
    dL/dw2 = (p - y) a1,             dL/db2 = p - y
    dL/da1 = (p - y) w2
    dL/dz1 = dL/da1 * 1[z1 > 0]
    dL/dW1 = dL/dz1 x^T,             dL/db1 = dL/dz1
PyTorch's autograd computes exactly these via the chain rule.
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from . import config


class MLP(nn.Module):
    def __init__(self, d_in: int, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class NNClassifier:
    def __init__(self, hidden=64, dropout=0.2, lr=1e-3, weight_decay=1e-4,
                 epochs=60, batch_size=128, patience=8, pos_weight="balanced",
                 seed=config.SEED):
        self.hidden, self.dropout, self.lr = hidden, dropout, lr
        self.weight_decay, self.epochs, self.batch_size = weight_decay, epochs, batch_size
        self.patience, self.pos_weight, self.seed = patience, pos_weight, seed
        self.history = {"train_loss": [], "val_loss": [], "val_f1": []}
        self.train_time = 0.0
        self.best_epoch = 0

    def fit(self, X, y, X_val=None, y_val=None):
        from .metrics import classification_report
        torch.manual_seed(self.seed)
        g = torch.Generator().manual_seed(self.seed)
        X = torch.tensor(np.asarray(X), dtype=torch.float32)
        y_t = torch.tensor(np.asarray(y), dtype=torch.float32)
        self.model = MLP(X.shape[1], self.hidden, self.dropout)
        pw = None
        if self.pos_weight == "balanced":
            pos = float(y_t.sum())
            pw = torch.tensor((len(y_t) - pos) / max(pos, 1.0))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        if X_val is not None:
            Xv = torch.tensor(np.asarray(X_val), dtype=torch.float32)
            yv = torch.tensor(np.asarray(y_val), dtype=torch.float32)
        best, best_state, wait = np.inf, None, 0
        t0 = time.perf_counter()
        for epoch in range(self.epochs):
            self.model.train()
            perm = torch.randperm(len(X), generator=g)
            total = 0.0
            for s in range(0, len(X), self.batch_size):
                idx = perm[s:s + self.batch_size]
                opt.zero_grad()
                loss = loss_fn(self.model(X[idx]), y_t[idx])
                loss.backward()           # backpropagation
                opt.step()
                total += loss.item() * len(idx)
            pause = time.perf_counter()
            self.history["train_loss"].append(total / len(X))
            if X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    lv = loss_fn(self.model(Xv), yv).item()
                self.history["val_loss"].append(lv)
                self.history["val_f1"].append(classification_report(
                    np.asarray(y_val), self.predict(X_val))["macro_f1"])
                if lv < best - 1e-4:
                    best, wait, self.best_epoch = lv, 0, epoch + 1
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                else:
                    wait += 1
            t0 += time.perf_counter() - pause
            if X_val is not None and wait >= self.patience:
                break
        self.train_time = time.perf_counter() - t0
        if best_state is not None:
            self.model.load_state_dict(best_state)   # early stopping: keep best epoch
        return self

    def predict_proba(self, X):
        self.model.eval()
        with torch.no_grad():
            z = self.model(torch.tensor(np.asarray(X), dtype=torch.float32))
        return torch.sigmoid(z).numpy()

    def predict(self, X, threshold=0.5):
        return (self.predict_proba(X) >= threshold).astype(int)
