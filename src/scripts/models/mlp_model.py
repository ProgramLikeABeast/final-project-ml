"""Simple PyTorch MLP classifier for SPY next-day direction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

torch.set_num_threads(1)


class TabularMLP(nn.Module):
    """Feed-forward MLP built with nn.Sequential of Linear + ReLU + Dropout layers."""

    def __init__(self, input_dim: int, hidden_dims: Sequence[int] = (64, 32), dropout: float = 0.3) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = int(input_dim)
        for h in hidden_dims:
            layers += [nn.Linear(in_dim, int(h)), nn.ReLU(), nn.Dropout(float(dropout))]
            in_dim = int(h)
        layers.append(nn.Linear(in_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class PyTorchMLPClassifier:
    """Minimal PyTorch MLP wrapper matching the fit/predict_proba/save/load interface."""

    model_name: str = "mlp"

    def __init__(
        self,
        input_dim: int = 22,
        hidden_dims: Sequence[int] = (64, 32),
        dropout: float = 0.3,
        lr: float = 1e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 64,
        epochs: int = 50,
        patience: int = 10,
        val_frac: float = 0.15,
        seed: int = 42,
    ) -> None:
        self.input_dim = int(input_dim)
        self.hidden_dims = [int(h) for h in hidden_dims]
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.epochs = int(epochs)
        self.patience = int(patience)
        self.val_frac = float(val_frac)
        self.seed = int(seed)

        torch.manual_seed(self.seed)
        self.model = TabularMLP(self.input_dim, self.hidden_dims, self.dropout)
        self.best_epoch = 0

    def get_params(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "input_dim": self.input_dim,
            "hidden_dims": list(self.hidden_dims),
            "dropout": self.dropout,
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "patience": self.patience,
            "val_frac": self.val_frac,
            "seed": self.seed,
            "best_epoch": self.best_epoch,
        }

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray | None = None,
        y_val: np.ndarray | None = None,
    ) -> "PyTorchMLPClassifier":
        if X_val is None and y_val is None and 0.0 < self.val_frac < 0.5:
            cut = int(len(X_train) * (1.0 - self.val_frac))
            X_train, X_val = X_train[:cut], X_train[cut:]
            y_train, y_val = y_train[:cut], y_train[cut:]

        torch.manual_seed(self.seed)
        self.input_dim = int(X_train.shape[1])
        self.model = TabularMLP(self.input_dim, self.hidden_dims, self.dropout)

        ds = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.float32),
        )
        gen = torch.Generator().manual_seed(self.seed)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True, generator=gen)

        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        has_val = X_val is not None and y_val is not None and len(X_val) > 0
        X_va_t = torch.tensor(X_val, dtype=torch.float32) if has_val else None
        y_va_t = torch.tensor(y_val, dtype=torch.float32) if has_val else None

        best_loss = float("inf")
        best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
        no_improve = 0

        for epoch in range(1, self.epochs + 1):
            self.model.train()
            for xb, yb in loader:
                optimizer.zero_grad()
                loss = criterion(self.model(xb), yb)
                loss.backward()
                optimizer.step()

            if not has_val:
                self.best_epoch = epoch
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                continue

            self.model.eval()
            with torch.no_grad():
                val_loss = float(criterion(self.model(X_va_t), y_va_t).item())

            if val_loss < best_loss - 1e-6:
                best_loss = val_loss
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                self.best_epoch = epoch
                no_improve = 0
            else:
                no_improve += 1
                if self.patience > 0 and no_improve >= self.patience:
                    break

        self.model.load_state_dict(best_state)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.tensor(X, dtype=torch.float32))
            return torch.sigmoid(logits).numpy().astype(np.float64)

    def save(self, run_dir: Path | str) -> Path:
        out_dir = Path(run_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        weights_path = out_dir / "model.pt"
        torch.save(self.model.state_dict(), weights_path)
        (out_dir / "model_config.json").write_text(
            json.dumps(self.get_params(), indent=2) + "\n", encoding="utf-8"
        )
        return weights_path

    @classmethod
    def load(cls, run_dir: Path | str, device: str | None = None) -> "PyTorchMLPClassifier":
        del device
        in_dir = Path(run_dir)
        cfg = json.loads((in_dir / "model_config.json").read_text(encoding="utf-8"))
        inst = cls(
            input_dim=cfg["input_dim"],
            hidden_dims=cfg["hidden_dims"],
            dropout=cfg["dropout"],
            lr=cfg["lr"],
            weight_decay=cfg["weight_decay"],
            batch_size=cfg["batch_size"],
            epochs=cfg["epochs"],
            patience=cfg["patience"],
            val_frac=cfg.get("val_frac", 0.15),
            seed=cfg.get("seed", 42),
        )
        inst.model.load_state_dict(torch.load(in_dir / "model.pt", map_location="cpu", weights_only=True))
        inst.model.eval()
        inst.best_epoch = int(cfg.get("best_epoch", 0))
        return inst
