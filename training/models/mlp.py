"""PyTorch Multi-Layer Perceptron (MLP) model for Credit Score Classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset


class CreditScoreMLP(nn.Module):
    """Feedforward Neural Network with BatchNorm, SiLU activations, and Dropout."""

    def __init__(self, in_features: int, num_classes: int = 3) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.network = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.SiLU(),
            nn.Dropout(0.20),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int = 3,
    batch_size: int = 512,
    max_epochs: int = 50,
    patience: int = 8,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: str | None = None,
) -> tuple[CreditScoreMLP, dict[str, list[float]]]:
    """Train CreditScoreMLP with mild class weighting, LR scheduling, and early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    target_device = torch.device(
        device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    )

    in_features = int(X_train.shape[1])
    model = CreditScoreMLP(in_features=in_features, num_classes=num_classes).to(target_device)

    # Mild inverse-frequency weighting (sqrt dampened) to boost minority classes
    # without over-penalizing majority class accuracy.
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float64)
    raw_weights = counts.sum() / (num_classes * np.maximum(counts, 1.0))
    mild_weights = np.sqrt(raw_weights)
    mild_weights = mild_weights / mild_weights.mean()
    class_weights_t = torch.tensor(mild_weights, dtype=torch.float32, device=target_device)

    criterion = nn.CrossEntropyLoss(weight=class_weights_t)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=target_device)
    y_val_t = torch.tensor(y_val, dtype=torch.long, device=target_device)

    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_acc": [],
        "val_macro_f1": [],
        "lr": [],
    }

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        running_loss = 0.0
        total_samples = 0

        for xb, yb in train_loader:
            xb = xb.to(target_device)
            yb = yb.to(target_device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
            optimizer.step()
            running_loss += float(loss.item()) * len(yb)
            total_samples += len(yb)

        train_loss = running_loss / max(total_samples, 1)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_preds = torch.argmax(val_logits, dim=1).cpu().numpy()

        val_acc = float((val_preds == y_val).mean())
        val_f1 = float(f1_score(y_val, val_preds, average="macro"))
        current_lr = float(optimizer.param_groups[0]["lr"])

        scheduler.step(val_loss)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_f1)
        history["lr"].append(current_lr)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or no_improve == 0:
            print(
                f"  [MLP] Epoch {epoch:02d}/{max_epochs} | "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} lr={current_lr:.6f}"
            )

        if no_improve >= patience:
            print(f"  [MLP] Early stopping at epoch {epoch} (best val_loss={best_val_loss:.4f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to("cpu")
    model.eval()
    return model, history


def predict_proba_mlp(
    model: CreditScoreMLP,
    X: np.ndarray,
    batch_size: int = 2048,
    device: str = "cpu",
) -> np.ndarray:
    """Run batched probability inference with MLP."""
    model.eval()
    target_device = torch.device(device)
    model.to(target_device)

    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(X), batch_size):
            xb = torch.tensor(X[start : start + batch_size], dtype=torch.float32, device=target_device)
            logits = model(xb)
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            probs_list.append(probs)

    return np.vstack(probs_list).astype(np.float32)


def save_mlp(model: CreditScoreMLP, path: str | Path) -> None:
    """Save MLP state dict and architecture metadata."""
    payload: dict[str, Any] = {
        "in_features": int(model.in_features),
        "num_classes": int(model.num_classes),
        "state_dict": model.cpu().state_dict(),
    }
    torch.save(payload, Path(path))


def load_mlp(path: str | Path, device: str = "cpu") -> CreditScoreMLP:
    """Load MLP safely with weights_only=True."""
    ckpt = torch.load(Path(path), map_location=device, weights_only=True)
    model = CreditScoreMLP(
        in_features=int(ckpt["in_features"]),
        num_classes=int(ckpt["num_classes"]),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model
