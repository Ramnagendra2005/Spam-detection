from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from .metrics import evaluate_binary


@dataclass
class TrainHistory:
    train_loss: List[float]
    val_f1: List[float]


def train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.train()
    losses: List[float] = []
    for input_ids, labels in data_loader:
        input_ids = input_ids.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(input_ids)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def predict_probabilities(model: nn.Module, data_loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    outputs: List[np.ndarray] = []
    for input_ids, _ in data_loader:
        input_ids = input_ids.to(device)
        logits = model(input_ids)
        probabilities = torch.sigmoid(logits).detach().cpu().numpy()
        outputs.append(probabilities)
    if not outputs:
        return np.array([], dtype=np.float32)
    return np.concatenate(outputs, axis=0)


def evaluate_model(
    model: nn.Module,
    data_loader: DataLoader,
    y_true: np.ndarray,
    device: torch.device,
) -> Dict[str, float]:
    probabilities = predict_probabilities(model, data_loader, device)
    return evaluate_binary(y_true=y_true, y_prob=probabilities)


def train_centralized(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    y_val: np.ndarray,
    device: torch.device,
    learning_rate: float,
    epochs: int,
    pos_weight: float,
    progress_label: str = "Centralized Training",
) -> Tuple[nn.Module, TrainHistory]:
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )

    history = TrainHistory(train_loss=[], val_f1=[])
    best_state = None
    best_f1 = -1.0

    epoch_iter = tqdm(range(epochs), desc=progress_label, unit="epoch", leave=False)
    for epoch_idx in epoch_iter:
        epoch_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        metrics = evaluate_model(model, val_loader, y_val, device)
        history.train_loss.append(epoch_loss)
        history.val_f1.append(metrics["f1"])

        epoch_iter.set_postfix(
            train_loss=f"{epoch_loss:.4f}",
            val_f1=f"{metrics['f1']:.4f}",
            val_acc=f"{metrics['accuracy']:.4f}",
        )
        print(
            (
                f"[{progress_label}] epoch {epoch_idx + 1}/{epochs} "
                f"train_loss={epoch_loss:.4f} val_acc={metrics['accuracy']:.4f} "
                f"val_f1={metrics['f1']:.4f}"
            ),
            flush=True,
        )

        if metrics["f1"] > best_f1:
            best_f1 = metrics["f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    return model, history
