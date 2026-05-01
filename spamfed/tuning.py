from itertools import product
from typing import Dict, Iterable, List

from .config import ExperimentConfig
from .data import SequenceDataset, SplitData
from .models.neural import build_model
from .training import evaluate_model, train_centralized
from .utils import compute_class_weight_pos

import numpy as np
import torch
from torch.utils.data import DataLoader


def tune_deep_model(
    split_data: SplitData,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    model_name: str,
    vocab_size: int,
    config: ExperimentConfig,
    learning_rates: Iterable[float],
    batch_sizes: Iterable[int],
    local_epochs: Iterable[int],
) -> Dict:
    y_train, y_val = split_data.y_train, split_data.y_val
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    best = {"f1": -1.0}
    for lr, batch_size, epochs in product(learning_rates, batch_sizes, local_epochs):
        train_loader = DataLoader(SequenceDataset(train_ids, y_train), batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(SequenceDataset(val_ids, y_val), batch_size=batch_size, shuffle=False)

        model = build_model(
            model_name=model_name,
            vocab_size=vocab_size,
            embedding_dim=config.model.embedding_dim,
            hidden_dim=config.model.hidden_dim,
            num_layers=config.model.num_layers,
            dropout=config.model.dropout,
            transformer_heads=config.model.transformer_heads,
            transformer_ff_dim=config.model.transformer_ff_dim,
        )

        pos_weight = compute_class_weight_pos(y_train) if config.train.use_class_weights else 1.0
        model, _ = train_centralized(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            y_val=y_val,
            device=device,
            learning_rate=lr,
            epochs=int(epochs),
            pos_weight=pos_weight,
            progress_label=(
                f"Tuning {model_name} lr={lr:g} bs={int(batch_size)} ep={int(epochs)}"
            ),
        )
        val_metrics = evaluate_model(model, val_loader, y_val, device)

        if val_metrics["f1"] > best["f1"]:
            best = {
                "f1": val_metrics["f1"],
                "learning_rate": lr,
                "batch_size": int(batch_size),
                "epochs": int(epochs),
                "metrics": val_metrics,
            }

    return best
