from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import flwr as fl
import numpy as np
import torch
from flwr.common import NDArrays, Scalar
from flwr.common import ndarrays_to_parameters, parameters_to_ndarrays
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm

from ..config import ExperimentConfig
from ..data import SequenceDataset
from ..metrics import evaluate_binary
from ..models.neural import build_model


def _get_parameters(model: nn.Module) -> List[np.ndarray]:
    return [val.detach().cpu().numpy() for _, val in model.state_dict().items()]


def _set_parameters(model: nn.Module, parameters: List[np.ndarray]) -> None:
    state_dict = model.state_dict()
    new_state = {key: torch.tensor(value) for key, value in zip(state_dict.keys(), parameters)}
    model.load_state_dict(new_state, strict=True)


def _train_local(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    epochs: int,
    learning_rate: float,
    pos_weight: float,
) -> float:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device)
    )

    final_loss = 0.0
    for _ in range(epochs):
        losses: List[float] = []
        for input_ids, labels in loader:
            input_ids = input_ids.to(device)
            labels = labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(input_ids)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.item()))
        final_loss = float(np.mean(losses)) if losses else 0.0
    return final_loss


@torch.no_grad()
def _evaluate_local(model: nn.Module, loader: DataLoader, labels: np.ndarray, device: torch.device) -> Dict[str, float]:
    model.eval()
    probs: List[np.ndarray] = []
    loss_values: List[float] = []
    criterion = nn.BCEWithLogitsLoss()

    for input_ids, y in loader:
        input_ids = input_ids.to(device)
        y = y.to(device)
        logits = model(input_ids)
        loss = criterion(logits, y)
        loss_values.append(float(loss.item()))
        probs.append(torch.sigmoid(logits).cpu().numpy())

    y_prob = np.concatenate(probs) if probs else np.array([], dtype=np.float32)
    metrics = evaluate_binary(labels, y_prob)
    metrics["loss"] = float(np.mean(loss_values)) if loss_values else 0.0
    return metrics


class SpamFlowerClient(fl.client.NumPyClient):
    def __init__(
        self,
        cid: int,
        train_ids: np.ndarray,
        train_labels: np.ndarray,
        config: ExperimentConfig,
        model_name: str,
        vocab_size: int,
        seed: int,
    ):
        self.cid = cid
        self.seed = seed
        self.device = torch.device("cpu")
        self.config = config
        self.train_labels = train_labels
        local_labels = train_labels.astype(np.int64)
        class_counts = np.bincount(local_labels, minlength=2)
        sampler = None
        if np.all(class_counts > 0):
            sample_weights = np.where(
                local_labels == 1,
                1.0 / float(class_counts[1]),
                1.0 / float(class_counts[0]),
            )
            sampler = WeightedRandomSampler(
                weights=torch.tensor(sample_weights, dtype=torch.float64),
                num_samples=len(sample_weights),
                replacement=True,
            )

        self.train_loader = DataLoader(
            SequenceDataset(train_ids, train_labels),
            batch_size=config.federated.local_batch_size,
            shuffle=sampler is None,
            sampler=sampler,
        )
        self.model = build_model(
            model_name=model_name,
            vocab_size=vocab_size,
            embedding_dim=config.model.embedding_dim,
            hidden_dim=config.model.hidden_dim,
            num_layers=config.model.num_layers,
            dropout=config.model.dropout,
            transformer_heads=config.model.transformer_heads,
            transformer_ff_dim=config.model.transformer_ff_dim,
        ).to(self.device)

    def get_parameters(self, config: Dict[str, Scalar]):
        return _get_parameters(self.model)

    def fit(self, parameters, config: Dict[str, Scalar]):
        _set_parameters(self.model, parameters)

        local_epochs = int(config.get("local_epochs", self.config.federated.local_epochs))
        lr = float(config.get("learning_rate", self.config.federated.learning_rate))

        labels = self.train_labels
        pos_count = float(np.sum(labels == 1))
        neg_count = float(np.sum(labels == 0))
        pos_weight = (neg_count / max(pos_count, 1.0)) if self.config.train.use_class_weights else 1.0

        _train_local(
            model=self.model,
            loader=self.train_loader,
            device=self.device,
            epochs=local_epochs,
            learning_rate=lr,
            pos_weight=max(pos_weight, 1.0),
        )

        updated = _get_parameters(self.model)

        clip_norm = self.config.federated.dp_clip_norm
        noise_multiplier = self.config.federated.dp_noise_multiplier
        if clip_norm > 0.0:
            server_round = int(config.get("server_round", 0))
            rng = np.random.default_rng(self.seed + self.cid * 10_000 + server_round)
            delta = [u - p for u, p in zip(updated, parameters)]
            total_norm = float(np.sqrt(sum(np.sum(d * d) for d in delta)))
            scale = min(1.0, clip_norm / (total_norm + 1e-12))
            for i in range(len(delta)):
                delta[i] = delta[i] * scale
                if noise_multiplier > 0.0:
                    delta[i] = delta[i] + rng.normal(
                        loc=0.0,
                        scale=noise_multiplier * clip_norm,
                        size=delta[i].shape,
                    )
            updated = [p + d for p, d in zip(parameters, delta)]

        return updated, len(self.train_labels), {}

    def evaluate(self, parameters, config: Dict[str, Scalar]):
        _set_parameters(self.model, parameters)
        metrics = _evaluate_local(
            model=self.model,
            loader=self.train_loader,
            labels=self.train_labels,
            device=self.device,
        )
        return float(metrics["loss"]), len(self.train_labels), {
            "accuracy": float(metrics["accuracy"]),
            "f1": float(metrics["f1"]),
        }


class TrackingFedAvg(fl.server.strategy.FedAvg):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.latest_parameters: Optional[List[np.ndarray]] = None

    def aggregate_fit(self, server_round, results, failures):
        aggregated, metrics = super().aggregate_fit(server_round, results, failures)
        if aggregated is not None:
            self.latest_parameters = parameters_to_ndarrays(aggregated)
        return aggregated, metrics


def _build_server_eval_fn(
    config: ExperimentConfig,
    model_name: str,
    vocab_size: int,
    val_ids: np.ndarray,
    y_val: np.ndarray,
):
    dataset = SequenceDataset(val_ids, y_val)
    loader = DataLoader(dataset, batch_size=config.train.centralized_batch_size, shuffle=False)
    device = torch.device("cpu")

    def evaluate_fn(server_round: int, parameters: NDArrays, fl_config: Dict[str, Scalar]):
        model = build_model(
            model_name=model_name,
            vocab_size=vocab_size,
            embedding_dim=config.model.embedding_dim,
            hidden_dim=config.model.hidden_dim,
            num_layers=config.model.num_layers,
            dropout=config.model.dropout,
            transformer_heads=config.model.transformer_heads,
            transformer_ff_dim=config.model.transformer_ff_dim,
        ).to(device)
        _set_parameters(model, parameters)
        metrics = _evaluate_local(model, loader, y_val, device)
        if server_round > 0:
            print(
                (
                    f"[Federated {model_name}] round {server_round}/{config.federated.rounds} "
                    f"val_acc={metrics['accuracy']:.4f} val_f1={metrics['f1']:.4f} "
                    f"val_loss={metrics['loss']:.4f}"
                ),
                flush=True,
            )
        return float(metrics["loss"]), {
            "accuracy": float(metrics["accuracy"]),
            "precision": float(metrics["precision"]),
            "recall": float(metrics["recall"]),
            "f1": float(metrics["f1"]),
            "roc_auc": float(metrics["roc_auc"]),
        }

    return evaluate_fn


def run_flower_federated(
    train_ids: np.ndarray,
    y_train: np.ndarray,
    val_ids: np.ndarray,
    y_val: np.ndarray,
    test_ids: np.ndarray,
    y_test: np.ndarray,
    client_indices: List[np.ndarray],
    model_name: str,
    config: ExperimentConfig,
) -> Dict:
    num_clients = len(client_indices)
    vocab_size = int(max(train_ids.max(), val_ids.max(), test_ids.max()) + 1)

    def client_fn(cid: str):
        client_id = int(cid)
        idx = client_indices[client_id]
        return SpamFlowerClient(
            cid=client_id,
            train_ids=train_ids[idx],
            train_labels=y_train[idx],
            config=config,
            model_name=model_name,
            vocab_size=vocab_size,
            seed=config.seed,
        ).to_client()

    evaluate_fn = _build_server_eval_fn(
        config=config,
        model_name=model_name,
        vocab_size=vocab_size,
        val_ids=val_ids,
        y_val=y_val,
    )

    sampled_fit = max(2, int(np.ceil(num_clients * config.federated.fraction_fit)))
    sampled_eval = max(2, int(np.ceil(num_clients * config.federated.fraction_evaluate)))

    strategy = TrackingFedAvg(
        fraction_fit=config.federated.fraction_fit,
        fraction_evaluate=config.federated.fraction_evaluate,
        min_fit_clients=sampled_fit,
        min_evaluate_clients=sampled_eval,
        min_available_clients=num_clients,
        evaluate_fn=evaluate_fn,
        on_fit_config_fn=lambda rnd: {
            "local_epochs": config.federated.local_epochs,
            "learning_rate": config.federated.learning_rate,
            "server_round": rnd,
        },
    )

    initial_model = build_model(
        model_name=model_name,
        vocab_size=vocab_size,
        embedding_dim=config.model.embedding_dim,
        hidden_dim=config.model.hidden_dim,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
        transformer_heads=config.model.transformer_heads,
        transformer_ff_dim=config.model.transformer_ff_dim,
    )
    strategy.initial_parameters = ndarrays_to_parameters(_get_parameters(initial_model))

    round_history: List[Dict[str, float]] = []
    final_parameters: Optional[List[np.ndarray]] = None

    try:
        history = fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=num_clients,
            config=fl.server.ServerConfig(num_rounds=config.federated.rounds),
            strategy=strategy,
            client_resources={"num_cpus": 1},
        )

        # Build convergence history from centralized validation metrics tracked at the server.
        rounds = [int(round_id) for round_id, _ in history.losses_centralized]
        losses = [float(value) for _, value in history.losses_centralized]
        accuracy_map = {
            int(round_id): float(v) for round_id, v in history.metrics_centralized.get("accuracy", [])
        }
        f1_map = {int(round_id): float(v) for round_id, v in history.metrics_centralized.get("f1", [])}

        for idx, rnd in enumerate(rounds):
            round_history.append(
                {
                    "round": rnd,
                    "val_loss": losses[idx],
                    "val_accuracy": accuracy_map.get(rnd, float("nan")),
                    "val_f1": f1_map.get(rnd, float("nan")),
                }
            )

        if strategy.latest_parameters is None:
            raise RuntimeError("No aggregated parameters were produced by federated training")
        final_parameters = strategy.latest_parameters

    except ImportError:
        # Fallback path: run FedAvg in-process if Flower simulation backend is unavailable.
        print(
            (
                f"[Federated {model_name}] Flower simulation backend unavailable; "
                "using in-process FedAvg fallback."
            ),
            flush=True,
        )
        clients = [
            SpamFlowerClient(
                cid=cid,
                train_ids=train_ids[client_indices[cid]],
                train_labels=y_train[client_indices[cid]],
                config=config,
                model_name=model_name,
                vocab_size=vocab_size,
                seed=config.seed,
            )
            for cid in range(num_clients)
        ]
        current_parameters = _get_parameters(initial_model)
        rng = np.random.default_rng(config.seed)
        clients_per_round = max(1, int(np.ceil(num_clients * config.federated.fraction_fit)))

        round_iter = tqdm(
            range(1, config.federated.rounds + 1),
            desc=f"Federated {model_name}",
            unit="round",
            leave=False,
        )
        for round_id in round_iter:
            sampled_clients = rng.choice(num_clients, size=clients_per_round, replace=False)

            local_updates: List[List[np.ndarray]] = []
            sample_counts: List[int] = []

            fit_cfg = {
                "local_epochs": config.federated.local_epochs,
                "learning_rate": config.federated.learning_rate,
                "server_round": round_id,
            }

            for cid in sampled_clients:
                update, num_examples, _ = clients[int(cid)].fit(current_parameters, fit_cfg)
                local_updates.append(update)
                sample_counts.append(int(num_examples))

            total_examples = max(1, int(np.sum(sample_counts)))
            aggregated: List[np.ndarray] = []
            for layer_idx in range(len(current_parameters)):
                weighted = np.zeros_like(current_parameters[layer_idx])
                for update, count in zip(local_updates, sample_counts):
                    weighted += update[layer_idx] * (count / total_examples)
                aggregated.append(weighted)
            current_parameters = aggregated

            loss, metrics = evaluate_fn(round_id, current_parameters, {})
            round_history.append(
                {
                    "round": round_id,
                    "val_loss": float(loss),
                    "val_accuracy": float(metrics.get("accuracy", float("nan"))),
                    "val_f1": float(metrics.get("f1", float("nan"))),
                }
            )
            round_iter.set_postfix(
                val_acc=f"{float(metrics.get('accuracy', float('nan'))):.4f}",
                val_f1=f"{float(metrics.get('f1', float('nan'))):.4f}",
            )

        final_parameters = current_parameters

    test_model = build_model(
        model_name=model_name,
        vocab_size=vocab_size,
        embedding_dim=config.model.embedding_dim,
        hidden_dim=config.model.hidden_dim,
        num_layers=config.model.num_layers,
        dropout=config.model.dropout,
        transformer_heads=config.model.transformer_heads,
        transformer_ff_dim=config.model.transformer_ff_dim,
    )
    if final_parameters is None:
        raise RuntimeError("Federated training did not produce final parameters")
    _set_parameters(test_model, final_parameters)

    test_loader = DataLoader(
        SequenceDataset(test_ids, y_test),
        batch_size=config.train.centralized_batch_size,
        shuffle=False,
    )
    test_metrics = _evaluate_local(test_model, test_loader, y_test, device=torch.device("cpu"))

    return {
        "test_metrics": test_metrics,
        "round_history": round_history,
    }
