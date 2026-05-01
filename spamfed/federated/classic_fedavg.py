from dataclasses import dataclass
from typing import Dict, List

import numpy as np
from tqdm.auto import tqdm

from ..metrics import evaluate_binary


@dataclass
class LinearFedAvgState:
    weights: np.ndarray
    bias: float


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def _local_train(
    X,
    y: np.ndarray,
    state: LinearFedAvgState,
    learning_rate: float,
    local_epochs: int,
    batch_size: int,
    reg_lambda: float,
    rng: np.random.Generator,
) -> LinearFedAvgState:
    w = state.weights.copy()
    b = float(state.bias)
    n_samples = y.shape[0]

    for _ in range(local_epochs):
        order = rng.permutation(n_samples)
        for start in range(0, n_samples, batch_size):
            batch_idx = order[start : start + batch_size]
            Xb = X[batch_idx]
            yb = y[batch_idx].astype(np.float64)

            logits = Xb @ w + b
            pred = _sigmoid(np.asarray(logits).reshape(-1))
            err = pred - yb

            grad_w = Xb.T @ err
            grad_w = np.asarray(grad_w).reshape(-1) / max(1, yb.size)
            grad_w = grad_w + reg_lambda * w
            grad_b = float(np.mean(err))

            w -= learning_rate * grad_w
            b -= learning_rate * grad_b

    return LinearFedAvgState(weights=w, bias=b)


def _predict_proba(X, state: LinearFedAvgState) -> np.ndarray:
    logits = X @ state.weights + state.bias
    return _sigmoid(np.asarray(logits).reshape(-1))


def run_federated_logistic_regression(
    X_train,
    y_train: np.ndarray,
    X_eval,
    y_eval: np.ndarray,
    client_indices: List[np.ndarray],
    rounds: int,
    fraction_fit: float,
    local_epochs: int,
    batch_size: int,
    learning_rate: float,
    reg_lambda: float,
    seed: int,
) -> Dict:
    rng = np.random.default_rng(seed)
    n_features = X_train.shape[1]
    global_state = LinearFedAvgState(weights=np.zeros(n_features, dtype=np.float64), bias=0.0)

    round_metrics: List[Dict[str, float]] = []
    num_clients = len(client_indices)
    clients_per_round = max(1, int(np.ceil(num_clients * fraction_fit)))
    log_interval = max(1, rounds // 10)

    round_iter = tqdm(range(1, rounds + 1), desc="Federated LR", unit="round", leave=False)
    for round_id in round_iter:
        sampled = rng.choice(num_clients, size=clients_per_round, replace=False)
        updates = []
        sample_counts = []

        for client_id in sampled:
            idx = client_indices[int(client_id)]
            X_local = X_train[idx]
            y_local = y_train[idx]
            local_state = _local_train(
                X=X_local,
                y=y_local,
                state=global_state,
                learning_rate=learning_rate,
                local_epochs=local_epochs,
                batch_size=batch_size,
                reg_lambda=reg_lambda,
                rng=rng,
            )
            updates.append(local_state)
            sample_counts.append(float(len(idx)))

        weights = np.array(sample_counts, dtype=np.float64)
        weights = weights / np.sum(weights)

        new_w = np.zeros_like(global_state.weights)
        new_b = 0.0
        for coeff, update in zip(weights, updates):
            new_w += coeff * update.weights
            new_b += coeff * update.bias

        global_state = LinearFedAvgState(weights=new_w, bias=float(new_b))

        eval_prob = _predict_proba(X_eval, global_state)
        metrics = evaluate_binary(y_eval, eval_prob)
        metrics["round"] = float(round_id)
        round_metrics.append(metrics)
        round_iter.set_postfix(acc=f"{metrics['accuracy']:.4f}", f1=f"{metrics['f1']:.4f}")
        if round_id == 1 or round_id % log_interval == 0 or round_id == rounds:
            print(
                (
                    f"[Federated LR] round {round_id}/{rounds} "
                    f"acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
                    f"roc_auc={metrics['roc_auc']:.4f}"
                ),
                flush=True,
            )

    final_prob = _predict_proba(X_eval, global_state)
    return {
        "final_metrics": evaluate_binary(y_eval, final_prob),
        "round_history": round_metrics,
    }
