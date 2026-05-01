import csv
from pathlib import Path
from typing import Dict, List

import matplotlib.pyplot as plt


def save_convergence_plot(round_history: List[Dict], output_path: Path, title: str) -> None:
    if not round_history:
        return
    rounds = [row.get("round") for row in round_history]
    val_f1 = [row.get("val_f1") for row in round_history]
    val_accuracy = [row.get("val_accuracy") for row in round_history]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 5))
    if any(value is not None for value in val_f1):
        plt.plot(rounds, val_f1, label="Validation F1", linewidth=2)
    if any(value is not None for value in val_accuracy):
        plt.plot(rounds, val_accuracy, label="Validation Accuracy", linewidth=2)
    plt.xlabel("Federated Round")
    plt.ylabel("Metric")
    plt.title(title)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_round_history_csv(round_history: List[Dict], output_path: Path) -> None:
    if not round_history:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(round_history[0].keys())
    with output_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(round_history)
