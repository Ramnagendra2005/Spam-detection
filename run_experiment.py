import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List

from spamfed.centralized import (
    prepare_deep_inputs,
    run_centralized_deep_models,
    run_classical_baselines,
)
from spamfed.config import ExperimentConfig
from spamfed.data import build_tfidf, dirichlet_partition, prepare_splits
from spamfed.federated import run_federated_logistic_regression, run_flower_federated
from spamfed.plotting import save_convergence_plot, save_round_history_csv
from spamfed.utils import ensure_dir, save_json, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Federated spam detection experiments")
    parser.add_argument("--num-clients", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--fraction-fit", type=float, default=0.3)
    parser.add_argument("--fraction-evaluate", type=float, default=0.3)
    parser.add_argument("--non-iid-alpha", type=float, default=0.3)
    parser.add_argument("--min-client-samples", type=int, default=25)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--disable-spamassassin", action="store_true")
    parser.add_argument("--disable-uci-phishing", action="store_true")
    parser.add_argument("--disable-external-datasets", action="store_true")
    parser.add_argument(
        "--external-data-dir",
        type=str,
        default="",
        help="Optional directory for additional local datasets (csv/tsv/txt/jsonl)",
    )
    parser.add_argument("--tokenizer-backend", choices=["basic", "bert"], default="basic")
    parser.add_argument(
        "--models",
        type=str,
        default="lstm,bilstm,transformer",
        help="Comma-separated deep model names",
    )
    parser.add_argument("--dp-clip-norm", type=float, default=0.0)
    parser.add_argument("--dp-noise-multiplier", type=float, default=0.0)
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--use-smote", action="store_true")
    parser.add_argument("--output-dir", type=str, default="outputs")
    return parser.parse_args()


def apply_overrides(config: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    config.seed = int(args.seed)
    config.output_dir = Path(args.output_dir)

    config.federated.num_clients = int(args.num_clients)
    config.federated.rounds = int(args.rounds)
    config.federated.fraction_fit = float(args.fraction_fit)
    config.federated.fraction_evaluate = float(args.fraction_evaluate)
    config.federated.non_iid_alpha = float(args.non_iid_alpha)
    config.federated.min_client_samples = int(args.min_client_samples)
    config.federated.local_epochs = int(args.local_epochs)
    config.federated.dp_clip_norm = float(args.dp_clip_norm)
    config.federated.dp_noise_multiplier = float(args.dp_noise_multiplier)

    config.data.include_spamassassin_dataset = not bool(args.disable_spamassassin)
    config.data.include_uci_phishing_dataset = not bool(args.disable_uci_phishing)
    config.data.include_external_datasets = not bool(args.disable_external_datasets)
    if args.external_data_dir.strip():
        config.data.external_dataset_dir = Path(args.external_data_dir)

    config.train.use_class_weights = bool(args.use_class_weights)
    config.train.use_smote_for_classical = bool(args.use_smote)

    config.model.deep_models = [name.strip() for name in args.models.split(",") if name.strip()]
    return config


def run_pipeline(config: ExperimentConfig, tokenizer_backend: str) -> Dict:
    print("[1/7] Preparing output directory and random seeds...", flush=True)
    ensure_dir(config.output_dir)
    set_global_seed(config.seed)

    print("[2/7] Loading dataset and building train/val/test splits...", flush=True)
    split_data = prepare_splits(config.data)
    print(f"Data sources: {split_data.source_counts}", flush=True)
    print("[3/7] Building TF-IDF features...", flush=True)
    tfidf_data = build_tfidf(split_data)

    print("[4/7] Creating non-IID client partitions...", flush=True)
    client_indices = dirichlet_partition(
        labels=split_data.y_train,
        num_clients=config.federated.num_clients,
        alpha=config.federated.non_iid_alpha,
        min_client_size=config.federated.min_client_samples,
        seed=config.seed,
    )

    print("[5/7] Training centralized classical baselines...", flush=True)
    classical_centralized = run_classical_baselines(split_data, tfidf_data, config)
    print("[6/7] Running federated classical baseline (FedAvg LR)...", flush=True)
    classical_federated = run_federated_logistic_regression(
        X_train=tfidf_data.X_train,
        y_train=split_data.y_train,
        X_eval=tfidf_data.X_test,
        y_eval=split_data.y_test,
        client_indices=client_indices,
        rounds=config.federated.rounds,
        fraction_fit=config.federated.fraction_fit,
        local_epochs=config.federated.local_epochs,
        batch_size=config.federated.local_batch_size,
        learning_rate=0.2,
        reg_lambda=1e-4,
        seed=config.seed,
    )

    print("[7/7] Training deep models (centralized + federated)...", flush=True)
    deep_centralized = run_centralized_deep_models(
        split_data=split_data,
        config=config,
        model_names=config.model.deep_models,
        tokenizer_backend=tokenizer_backend,
    )

    train_ids, val_ids, test_ids, _ = prepare_deep_inputs(
        split_data=split_data,
        config=config,
        tokenizer_backend=tokenizer_backend,
    )

    deep_federated = {}
    for model_name in config.model.deep_models:
        print(f"  -> Federated training start: {model_name}", flush=True)
        result = run_flower_federated(
            train_ids=train_ids,
            y_train=split_data.y_train,
            val_ids=val_ids,
            y_val=split_data.y_val,
            test_ids=test_ids,
            y_test=split_data.y_test,
            client_indices=client_indices,
            model_name=model_name,
            config=config,
        )
        deep_federated[model_name] = result
        print(f"  -> Federated training complete: {model_name}", flush=True)

        round_history = result["round_history"]
        save_round_history_csv(
            round_history,
            config.output_dir / f"federated_rounds_{model_name}.csv",
        )
        save_convergence_plot(
            round_history,
            config.output_dir / f"convergence_{model_name}.png",
            title=f"Federated Convergence ({model_name})",
        )

    outputs = {
        "config": asdict(config),
        "classical_centralized": classical_centralized,
        "classical_federated": {
            "fedavg_logistic_regression": classical_federated,
        },
        "deep_centralized": deep_centralized,
        "deep_federated": deep_federated,
    }

    print("Saving experiment artifacts...", flush=True)
    save_json(config.output_dir / "results.json", outputs)
    print(f"Done. Results saved to: {config.output_dir}", flush=True)
    return outputs


def main() -> None:
    args = parse_args()
    config = apply_overrides(ExperimentConfig(), args)
    outputs = run_pipeline(config, tokenizer_backend=args.tokenizer_backend)

    print("=== Centralized Classical ===")
    for model_name, metrics in outputs["classical_centralized"].items():
        print(f"{model_name}: {metrics}")

    print("\n=== Federated Classical ===")
    print(outputs["classical_federated"]["fedavg_logistic_regression"]["final_metrics"])

    print("\n=== Centralized Deep ===")
    for model_name, model_output in outputs["deep_centralized"].items():
        print(f"{model_name}: {model_output['test_metrics']}")

    print("\n=== Federated Deep ===")
    for model_name, model_output in outputs["deep_federated"].items():
        print(f"{model_name}: {model_output['test_metrics']}")


if __name__ == "__main__":
    main()
