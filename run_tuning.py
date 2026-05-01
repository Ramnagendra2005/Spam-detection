import argparse
from pathlib import Path

from spamfed.centralized import prepare_deep_inputs
from spamfed.config import ExperimentConfig
from spamfed.data import prepare_splits
from spamfed.tuning import tune_deep_model
from spamfed.utils import save_json, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hyperparameter tuning for deep spam models")
    parser.add_argument("--model", choices=["lstm", "bilstm", "transformer"], default="bilstm")
    parser.add_argument("--tokenizer-backend", choices=["basic", "bert"], default="basic")
    parser.add_argument("--learning-rates", type=str, default="1e-3,5e-4")
    parser.add_argument("--batch-sizes", type=str, default="32,64")
    parser.add_argument("--epochs", type=str, default="4,8")
    parser.add_argument("--use-class-weights", action="store_true")
    parser.add_argument("--disable-spamassassin", action="store_true")
    parser.add_argument("--disable-uci-phishing", action="store_true")
    parser.add_argument("--disable-external-datasets", action="store_true")
    parser.add_argument(
        "--external-data-dir",
        type=str,
        default="",
        help="Optional directory for additional local datasets (csv/tsv/txt/jsonl)",
    )
    parser.add_argument("--output", type=str, default="outputs/tuning_result.json")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig()
    config.seed = args.seed
    config.train.use_class_weights = bool(args.use_class_weights)
    config.data.include_spamassassin_dataset = not bool(args.disable_spamassassin)
    config.data.include_uci_phishing_dataset = not bool(args.disable_uci_phishing)
    config.data.include_external_datasets = not bool(args.disable_external_datasets)
    if args.external_data_dir.strip():
        config.data.external_dataset_dir = Path(args.external_data_dir)
    set_global_seed(config.seed)

    split_data = prepare_splits(config.data)
    train_ids, val_ids, _, vocab_size = prepare_deep_inputs(
        split_data=split_data,
        config=config,
        tokenizer_backend=args.tokenizer_backend,
    )

    learning_rates = [float(x.strip()) for x in args.learning_rates.split(",") if x.strip()]
    batch_sizes = [int(x.strip()) for x in args.batch_sizes.split(",") if x.strip()]
    epochs = [int(x.strip()) for x in args.epochs.split(",") if x.strip()]

    result = tune_deep_model(
        split_data=split_data,
        train_ids=train_ids,
        val_ids=val_ids,
        model_name=args.model,
        vocab_size=vocab_size,
        config=config,
        learning_rates=learning_rates,
        batch_sizes=batch_sizes,
        local_epochs=epochs,
    )

    save_json(Path(args.output), result)
    print(result)


if __name__ == "__main__":
    main()
