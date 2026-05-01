from dataclasses import asdict
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .config import ExperimentConfig
from .data import (
    SequenceDataset,
    SplitData,
    TfidfData,
    build_vocab,
    encode_texts,
    encode_with_bert_tokenizer,
)
from .metrics import evaluate_binary
from .models.classical import train_logistic_regression, train_naive_bayes
from .models.neural import build_model
from .training import evaluate_model, train_centralized
from .utils import compute_class_weight_pos


def prepare_deep_inputs(
    split_data: SplitData,
    config: ExperimentConfig,
    tokenizer_backend: str,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    train_texts = split_data.train_texts_raw
    val_texts = split_data.val_texts_raw
    test_texts = split_data.test_texts_raw

    if tokenizer_backend == "bert":
        train_ids, vocab = encode_with_bert_tokenizer(
            train_texts,
            max_length=config.data.max_sequence_length,
        )
        val_ids, _ = encode_with_bert_tokenizer(
            val_texts,
            max_length=config.data.max_sequence_length,
        )
        test_ids, _ = encode_with_bert_tokenizer(
            test_texts,
            max_length=config.data.max_sequence_length,
        )
        if vocab is not None:
            return train_ids, val_ids, test_ids, len(vocab)

    vocab = build_vocab(
        train_texts,
        min_freq=config.data.min_token_frequency,
        max_vocab_size=config.data.max_vocab_size,
    )
    train_ids = encode_texts(
        train_texts,
        vocab=vocab,
        max_length=config.data.max_sequence_length,
    )
    val_ids = encode_texts(
        val_texts,
        vocab=vocab,
        max_length=config.data.max_sequence_length,
    )
    test_ids = encode_texts(
        test_texts,
        vocab=vocab,
        max_length=config.data.max_sequence_length,
    )
    return train_ids, val_ids, test_ids, len(vocab)


def run_classical_baselines(
    split_data: SplitData,
    tfidf_data: TfidfData,
    config: ExperimentConfig,
) -> Dict[str, Dict[str, float]]:
    logistic = train_logistic_regression(
        X_train=tfidf_data.X_train,
        y_train=split_data.y_train,
        use_class_weights=config.train.use_class_weights,
        use_smote=config.train.use_smote_for_classical,
        random_state=config.seed,
    )
    logistic_prob = logistic.predict_proba(tfidf_data.X_test)[:, 1]

    naive_bayes = train_naive_bayes(tfidf_data.X_train, split_data.y_train)
    nb_prob = naive_bayes.predict_proba(tfidf_data.X_test)[:, 1]

    return {
        "logistic_regression": evaluate_binary(split_data.y_test, logistic_prob),
        "naive_bayes": evaluate_binary(split_data.y_test, nb_prob),
    }


def run_centralized_deep_models(
    split_data: SplitData,
    config: ExperimentConfig,
    model_names: List[str],
    tokenizer_backend: str,
) -> Dict[str, Dict]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_ids, val_ids, test_ids, vocab_size = prepare_deep_inputs(
        split_data=split_data,
        config=config,
        tokenizer_backend=tokenizer_backend,
    )

    train_ds = SequenceDataset(train_ids, split_data.y_train)
    val_ds = SequenceDataset(val_ids, split_data.y_val)
    test_ds = SequenceDataset(test_ids, split_data.y_test)

    train_labels = split_data.y_train.astype(np.int64)
    class_counts = np.bincount(train_labels, minlength=2)
    if np.all(class_counts > 0):
        sample_weights = np.where(
            train_labels == 1,
            1.0 / float(class_counts[1]),
            1.0 / float(class_counts[0]),
        )
        train_sampler = WeightedRandomSampler(
            weights=torch.tensor(sample_weights, dtype=torch.float64),
            num_samples=len(sample_weights),
            replacement=True,
        )
        train_loader = DataLoader(
            train_ds,
            batch_size=config.train.centralized_batch_size,
            sampler=train_sampler,
        )
    else:
        train_loader = DataLoader(train_ds, batch_size=config.train.centralized_batch_size, shuffle=True)

    val_loader = DataLoader(val_ds, batch_size=config.train.centralized_batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=config.train.centralized_batch_size, shuffle=False)

    pos_weight = compute_class_weight_pos(split_data.y_train) if config.train.use_class_weights else 1.0

    results: Dict[str, Dict] = {}
    for model_name in model_names:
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

        model, history = train_centralized(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            y_val=split_data.y_val,
            device=device,
            learning_rate=config.train.centralized_learning_rate,
            epochs=config.train.centralized_epochs,
            pos_weight=pos_weight,
            progress_label=f"Centralized {model_name}",
        )
        test_metrics = evaluate_model(
            model=model,
            data_loader=test_loader,
            y_true=split_data.y_test,
            device=device,
        )
        results[model_name] = {
            "test_metrics": test_metrics,
            "history": asdict(history),
        }

    return results
