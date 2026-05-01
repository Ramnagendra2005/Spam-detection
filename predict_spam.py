import argparse
from pathlib import Path
from typing import Any, Dict

import joblib

from spamfed.config import ExperimentConfig
from spamfed.data import TextPreprocessor, build_tfidf, prepare_splits
from spamfed.models.classical import train_logistic_regression, train_naive_bayes
from spamfed.utils import ensure_dir, set_global_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict spam/ham for a single text message")
    parser.add_argument("--text", type=str, required=True, help="Message text to classify")
    parser.add_argument("--model", choices=["logistic", "naive_bayes"], default="logistic")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--artifact-dir", type=str, default="outputs/inference_artifacts")
    parser.add_argument("--retrain", action="store_true", help="Force retraining before prediction")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def train_and_save_predictor(
    config: ExperimentConfig,
    model_name: str,
    artifact_path: Path,
) -> Dict[str, Any]:
    split_data = prepare_splits(config.data)
    tfidf_data = build_tfidf(split_data)

    if model_name == "logistic":
        model = train_logistic_regression(
            X_train=tfidf_data.X_train,
            y_train=split_data.y_train,
            use_class_weights=config.train.use_class_weights,
            use_smote=config.train.use_smote_for_classical,
            random_state=config.seed,
        )
    else:
        model = train_naive_bayes(tfidf_data.X_train, split_data.y_train)

    payload: Dict[str, Any] = {
        "model_name": model_name,
        "vectorizer": tfidf_data.vectorizer,
        "model": model,
        "preprocess": {
            "use_stemming": config.data.use_stemming,
            "use_lemmatization": config.data.use_lemmatization,
        },
    }
    ensure_dir(artifact_path.parent)
    joblib.dump(payload, artifact_path)
    return payload


def load_or_train_predictor(
    config: ExperimentConfig,
    model_name: str,
    artifact_path: Path,
    retrain: bool,
) -> Dict[str, Any]:
    if artifact_path.exists() and not retrain:
        payload = joblib.load(artifact_path)
        if payload.get("model_name") == model_name:
            return payload

    return train_and_save_predictor(config=config, model_name=model_name, artifact_path=artifact_path)


def predict_message(payload: Dict[str, Any], text: str, threshold: float) -> Dict[str, Any]:
    preprocess = payload.get("preprocess", {})
    preprocessor = TextPreprocessor(
        use_stemming=bool(preprocess.get("use_stemming", True)),
        use_lemmatization=bool(preprocess.get("use_lemmatization", False)),
    )
    cleaned = preprocessor(text)

    vectorizer = payload["vectorizer"]
    model = payload["model"]
    X_input = vectorizer.transform([cleaned])
    probability = float(model.predict_proba(X_input)[0, 1])
    is_spam = bool(probability >= threshold)

    return {
        "cleaned_text": cleaned,
        "spam_probability": probability,
        "label": "spam" if is_spam else "ham",
    }


def main() -> None:
    args = parse_args()
    config = ExperimentConfig()
    config.seed = int(args.seed)
    set_global_seed(config.seed)

    artifact_dir = Path(args.artifact_dir)
    artifact_path = artifact_dir / f"{args.model}_predictor.joblib"

    predictor = load_or_train_predictor(
        config=config,
        model_name=args.model,
        artifact_path=artifact_path,
        retrain=bool(args.retrain),
    )

    output = predict_message(
        payload=predictor,
        text=args.text,
        threshold=float(args.threshold),
    )

    print(f"Model: {args.model}")
    print(f"Artifact: {artifact_path}")
    print(f"Input: {args.text}")
    print(f"Cleaned: {output['cleaned_text']}")
    print(f"Spam probability: {output['spam_probability']:.4f}")
    print(f"Prediction: {output['label']}")


if __name__ == "__main__":
    main()
