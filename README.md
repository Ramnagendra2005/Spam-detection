# Federated Spam Detection (High-Accuracy Focus)

This repository provides a reproducible, modular pipeline for spam detection on SMS text using both centralized and federated learning.

## What is included

- Binary spam classification (`spam` vs `ham`).
- Classical baselines:
  - Logistic Regression (TF-IDF)
  - Multinomial Naive Bayes (TF-IDF)
- Deep models:
  - LSTM
  - BiLSTM
  - Transformer encoder
- Federated simulation:
  - FedAvg with Flower
  - Explicit non-IID client partitioning (Dirichlet)
  - Client sampling per round
  - Optional client-level differential privacy (clipping + Gaussian noise)
- Evaluation metrics:
  - Accuracy, Precision, Recall, F1, ROC-AUC
- Comparison outputs:
  - Centralized vs Federated
  - Per-model convergence CSV + plots
- Multi-source training corpora:
  - SMS Spam Collection (UCI)
  - SpamAssassin public email corpus
  - UCI Phishing Websites training dataset (ARFF, converted to text tokens)
  - Optional local external datasets from `data/external/` (`.csv`, `.tsv`, `.txt`, `.jsonl`)

## Project structure

- `run_experiment.py`: End-to-end experiment runner.
- `run_tuning.py`: Hyperparameter tuning utility for deep models.
- `spamfed/data.py`: Data loading, preprocessing, tokenization, non-IID partitioning.
- `spamfed/models/`: Classical + deep model definitions.
- `spamfed/centralized.py`: Centralized training pipelines.
- `spamfed/federated/`: FedAvg implementations (classical + Flower deep).
- `spamfed/metrics.py`: Metric computation.
- `spamfed/plotting.py`: Convergence exports.

## Setup

Recommended runtime: Python 3.11 or 3.12.

```bash
python --version
```

If your environment enforces strict application control policies on compiled Python extensions, create your virtual environment in a trusted location approved by your IT policy before installing dependencies.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Optional: enable Flower simulation backend with Ray (recommended on Python 3.11/3.12/3.13):

```bash
pip install "flwr[simulation]" ray
```

On Python 3.14, Ray wheels may be unavailable. This project includes a fallback in-process federated simulator, so experiments still run without Ray.

## Run full experiment

Default run (20 clients, 60 rounds, non-IID alpha=0.3):

```bash
python run_experiment.py
```

By default, the run includes all built-in corpora above. You can disable sources if needed:

```bash
python run_experiment.py --disable-spamassassin --disable-uci-phishing
```

Use additional local data files (label/text) from a custom folder:

```bash
python run_experiment.py --external-data-dir data/external
```

Example with stronger federation and DP noise:

```bash
python run_experiment.py --num-clients 30 --rounds 80 --fraction-fit 0.4 --non-iid-alpha 0.2 --dp-clip-norm 1.0 --dp-noise-multiplier 0.05
```

Example enabling class-imbalance controls:

```bash
python run_experiment.py --use-class-weights --use-smote
```

Example using BERT tokenizer for sequence encoding:

```bash
python run_experiment.py --tokenizer-backend bert
```

## Tune deep model hyperparameters

```bash
python run_tuning.py --model bilstm --learning-rates 1e-3,5e-4,1e-4 --batch-sizes 32,64 --epochs 4,8
```

Tuning with custom external datasets:

```bash
python run_tuning.py --model bilstm --learning-rates 1e-3,5e-4 --batch-sizes 32,64 --epochs 4,8 --external-data-dir data/external
```

You can include --use-class-weights in tuning runs when recall is more important than raw accuracy.

## Predict a single message (spam vs ham)

The command below trains (or reuses) a TF-IDF + classifier predictor and classifies one text message.

```bash
python predict_spam.py --model logistic --text "Congratulations! You won a free gift card. Reply WIN now."
```

Optional retrain before prediction:

```bash
python predict_spam.py --model logistic --retrain --text "Hey, are we still meeting at 6 pm?"
```

## Output artifacts

Saved under `outputs/`:

- `results.json`: full metrics for all runs.
- `federated_rounds_<model>.csv`: round-by-round validation metrics.
- `convergence_<model>.png`: convergence curves.

## Notes on realism and robustness

- Non-IID simulation uses a Dirichlet partition for label skew across clients.
- Client sampling is enabled each round through Flower strategy fractions.
- Client raw data never leaves clients; only model weights are aggregated.
- Differential privacy is optional and configured with clipping/noise parameters.
- Secure aggregation is not enabled by default in this implementation. For production-grade deployment, integrate Flower SecAgg+ workflow or a trusted secure aggregation backend.

## Accuracy improvement ideas

- Increase rounds (for example from 60 to 100) and tune local epochs.
- Use validation-based early stopping per client and server-side checkpointing.
- Apply richer preprocessing (character n-grams, URL/domain features, punctuation cues).
- Add focal loss or dynamic class weights for severe imbalance.
- Use a distilled pretrained language model and federated fine-tuning with layer freezing.
- Combine robust aggregation (median/trimmed mean) to reduce poisoning sensitivity.
- Evaluate calibration (temperature scaling) to improve probability quality.
