import importlib
import json
import re
import tarfile
import warnings
import zipfile
from collections import Counter
from dataclasses import dataclass
from email import policy
from email.parser import BytesParser
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import csv

import numpy as np
import requests
import torch
from scipy.io import arff
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset

from .config import DataConfig


try:
    import nltk
    from nltk.corpus import stopwords
    from nltk.stem import PorterStemmer, WordNetLemmatizer
except ImportError as exc:
    raise ImportError("nltk is required. Install dependencies from requirements.txt") from exc


@dataclass
class SplitData:
    train_texts: List[str]
    val_texts: List[str]
    test_texts: List[str]
    train_texts_raw: List[str]
    val_texts_raw: List[str]
    test_texts_raw: List[str]
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    source_counts: Dict[str, int]


@dataclass
class TfidfData:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    vectorizer: TfidfVectorizer


class SequenceDataset(Dataset):
    def __init__(self, input_ids: np.ndarray, labels: np.ndarray):
        self.input_ids = torch.tensor(input_ids, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return self.input_ids.size(0)

    def __getitem__(self, index: int):
        return self.input_ids[index], self.labels[index]


class TextPreprocessor:
    def __init__(self, use_stemming: bool = True, use_lemmatization: bool = False):
        _ensure_nltk_resources()
        self.stop_words = set(stopwords.words("english"))
        self.pattern = re.compile(r"[a-zA-Z']+")
        self.stemmer = PorterStemmer() if use_stemming else None
        self.lemmatizer = WordNetLemmatizer() if use_lemmatization else None

    def __call__(self, text: str) -> str:
        text = text.lower().strip()
        tokens = self.pattern.findall(text)
        cleaned: List[str] = []
        for token in tokens:
            if token in self.stop_words:
                continue
            if self.stemmer is not None:
                token = self.stemmer.stem(token)
            elif self.lemmatizer is not None:
                token = self.lemmatizer.lemmatize(token)
            cleaned.append(token)
        return " ".join(cleaned)


def _ensure_nltk_resources() -> None:
    resources = ["stopwords", "wordnet", "omw-1.4", "punkt"]
    for resource in resources:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            try:
                nltk.download(resource, quiet=True)
            except Exception:
                # The run can continue with already available resources.
                pass


def _normalize_binary_label(value) -> Optional[int]:
    if value is None:
        return None

    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")

    if isinstance(value, (np.integer, int)):
        return 1 if int(value) > 0 else 0

    if isinstance(value, (np.floating, float)):
        return 1 if float(value) > 0.0 else 0

    label = str(value).strip().lower()
    if not label:
        return None

    positive_labels = {
        "1",
        "spam",
        "phishing",
        "phish",
        "fraud",
        "malicious",
        "junk",
        "yes",
        "true",
        "positive",
    }
    negative_labels = {
        "0",
        "-1",
        "ham",
        "not spam",
        "legit",
        "legitimate",
        "safe",
        "no",
        "false",
        "negative",
    }

    if label in positive_labels:
        return 1
    if label in negative_labels:
        return 0

    try:
        return 1 if float(label) > 0 else 0
    except ValueError:
        return None


def _download_to_path(url: str, destination: Path, timeout: int = 120) -> bool:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()
        destination.write_bytes(response.content)
        return True
    except Exception as exc:
        warnings.warn(f"Failed to download {url}: {exc}", RuntimeWarning)
        return False


def _extract_email_text(raw_email: bytes) -> str:
    try:
        message = BytesParser(policy=policy.default).parsebytes(raw_email)
        text_parts: List[str] = []
        if message.is_multipart():
            for part in message.walk():
                if part.get_content_type() != "text/plain":
                    continue
                payload = part.get_payload(decode=True)
                if payload is None:
                    continue
                charset = part.get_content_charset() or "utf-8"
                text_parts.append(payload.decode(charset, errors="ignore"))
        else:
            payload = message.get_payload(decode=True)
            if payload is not None:
                charset = message.get_content_charset() or "utf-8"
                text_parts.append(payload.decode(charset, errors="ignore"))

        if text_parts:
            return "\n".join(text_parts)
    except Exception:
        pass

    return raw_email.decode("utf-8", errors="ignore")


def load_spamassassin_dataset(config: DataConfig) -> Tuple[List[str], np.ndarray]:
    base_dir = config.dataset_cache_dir / "spamassassin"
    archive_dir = base_dir / "archives"
    extract_dir = base_dir / "extracted"
    archive_dir.mkdir(parents=True, exist_ok=True)
    extract_dir.mkdir(parents=True, exist_ok=True)

    texts: List[str] = []
    labels: List[int] = []

    for url in config.spamassassin_urls:
        archive_name = url.split("/")[-1]
        archive_path = archive_dir / archive_name
        if not archive_path.exists():
            if not _download_to_path(url, archive_path):
                continue

        corpus_name = archive_name.replace(".tar.bz2", "")
        corpus_dir = extract_dir / corpus_name
        if not corpus_dir.exists():
            corpus_dir.mkdir(parents=True, exist_ok=True)
            try:
                with tarfile.open(archive_path, mode="r:bz2") as tar_handle:
                    tar_handle.extractall(path=corpus_dir)
            except Exception as exc:
                warnings.warn(f"Failed to extract {archive_path}: {exc}", RuntimeWarning)
                continue

        label = 1 if "spam" in corpus_name.lower() else 0
        for email_path in corpus_dir.rglob("*"):
            if not email_path.is_file():
                continue
            try:
                raw = email_path.read_bytes()
            except Exception:
                continue
            text = _extract_email_text(raw)
            cleaned = str(text).strip()
            if not cleaned:
                continue
            texts.append(cleaned)
            labels.append(label)

    return texts, np.array(labels, dtype=np.int64)


def load_uci_phishing_dataset(config: DataConfig) -> Tuple[List[str], np.ndarray]:
    dataset_path = config.dataset_cache_dir / "phishing_training_dataset.arff"
    if not dataset_path.exists():
        _download_to_path(config.uci_phishing_url, dataset_path)
    if not dataset_path.exists():
        return [], np.array([], dtype=np.int64)

    try:
        records, metadata = arff.loadarff(dataset_path)
    except Exception as exc:
        warnings.warn(f"Failed to parse phishing dataset {dataset_path}: {exc}", RuntimeWarning)
        return [], np.array([], dtype=np.int64)

    names = list(metadata.names())
    label_name = None
    for candidate in names:
        if candidate.lower() in {"result", "class", "label", "target"}:
            label_name = candidate
            break
    if label_name is None:
        label_name = names[-1]

    feature_names = [name for name in names if name != label_name]

    texts: List[str] = []
    labels: List[int] = []
    for row in records:
        label = _normalize_binary_label(row[label_name])
        if label is None:
            continue

        token_parts: List[str] = []
        for feature_name in feature_names:
            value = row[feature_name]
            if isinstance(value, bytes):
                value = value.decode("utf-8", errors="ignore")
            if isinstance(value, np.generic):
                value = value.item()
            token_parts.append(f"{feature_name}_{value}")

        text = " ".join(token_parts)
        if not text:
            continue
        texts.append(text)
        labels.append(label)

    return texts, np.array(labels, dtype=np.int64)


def _extract_text_label_columns(fieldnames: List[str]) -> Tuple[Optional[str], Optional[str]]:
    normalized = {name.lower(): name for name in fieldnames}

    label_keys = ["label", "class", "target", "y", "is_spam", "spam"]
    text_keys = ["text", "message", "content", "body", "sms", "email"]

    label_col = next((normalized[key] for key in label_keys if key in normalized), None)
    text_col = next((normalized[key] for key in text_keys if key in normalized), None)
    return label_col, text_col


def _load_delimited_dataset(path: Path, delimiter: str) -> Tuple[List[str], List[int]]:
    texts: List[str] = []
    labels: List[int] = []

    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        sample = handle.read(4096)
        handle.seek(0)

        has_header = False
        try:
            has_header = csv.Sniffer().has_header(sample)
        except Exception:
            has_header = True

        if has_header:
            reader = csv.DictReader(handle, delimiter=delimiter)
            fields = reader.fieldnames or []
            label_col, text_col = _extract_text_label_columns(fields)

            if label_col is None and len(fields) >= 1:
                label_col = fields[0]
            if text_col is None and len(fields) >= 2:
                text_col = fields[1]

            if label_col is None or text_col is None:
                return texts, labels

            for row in reader:
                label = _normalize_binary_label(row.get(label_col))
                text = str(row.get(text_col, "")).strip()
                if label is None or not text:
                    continue
                texts.append(text)
                labels.append(label)
        else:
            reader = csv.reader(handle, delimiter=delimiter)
            for row in reader:
                if len(row) < 2:
                    continue
                label = _normalize_binary_label(row[0])
                text = " ".join(part.strip() for part in row[1:] if part.strip())
                if label is None or not text:
                    continue
                texts.append(text)
                labels.append(label)

    return texts, labels


def _load_text_dataset(path: Path) -> Tuple[List[str], List[int]]:
    texts: List[str] = []
    labels: List[int] = []

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            row = line.strip()
            if not row:
                continue

            if "\t" in row:
                maybe_label, maybe_text = row.split("\t", 1)
                label = _normalize_binary_label(maybe_label)
                text = maybe_text.strip()
                if label is not None and text:
                    texts.append(text)
                    labels.append(label)
                    continue

            if row.lower().startswith("spam:"):
                texts.append(row.split(":", 1)[1].strip())
                labels.append(1)
            elif row.lower().startswith("ham:"):
                texts.append(row.split(":", 1)[1].strip())
                labels.append(0)

    return texts, labels


def _load_jsonl_dataset(path: Path) -> Tuple[List[str], List[int]]:
    texts: List[str] = []
    labels: List[int] = []

    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            row = line.strip()
            if not row:
                continue
            try:
                payload = json.loads(row)
            except json.JSONDecodeError:
                continue
            if not isinstance(payload, dict):
                continue

            label = None
            text = None
            for key in ("label", "class", "target", "y", "spam"):
                if key in payload:
                    label = _normalize_binary_label(payload.get(key))
                    if label is not None:
                        break
            for key in ("text", "message", "content", "body", "sms", "email"):
                if key in payload:
                    text = str(payload.get(key, "")).strip()
                    if text:
                        break

            if label is None or not text:
                continue
            texts.append(text)
            labels.append(label)

    return texts, labels


def load_external_datasets(config: DataConfig) -> Tuple[List[str], np.ndarray]:
    root = config.external_dataset_dir
    if not root.exists():
        return [], np.array([], dtype=np.int64)

    texts: List[str] = []
    labels: List[int] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue

        suffix = path.suffix.lower()
        loaded_texts: List[str] = []
        loaded_labels: List[int] = []

        try:
            if suffix == ".csv":
                loaded_texts, loaded_labels = _load_delimited_dataset(path, ",")
            elif suffix == ".tsv":
                loaded_texts, loaded_labels = _load_delimited_dataset(path, "\t")
            elif suffix == ".txt":
                loaded_texts, loaded_labels = _load_text_dataset(path)
            elif suffix == ".jsonl":
                loaded_texts, loaded_labels = _load_jsonl_dataset(path)
        except Exception as exc:
            warnings.warn(f"Failed to parse external dataset {path}: {exc}", RuntimeWarning)
            continue

        texts.extend(loaded_texts)
        labels.extend(loaded_labels)

    return texts, np.array(labels, dtype=np.int64)


def load_combined_training_corpus(config: DataConfig) -> Tuple[List[str], np.ndarray, Dict[str, int]]:
    corpora: List[Tuple[str, List[str], np.ndarray]] = []

    if config.include_sms_dataset:
        sms_texts, sms_labels = load_sms_spam_dataset(config)
        corpora.append(("sms", sms_texts, sms_labels))

    if config.include_spamassassin_dataset:
        sa_texts, sa_labels = load_spamassassin_dataset(config)
        corpora.append(("spamassassin", sa_texts, sa_labels))

    if config.include_uci_phishing_dataset:
        phishing_texts, phishing_labels = load_uci_phishing_dataset(config)
        corpora.append(("uci_phishing", phishing_texts, phishing_labels))

    if config.include_external_datasets:
        ext_texts, ext_labels = load_external_datasets(config)
        corpora.append(("external", ext_texts, ext_labels))

    all_texts: List[str] = []
    all_labels: List[int] = []
    source_counts: Dict[str, int] = {}
    for name, texts, labels in corpora:
        if len(texts) == 0:
            continue
        source_counts[name] = len(texts)
        all_texts.extend([str(text) for text in texts])
        all_labels.extend([int(label) for label in np.asarray(labels).tolist()])

    if not all_texts:
        raise RuntimeError("No training data available. Enable at least one dataset source.")

    # Deduplicate by normalized raw text to avoid repeated examples across corpora.
    merged: Dict[str, int] = {}
    surface_text: Dict[str, str] = {}
    for text, label in zip(all_texts, all_labels):
        normalized = re.sub(r"\s+", " ", text.strip().lower())
        if not normalized:
            continue
        if normalized in merged:
            merged[normalized] = max(merged[normalized], int(label))
        else:
            merged[normalized] = int(label)
            surface_text[normalized] = text.strip()

    dedup_texts = [surface_text[key] for key in merged.keys()]
    dedup_labels = np.array([merged[key] for key in merged.keys()], dtype=np.int64)
    source_counts["total_deduplicated"] = int(len(dedup_texts))

    return dedup_texts, dedup_labels, source_counts


def load_sms_spam_dataset(config: DataConfig) -> Tuple[List[str], np.ndarray]:
    cache_dir = config.dataset_cache_dir
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_path = cache_dir / "SMSSpamCollection"

    if not data_path.exists():
        zip_path = cache_dir / "smsspamcollection.zip"
        if not zip_path.exists():
            response = requests.get(config.dataset_url, timeout=60)
            response.raise_for_status()
            zip_path.write_bytes(response.content)
        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(cache_dir)

    texts: List[str] = []
    labels: List[int] = []
    with data_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            row = line.rstrip("\n")
            if not row:
                continue
            if "\t" not in row:
                continue
            label, text = row.split("\t", 1)
            texts.append(str(text))
            labels.append(1 if label.strip().lower() == "spam" else 0)

    return texts, np.array(labels, dtype=np.int64)


def prepare_splits(config: DataConfig) -> SplitData:
    texts, labels, source_counts = load_combined_training_corpus(config)
    if len(np.unique(labels)) < 2:
        raise RuntimeError("Training corpus must contain both spam and ham labels")

    X_train_val_raw, X_test_raw, y_train_val, y_test = train_test_split(
        texts,
        labels,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=labels,
    )

    val_ratio_within_train_val = config.validation_size / max(1e-8, (1.0 - config.test_size))
    X_train_raw, X_val_raw, y_train, y_val = train_test_split(
        X_train_val_raw,
        y_train_val,
        test_size=val_ratio_within_train_val,
        random_state=config.random_state,
        stratify=y_train_val,
    )

    preprocessor = TextPreprocessor(
        use_stemming=config.use_stemming,
        use_lemmatization=config.use_lemmatization,
    )
    X_train = [preprocessor(text) for text in X_train_raw]
    X_val = [preprocessor(text) for text in X_val_raw]
    X_test = [preprocessor(text) for text in X_test_raw]

    return SplitData(
        train_texts=X_train,
        val_texts=X_val,
        test_texts=X_test,
        train_texts_raw=[str(text).lower().strip() for text in X_train_raw],
        val_texts_raw=[str(text).lower().strip() for text in X_val_raw],
        test_texts_raw=[str(text).lower().strip() for text in X_test_raw],
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        source_counts=source_counts,
    )


def build_tfidf(
    split_data: SplitData,
    max_features: int = 20000,
    ngram_range: Tuple[int, int] = (1, 2),
) -> TfidfData:
    vectorizer = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    X_train = vectorizer.fit_transform(split_data.train_texts)
    X_val = vectorizer.transform(split_data.val_texts)
    X_test = vectorizer.transform(split_data.test_texts)
    return TfidfData(X_train=X_train, X_val=X_val, X_test=X_test, vectorizer=vectorizer)


def tokenize_text(text: str) -> List[str]:
    return text.split()


def build_vocab(
    texts: Sequence[str],
    min_freq: int,
    max_vocab_size: int,
) -> Dict[str, int]:
    token_counts = Counter()
    for text in texts:
        token_counts.update(tokenize_text(text))

    vocab = {"<PAD>": 0, "<UNK>": 1}
    for token, count in token_counts.most_common(max_vocab_size):
        if count < min_freq:
            continue
        vocab[token] = len(vocab)
    return vocab


def encode_texts(
    texts: Sequence[str],
    vocab: Dict[str, int],
    max_length: int,
) -> np.ndarray:
    encoded = np.zeros((len(texts), max_length), dtype=np.int64)
    for idx, text in enumerate(texts):
        token_ids = [vocab.get(token, vocab["<UNK>"]) for token in tokenize_text(text)]
        token_ids = token_ids[:max_length]
        encoded[idx, : len(token_ids)] = token_ids
    return encoded


def encode_with_bert_tokenizer(
    texts: Sequence[str],
    max_length: int,
    model_name: str = "distilbert-base-uncased",
) -> Tuple[np.ndarray, Optional[Dict[str, int]]]:
    try:
        transformers_module = importlib.import_module("transformers")
        auto_tokenizer = getattr(transformers_module, "AutoTokenizer")
    except (ImportError, ModuleNotFoundError, AttributeError):
        return np.zeros((len(texts), max_length), dtype=np.int64), None

    tokenizer = auto_tokenizer.from_pretrained(model_name)
    encoded = tokenizer(
        list(texts),
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="np",
    )
    return encoded["input_ids"].astype(np.int64), tokenizer.get_vocab()


def dirichlet_partition(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    min_client_size: int,
    seed: int,
) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels)
    classes = np.unique(labels)

    if num_clients <= 0:
        raise ValueError("num_clients must be > 0")
    if alpha <= 0:
        raise ValueError("alpha must be > 0")

    total_samples = int(labels.shape[0])
    if total_samples < num_clients:
        raise ValueError("num_clients cannot exceed number of samples")

    # Keep user intent, but cap to what is mathematically feasible.
    target_min_size = int(min_client_size)
    max_feasible_min = total_samples // num_clients
    if target_min_size > max_feasible_min:
        warnings.warn(
            (
                f"min_client_size={target_min_size} is infeasible for {num_clients} clients and "
                f"{total_samples} samples. Using {max_feasible_min} instead."
            ),
            RuntimeWarning,
        )
        target_min_size = max_feasible_min

    best_partition: List[List[int]] = []
    best_min_size = -1

    def _attempt_partition(alpha_value: float) -> Tuple[bool, List[List[int]], int]:
        client_indices_local: List[List[int]] = [[] for _ in range(num_clients)]
        for class_id in classes:
            class_idx = np.where(labels == class_id)[0]
            rng.shuffle(class_idx)
            proportions = rng.dirichlet([alpha_value] * num_clients)
            split_points = (np.cumsum(proportions) * len(class_idx)).astype(int)[:-1]
            shards = np.split(class_idx, split_points)
            for client_id, shard in enumerate(shards):
                client_indices_local[client_id].extend(shard.tolist())

        sizes_local = np.array([len(indices) for indices in client_indices_local], dtype=np.int64)
        return bool(sizes_local.min() >= target_min_size), client_indices_local, int(sizes_local.min())

    alpha_schedule = [alpha, max(alpha, 0.6), max(alpha, 1.0)]
    for alpha_value in alpha_schedule:
        for _ in range(80):
            ok, partition, min_size = _attempt_partition(alpha_value)
            if min_size > best_min_size:
                best_min_size = min_size
                best_partition = partition
            if ok:
                return [np.array(sorted(indices), dtype=np.int64) for indices in partition]

    if not best_partition:
        raise RuntimeError("Failed to create any client partition")

    # Recovery: rebalance client sizes while preserving as much non-IID skew as possible.
    sizes = [len(indices) for indices in best_partition]
    while min(sizes) < target_min_size:
        low = int(np.argmin(sizes))
        high = int(np.argmax(sizes))

        needed = target_min_size - sizes[low]
        can_give = sizes[high] - target_min_size
        move_count = min(needed, can_give)
        if move_count <= 0:
            break

        chosen = rng.choice(best_partition[high], size=move_count, replace=False)
        chosen_set = set(int(x) for x in np.asarray(chosen).tolist())

        best_partition[high] = [idx for idx in best_partition[high] if idx not in chosen_set]
        best_partition[low].extend(int(x) for x in chosen)
        sizes[high] = len(best_partition[high])
        sizes[low] = len(best_partition[low])

    final_min = min(len(indices) for indices in best_partition)
    if final_min < target_min_size:
        warnings.warn(
            (
                f"Could not fully satisfy min_client_size={target_min_size}; "
                f"using best achievable min size {final_min}."
            ),
            RuntimeWarning,
        )
    else:
        warnings.warn(
            (
                "Dirichlet partition required automatic rebalancing to satisfy "
                f"min_client_size={target_min_size}."
            ),
            RuntimeWarning,
        )

    return [np.array(sorted(indices), dtype=np.int64) for indices in best_partition]
