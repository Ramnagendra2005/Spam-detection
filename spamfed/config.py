from dataclasses import dataclass, field
from pathlib import Path
from typing import List

#UCI SMS Spam, Apache SpamAssassin, and UCI phishing datasets, plus optional local datasets for federated experiments
@dataclass
class DataConfig:
    dataset_url: str = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
    )
    spamassassin_urls: List[str] = field(
        default_factory=lambda: [
            "https://spamassassin.apache.org/old/publiccorpus/20021010_easy_ham.tar.bz2",
            "https://spamassassin.apache.org/old/publiccorpus/20021010_hard_ham.tar.bz2",
            "https://spamassassin.apache.org/old/publiccorpus/20021010_spam.tar.bz2",
            "https://spamassassin.apache.org/old/publiccorpus/20030228_easy_ham_2.tar.bz2",
            "https://spamassassin.apache.org/old/publiccorpus/20050311_spam_2.tar.bz2",
        ]
    )
    uci_phishing_url: str = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/00327/Training%20Dataset.arff"
    )
    dataset_cache_dir: Path = Path("data")
    external_dataset_dir: Path = Path("data/external")
    include_sms_dataset: bool = True
    include_spamassassin_dataset: bool = True
    include_uci_phishing_dataset: bool = True
    include_external_datasets: bool = True
    test_size: float = 0.2
    validation_size: float = 0.1
    random_state: int = 42
    min_token_frequency: int = 2
    max_vocab_size: int = 20000
    max_sequence_length: int = 80
    use_stemming: bool = True
    use_lemmatization: bool = False


@dataclass
class FederatedConfig:
    num_clients: int = 20
    rounds: int = 60
    fraction_fit: float = 0.3
    fraction_evaluate: float = 0.3
    local_epochs: int = 2
    local_batch_size: int = 32
    learning_rate: float = 1e-3
    non_iid_alpha: float = 0.3
    min_client_samples: int = 25
    dp_clip_norm: float = 0.0
    dp_noise_multiplier: float = 0.0


@dataclass
class ModelConfig:
    deep_models: List[str] = field(default_factory=lambda: ["lstm", "bilstm", "transformer"])
    embedding_dim: int = 128
    hidden_dim: int = 128
    num_layers: int = 1
    dropout: float = 0.25
    transformer_heads: int = 4
    transformer_ff_dim: int = 256


@dataclass
class TrainConfig:
    centralized_epochs: int = 8
    centralized_batch_size: int = 64
    centralized_learning_rate: float = 1e-3
    use_class_weights: bool = False
    use_smote_for_classical: bool = False


@dataclass
class ExperimentConfig:
    data: DataConfig = field(default_factory=DataConfig)
    federated: FederatedConfig = field(default_factory=FederatedConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    output_dir: Path = Path("outputs")
    seed: int = 42
