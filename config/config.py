"""
Configuration settings for Multimodal Toxicity Prediction.
"""

import torch
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class DataConfig:
    """Data configuration."""
    data_path: str = "data/tox21.csv"
    train_ratio: float = 0.9
    test_ratio: float = 0.1
    random_seed: int = 42

    # Target columns (Tox21 endpoints)
    targets: List[str] = field(default_factory=lambda: [
        "NR-AR", "NR-AR-LBD", "NR-AhR", "NR-Aromatase",
        "NR-ER", "NR-ER-LBD", "NR-PPAR-gamma",
        "SR-ARE", "SR-ATAD5", "SR-HSE", "SR-MMP", "SR-p53"
    ])


@dataclass
class GINConfig:
    """GIN model configuration."""
    input_dim: int = 8          # Atom feature dimension
    hidden_dim: int = 128       # Hidden layer dimension
    num_layers: int = 5         # Number of GIN layers
    dropout: float = 0.2        # Dropout rate


@dataclass
class ChemBERTaConfig:
    """ChemBERTa configuration."""
    model_name: str = "DeepChem/ChemBERTa-77M-MLM"
    embedding_dim: int = 384    # Output embedding dimension
    max_length: int = 512       # Maximum sequence length
    batch_size: int = 128       # Batch size for embedding extraction


@dataclass
class MultimodalConfig:
    """Multimodal fusion model configuration."""
    gin_dim: int = 128          # GIN embedding dimension
    bert_dim: int = 384         # ChemBERTa embedding dimension
    fused_dim: int = 512        # Concatenated dimension (gin_dim + bert_dim)
    hidden_dims: List[int] = field(default_factory=lambda: [256, 256])
    dropout: float = 0.3
    num_tasks: int = 12         # Number of toxicity tasks


@dataclass
class TrainingConfig:
    """Training configuration."""
    # GIN training
    gin_epochs: int = 50
    gin_batch_size: int = 64
    gin_lr: float = 3e-4
    gin_weight_decay: float = 1e-4

    # Multimodal DNN training
    dnn_epochs: int = 100
    dnn_batch_size: int = 64
    dnn_lr: float = 1e-3
    dnn_weight_decay: float = 1e-4

    # Early stopping
    patience: int = 15
    min_delta: float = 1e-4

    # Cross-validation
    n_folds: int = 5

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    # Logging
    log_interval: int = 10
    save_dir: str = "checkpoints"


@dataclass
class Config:
    """Main configuration class."""
    data: DataConfig = field(default_factory=DataConfig)
    gin: GINConfig = field(default_factory=GINConfig)
    chemberta: ChemBERTaConfig = field(default_factory=ChemBERTaConfig)
    multimodal: MultimodalConfig = field(default_factory=MultimodalConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)

    def __post_init__(self):
        # Ensure consistency
        self.multimodal.gin_dim = self.gin.hidden_dim
        self.multimodal.bert_dim = self.chemberta.embedding_dim
        self.multimodal.fused_dim = self.gin.hidden_dim + self.chemberta.embedding_dim
        self.multimodal.num_tasks = len(self.data.targets)


def get_config() -> Config:
    """Get default configuration."""
    return Config()
