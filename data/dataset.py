"""
Dataset loading and preprocessing for Tox21.
"""

import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from torch_geometric.data import Data, Batch
from torch_geometric.loader import DataLoader as PyGDataLoader
from sklearn.model_selection import train_test_split, StratifiedKFold
from typing import List, Tuple, Optional, Dict
from tqdm import tqdm

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.graph_utils import smiles_to_graph, validate_smiles


class Tox21Dataset:
    """
    Tox21 Dataset loader and preprocessor.
    """

    def __init__(self, data_path: str, targets: List[str], random_seed: int = 42):
        """
        Initialize dataset.

        Args:
            data_path: Path to tox21.csv file
            targets: List of target column names
            random_seed: Random seed for reproducibility
        """
        self.data_path = data_path
        self.targets = targets
        self.random_seed = random_seed

        self.df = None
        self.smiles = None
        self.labels = None
        self.valid_indices = None

        self._load_and_preprocess()

    def _load_and_preprocess(self) -> None:
        """Load and preprocess the dataset."""
        print(f"Loading data from {self.data_path}...")
        raw_df = pd.read_csv(self.data_path)

        # Validate SMILES
        print("Validating SMILES strings...")
        valid_rows = []
        for idx, smiles in enumerate(tqdm(raw_df["smiles"].tolist(), desc="Validating")):
            if validate_smiles(smiles):
                valid_rows.append(idx)

        if len(valid_rows) < len(raw_df):
            print(f"[Warning] Dropped {len(raw_df) - len(valid_rows)} invalid SMILES.")

        self.df = raw_df.iloc[valid_rows].reset_index(drop=True)
        self.smiles = self.df["smiles"].tolist()
        self.labels = self.df[self.targets].astype("float32").values
        self.valid_indices = valid_rows

        print(f"Dataset loaded: {len(self.smiles)} valid molecules, {len(self.targets)} tasks")

    def get_train_test_split(self, test_ratio: float = 0.1,
                              stratify_task: Optional[str] = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Split dataset into train and test sets.

        Args:
            test_ratio: Ratio of test set
            stratify_task: Task name to use for stratification

        Returns:
            Tuple of (train_indices, test_indices)
        """
        indices = np.arange(len(self.smiles))

        stratify = None
        if stratify_task and stratify_task in self.targets:
            task_idx = self.targets.index(stratify_task)
            stratify = pd.Series(self.labels[:, task_idx]).fillna(0)

        train_idx, test_idx = train_test_split(
            indices,
            test_size=test_ratio,
            random_state=self.random_seed,
            stratify=stratify
        )

        print(f"Train/Test split: {len(train_idx)} / {len(test_idx)}")
        return train_idx, test_idx

    def get_kfold_splits(self, n_folds: int = 5,
                         stratify_task: Optional[str] = None) -> List[Tuple[np.ndarray, np.ndarray]]:
        """
        Get k-fold cross-validation splits.

        Args:
            n_folds: Number of folds
            stratify_task: Task name to use for stratification

        Returns:
            List of (train_indices, val_indices) tuples
        """
        indices = np.arange(len(self.smiles))

        if stratify_task and stratify_task in self.targets:
            task_idx = self.targets.index(stratify_task)
            stratify_labels = pd.Series(self.labels[:, task_idx]).fillna(0).values
            kfold = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=self.random_seed)
            splits = list(kfold.split(indices, stratify_labels))
        else:
            from sklearn.model_selection import KFold
            kfold = KFold(n_splits=n_folds, shuffle=True, random_state=self.random_seed)
            splits = list(kfold.split(indices))

        return splits

    def get_missing_rates(self) -> Dict[str, float]:
        """Get missing label rates for each task."""
        rates = {}
        for i, task in enumerate(self.targets):
            missing = np.isnan(self.labels[:, i]).sum()
            rates[task] = missing / len(self.labels) * 100
        return rates


class MoleculeGraphDataset(Dataset):
    """
    PyTorch Dataset for molecular graphs.
    """

    def __init__(self, smiles_list: List[str], labels: np.ndarray,
                 indices: Optional[np.ndarray] = None):
        """
        Initialize dataset.

        Args:
            smiles_list: List of SMILES strings
            labels: Label array (n_samples, n_tasks)
            indices: Indices to use (subset)
        """
        self.smiles_list = smiles_list
        self.labels = labels
        self.indices = indices if indices is not None else np.arange(len(smiles_list))

        # Pre-convert graphs
        self.graphs = []
        print("Converting SMILES to graphs...")
        for idx in tqdm(self.indices, desc="Building graphs"):
            graph = smiles_to_graph(smiles_list[idx])
            if graph is not None:
                graph.y = torch.tensor(labels[idx], dtype=torch.float32)
                graph.idx = idx
                self.graphs.append(graph)

        print(f"Created {len(self.graphs)} graphs")

    def __len__(self) -> int:
        return len(self.graphs)

    def __getitem__(self, idx: int) -> Data:
        return self.graphs[idx]


class MultimodalDataset(Dataset):
    """
    Dataset for multimodal (GIN + ChemBERTa) training.
    """

    def __init__(self, gin_embeddings: np.ndarray, bert_embeddings: np.ndarray,
                 labels: np.ndarray):
        """
        Initialize dataset.

        Args:
            gin_embeddings: GIN graph embeddings (n_samples, gin_dim)
            bert_embeddings: ChemBERTa embeddings (n_samples, bert_dim)
            labels: Label array (n_samples, n_tasks)
        """
        self.gin_embeddings = torch.tensor(gin_embeddings, dtype=torch.float32)
        self.bert_embeddings = torch.tensor(bert_embeddings, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

        # Concatenate embeddings
        self.fused_embeddings = torch.cat([self.bert_embeddings, self.gin_embeddings], dim=1)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.fused_embeddings[idx], self.labels[idx]


def create_graph_dataloader(smiles_list: List[str], labels: np.ndarray,
                            indices: np.ndarray, batch_size: int = 64,
                            shuffle: bool = True) -> PyGDataLoader:
    """
    Create PyTorch Geometric DataLoader for molecular graphs.

    Args:
        smiles_list: List of SMILES strings
        labels: Label array
        indices: Indices to use
        batch_size: Batch size
        shuffle: Whether to shuffle

    Returns:
        PyTorch Geometric DataLoader
    """
    dataset = MoleculeGraphDataset(smiles_list, labels, indices)
    return PyGDataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def create_multimodal_dataloader(gin_embeddings: np.ndarray, bert_embeddings: np.ndarray,
                                  labels: np.ndarray, batch_size: int = 64,
                                  shuffle: bool = True) -> DataLoader:
    """
    Create DataLoader for multimodal training.

    Args:
        gin_embeddings: GIN embeddings
        bert_embeddings: ChemBERTa embeddings
        labels: Labels
        batch_size: Batch size
        shuffle: Whether to shuffle

    Returns:
        PyTorch DataLoader
    """
    dataset = MultimodalDataset(gin_embeddings, bert_embeddings, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)
