"""
ChemBERTa embeddings extractor for SMILES sequences.
"""

import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from typing import List, Optional
from tqdm import tqdm


class ChemBERTaEmbedder:
    """
    ChemBERTa embedding extractor for SMILES strings.

    Uses pretrained ChemBERTa model to generate contextual embeddings
    from SMILES representations.
    """

    def __init__(self, model_name: str = "DeepChem/ChemBERTa-77M-MLM",
                 device: str = "cuda", max_length: int = 512):
        """
        Initialize ChemBERTa embedder.

        Args:
            model_name: Hugging Face model name
            device: Device to use
            max_length: Maximum sequence length
        """
        self.model_name = model_name
        self.device = device
        self.max_length = max_length

        print(f"Loading ChemBERTa model: {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device)
        self.model.eval()

        # Get embedding dimension
        self.embedding_dim = self.model.config.hidden_size
        print(f"ChemBERTa loaded. Embedding dimension: {self.embedding_dim}")

    def embed_batch(self, smiles_batch: List[str]) -> np.ndarray:
        """
        Embed a batch of SMILES strings.

        Args:
            smiles_batch: List of SMILES strings

        Returns:
            Numpy array of embeddings (batch_size, embedding_dim)
        """
        # Tokenize
        encoded = self.tokenizer(
            smiles_batch,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length
        ).to(self.device)

        # Get embeddings
        with torch.no_grad():
            outputs = self.model(**encoded)
            # Use [CLS] token embedding (first token)
            embeddings = outputs.last_hidden_state[:, 0, :]

        return embeddings.cpu().numpy()

    def embed_all(self, smiles_list: List[str], batch_size: int = 128,
                  show_progress: bool = True) -> np.ndarray:
        """
        Embed all SMILES strings in a list.

        Args:
            smiles_list: List of SMILES strings
            batch_size: Batch size for processing
            show_progress: Show progress bar

        Returns:
            Numpy array of embeddings (n_samples, embedding_dim)
        """
        all_embeddings = []

        iterator = range(0, len(smiles_list), batch_size)
        if show_progress:
            iterator = tqdm(iterator, desc="Extracting ChemBERTa embeddings")

        for i in iterator:
            batch = smiles_list[i:i + batch_size]
            embeddings = self.embed_batch(batch)
            all_embeddings.append(embeddings)

        return np.vstack(all_embeddings).astype("float32")

    def embed_single(self, smiles: str) -> np.ndarray:
        """
        Embed a single SMILES string.

        Args:
            smiles: SMILES string

        Returns:
            Embedding array (embedding_dim,)
        """
        return self.embed_batch([smiles])[0]


class ChemBERTaWithMLP(torch.nn.Module):
    """
    ChemBERTa with MLP head for classification.

    Uses frozen ChemBERTa embeddings with trainable MLP.
    """

    def __init__(self, embedding_dim: int = 384, hidden_dim: int = 256,
                 num_tasks: int = 12, dropout: float = 0.3):
        """
        Initialize model.

        Args:
            embedding_dim: ChemBERTa embedding dimension
            hidden_dim: MLP hidden dimension
            num_tasks: Number of output tasks
            dropout: Dropout rate
        """
        super().__init__()

        self.mlp = torch.nn.Sequential(
            torch.nn.Linear(embedding_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, num_tasks),
            torch.nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: ChemBERTa embeddings (batch_size, embedding_dim)

        Returns:
            Predictions (batch_size, num_tasks)
        """
        return self.mlp(x)


def create_chemberta_embeddings(smiles_list: List[str],
                                 model_name: str = "DeepChem/ChemBERTa-77M-MLM",
                                 device: str = "cuda",
                                 batch_size: int = 128) -> np.ndarray:
    """
    Convenience function to create ChemBERTa embeddings.

    Args:
        smiles_list: List of SMILES strings
        model_name: Hugging Face model name
        device: Device to use
        batch_size: Batch size

    Returns:
        Numpy array of embeddings
    """
    embedder = ChemBERTaEmbedder(model_name, device)
    return embedder.embed_all(smiles_list, batch_size)
