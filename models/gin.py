"""
Graph Isomorphism Network (GIN) for molecular representation learning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, global_mean_pool, global_add_pool
from torch_geometric.data import Data, Batch
from typing import Optional, Literal
import numpy as np


class GINModel(nn.Module):
    """
    Graph Isomorphism Network for molecular graphs.

    Architecture:
        - Multiple GIN layers with MLP
        - Global pooling (sum or mean)
        - Optional output layer for classification
    """

    def __init__(self, input_dim: int = 8, hidden_dim: int = 128,
                 num_layers: int = 5, dropout: float = 0.2,
                 num_tasks: Optional[int] = None,
                 pooling: Literal["sum", "mean"] = "mean"):
        """
        Initialize GIN model.

        Args:
            input_dim: Input feature dimension (atom features)
            hidden_dim: Hidden layer dimension
            num_layers: Number of GIN layers
            dropout: Dropout rate
            num_tasks: Number of output tasks (None for embedding only)
            pooling: Pooling method ("sum" or "mean")
        """
        super().__init__()

        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout_rate = dropout
        self.num_tasks = num_tasks
        self.pooling = pooling

        # Linear layers for initial projection
        self.linears = nn.ModuleList()
        self.linears.append(nn.Linear(input_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.linears.append(nn.Linear(hidden_dim, hidden_dim))

        # GIN convolution layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )
            self.convs.append(GINConv(mlp))

        # Batch normalization layers
        self.batch_norms = nn.ModuleList([
            nn.BatchNorm1d(hidden_dim) for _ in range(num_layers)
        ])

        self.dropout = nn.Dropout(dropout)

        # Output layer for classification
        if num_tasks is not None:
            self.readout = nn.Linear(hidden_dim, num_tasks)
        else:
            self.readout = None

    def forward(self, data: Data, return_embedding: bool = False) -> torch.Tensor:
        """
        Forward pass.

        Args:
            data: PyTorch Geometric Data object
            return_embedding: If True, return graph embedding instead of predictions

        Returns:
            Predictions or graph embeddings
        """
        x, edge_index, batch = data.x, data.edge_index, data.batch

        # Message passing layers
        for i, (lin, conv, bn) in enumerate(zip(self.linears, self.convs, self.batch_norms)):
            x = lin(x)
            x = F.relu(x)
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = self.dropout(x)

        # Global pooling
        if self.pooling == "sum":
            x = global_add_pool(x, batch)
        else:
            x = global_mean_pool(x, batch)

        if return_embedding or self.readout is None:
            return x

        # Classification
        x = self.readout(x)
        return torch.sigmoid(x)

    def get_embedding(self, data: Data) -> torch.Tensor:
        """
        Get graph-level embedding.

        Args:
            data: PyTorch Geometric Data object

        Returns:
            Graph embedding tensor
        """
        return self.forward(data, return_embedding=True)


def extract_gin_embeddings(model: GINModel, dataloader, device: str = "cuda") -> np.ndarray:
    """
    Extract GIN embeddings for all molecules in dataloader.

    Args:
        model: Trained GIN model
        dataloader: PyTorch Geometric DataLoader
        device: Device to use

    Returns:
        Numpy array of embeddings (n_samples, hidden_dim)
    """
    model.eval()
    embeddings = []

    with torch.no_grad():
        for data in dataloader:
            data = data.to(device)
            emb = model.get_embedding(data)
            embeddings.append(emb.cpu().numpy())

    return np.vstack(embeddings)


class GINTrainer:
    """
    Trainer for GIN model.
    """

    def __init__(self, model: GINModel, device: str = "cuda",
                 lr: float = 3e-4, weight_decay: float = 1e-4):
        """
        Initialize trainer.

        Args:
            model: GIN model
            device: Device to use
            lr: Learning rate
            weight_decay: Weight decay
        """
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )

    def masked_bce_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute masked binary cross-entropy loss.

        Args:
            pred: Predictions
            target: Targets (may contain NaN)

        Returns:
            Loss value
        """
        pred = pred.view(-1)
        target = target.view(-1)
        mask = ~torch.isnan(target)

        if mask.sum() == 0:
            return torch.tensor(0.0, device=pred.device)

        return F.binary_cross_entropy(pred[mask], target[mask])

    def train_epoch(self, dataloader) -> float:
        """
        Train for one epoch.

        Args:
            dataloader: Training DataLoader

        Returns:
            Average loss
        """
        self.model.train()
        total_loss = 0
        num_batches = 0

        for data in dataloader:
            data = data.to(self.device)

            self.optimizer.zero_grad()
            pred = self.model(data)
            loss = self.masked_bce_loss(pred, data.y)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches if num_batches > 0 else 0

    def evaluate(self, dataloader) -> tuple:
        """
        Evaluate model.

        Args:
            dataloader: Evaluation DataLoader

        Returns:
            Tuple of (predictions, labels)
        """
        self.model.eval()
        all_preds = []
        all_labels = []

        with torch.no_grad():
            for data in dataloader:
                data = data.to(self.device)
                pred = self.model(data)
                all_preds.append(pred.cpu().numpy())
                all_labels.append(data.y.cpu().numpy())

        return np.vstack(all_preds), np.vstack(all_labels)

    def fit(self, train_loader, val_loader=None, epochs: int = 50,
            patience: int = 10, verbose: bool = True) -> dict:
        """
        Train model with optional early stopping.

        Args:
            train_loader: Training DataLoader
            val_loader: Validation DataLoader (optional)
            epochs: Number of epochs
            patience: Early stopping patience
            verbose: Print progress

        Returns:
            Training history
        """
        history = {"train_loss": [], "val_loss": []}
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            history["train_loss"].append(train_loss)

            if val_loader is not None:
                self.model.eval()
                val_loss = 0
                with torch.no_grad():
                    for data in val_loader:
                        data = data.to(self.device)
                        pred = self.model(data)
                        val_loss += self.masked_bce_loss(pred, data.y).item()
                val_loss /= len(val_loader)
                history["val_loss"].append(val_loss)

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                else:
                    patience_counter += 1
                    if patience_counter >= patience:
                        if verbose:
                            print(f"Early stopping at epoch {epoch + 1}")
                        break

            if verbose and (epoch + 1) % 10 == 0:
                msg = f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}"
                if val_loader is not None:
                    msg += f" - Val Loss: {val_loss:.4f}"
                print(msg)

        return history
