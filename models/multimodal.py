"""
Multimodal fusion model combining GIN and ChemBERTa.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import numpy as np
from typing import List, Tuple, Optional


class MultimodalDNN(nn.Module):
    """
    Multimodal Deep Neural Network for toxicity prediction.

    Combines GIN graph embeddings with ChemBERTa text embeddings
    through concatenation and MLP classification.
    """

    def __init__(self, gin_dim: int = 128, bert_dim: int = 384,
                 hidden_dims: List[int] = [256, 256],
                 num_tasks: int = 12, dropout: float = 0.3):
        """
        Initialize multimodal model.

        Args:
            gin_dim: GIN embedding dimension
            bert_dim: ChemBERTa embedding dimension
            hidden_dims: List of hidden layer dimensions
            num_tasks: Number of output tasks
            dropout: Dropout rate
        """
        super().__init__()

        self.gin_dim = gin_dim
        self.bert_dim = bert_dim
        self.fused_dim = gin_dim + bert_dim
        self.num_tasks = num_tasks

        # Build MLP layers
        layers = []
        input_dim = self.fused_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, num_tasks))

        self.mlp = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Concatenated embeddings (batch_size, fused_dim)

        Returns:
            Predictions (batch_size, num_tasks)
        """
        return torch.sigmoid(self.mlp(x))

    def forward_separate(self, gin_emb: torch.Tensor,
                         bert_emb: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with separate embeddings.

        Args:
            gin_emb: GIN embeddings (batch_size, gin_dim)
            bert_emb: ChemBERTa embeddings (batch_size, bert_dim)

        Returns:
            Predictions (batch_size, num_tasks)
        """
        x = torch.cat([bert_emb, gin_emb], dim=1)
        return self.forward(x)


class MultimodalTrainer:
    """
    Trainer for multimodal model.
    """

    def __init__(self, model: MultimodalDNN, device: str = "cuda",
                 lr: float = 1e-3, weight_decay: float = 1e-4):
        """
        Initialize trainer.

        Args:
            model: Multimodal model
            device: Device to use
            lr: Learning rate
            weight_decay: Weight decay
        """
        self.model = model.to(device)
        self.device = device
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=5, factor=0.5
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

    def train_epoch(self, dataloader: DataLoader) -> float:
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

        for x, y in dataloader:
            x, y = x.to(self.device), y.to(self.device)

            self.optimizer.zero_grad()
            pred = self.model(x)
            loss = self.masked_bce_loss(pred, y)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches if num_batches > 0 else 0

    def evaluate(self, dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Evaluate model.

        Args:
            dataloader: Evaluation DataLoader

        Returns:
            Tuple of (predictions, labels, loss)
        """
        self.model.eval()
        all_preds = []
        all_labels = []
        total_loss = 0
        num_batches = 0

        with torch.no_grad():
            for x, y in dataloader:
                x, y = x.to(self.device), y.to(self.device)
                pred = self.model(x)

                total_loss += self.masked_bce_loss(pred, y).item()
                num_batches += 1

                all_preds.append(pred.cpu().numpy())
                all_labels.append(y.cpu().numpy())

        preds = np.vstack(all_preds)
        labels = np.vstack(all_labels)
        avg_loss = total_loss / num_batches if num_batches > 0 else 0

        return preds, labels, avg_loss

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None,
            epochs: int = 100, patience: int = 15, verbose: bool = True) -> dict:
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
        best_model_state = None
        patience_counter = 0

        for epoch in range(epochs):
            train_loss = self.train_epoch(train_loader)
            history["train_loss"].append(train_loss)

            if val_loader is not None:
                _, _, val_loss = self.evaluate(val_loader)
                history["val_loss"].append(val_loss)

                # Learning rate scheduling
                self.scheduler.step(val_loss)

                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = self.model.state_dict().copy()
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

        # Restore best model
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)

        return history

    def predict(self, dataloader: DataLoader) -> np.ndarray:
        """
        Get predictions.

        Args:
            dataloader: DataLoader

        Returns:
            Predictions array
        """
        preds, _, _ = self.evaluate(dataloader)
        return preds


def create_multimodal_model(config) -> MultimodalDNN:
    """
    Create multimodal model from config.

    Args:
        config: Configuration object

    Returns:
        MultimodalDNN model
    """
    return MultimodalDNN(
        gin_dim=config.multimodal.gin_dim,
        bert_dim=config.multimodal.bert_dim,
        hidden_dims=config.multimodal.hidden_dims,
        num_tasks=config.multimodal.num_tasks,
        dropout=config.multimodal.dropout
    )
