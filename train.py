"""
Training script for Multimodal Toxicity Prediction.

Usage:
    python train.py --data_path data/tox21.csv --output_dir checkpoints
    python train.py --data_path data/tox21.csv --cv  # With cross-validation
"""

import os
import argparse
import json
import numpy as np
import torch
from datetime import datetime

from config import get_config, Config
from data import Tox21Dataset, create_graph_dataloader, create_multimodal_dataloader
from models import (
    GINModel, GINTrainer, extract_gin_embeddings,
    ChemBERTaEmbedder, MultimodalDNN, MultimodalTrainer
)
from utils import compute_multitask_metrics, print_metrics_table


def set_seed(seed: int = 42):
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def train_gin_model(config: Config, train_loader, val_loader=None):
    """Train GIN model."""
    print("\n" + "=" * 60)
    print("Training GIN Model")
    print("=" * 60)

    model = GINModel(
        input_dim=config.gin.input_dim,
        hidden_dim=config.gin.hidden_dim,
        num_layers=config.gin.num_layers,
        dropout=config.gin.dropout,
        num_tasks=len(config.data.targets)
    )

    trainer = GINTrainer(
        model=model,
        device=config.training.device,
        lr=config.training.gin_lr,
        weight_decay=config.training.gin_weight_decay
    )

    history = trainer.fit(
        train_loader,
        val_loader,
        epochs=config.training.gin_epochs,
        patience=config.training.patience,
        verbose=True
    )

    return model, trainer, history


def extract_embeddings(config: Config, gin_model: GINModel,
                       chemberta: ChemBERTaEmbedder,
                       smiles_list: list, train_loader, test_loader,
                       train_idx: np.ndarray, test_idx: np.ndarray):
    """Extract GIN and ChemBERTa embeddings."""
    print("\n" + "=" * 60)
    print("Extracting Embeddings")
    print("=" * 60)

    # Extract ChemBERTa embeddings for all molecules
    print("Extracting ChemBERTa embeddings...")
    all_bert_embeddings = chemberta.embed_all(
        smiles_list,
        batch_size=config.chemberta.batch_size
    )

    # Extract GIN embeddings
    print("Extracting GIN embeddings...")
    gin_train_emb = extract_gin_embeddings(gin_model, train_loader, config.training.device)
    gin_test_emb = extract_gin_embeddings(gin_model, test_loader, config.training.device)

    # Get corresponding BERT embeddings
    bert_train_emb = all_bert_embeddings[train_idx]
    bert_test_emb = all_bert_embeddings[test_idx]

    print(f"GIN Train embeddings: {gin_train_emb.shape}")
    print(f"GIN Test embeddings: {gin_test_emb.shape}")
    print(f"BERT Train embeddings: {bert_train_emb.shape}")
    print(f"BERT Test embeddings: {bert_test_emb.shape}")

    return gin_train_emb, gin_test_emb, bert_train_emb, bert_test_emb


def train_multimodal_model(config: Config, gin_train_emb: np.ndarray,
                           bert_train_emb: np.ndarray, train_labels: np.ndarray,
                           gin_val_emb: np.ndarray = None, bert_val_emb: np.ndarray = None,
                           val_labels: np.ndarray = None):
    """Train multimodal model."""
    print("\n" + "=" * 60)
    print("Training Multimodal Model")
    print("=" * 60)

    # Create dataloaders
    train_loader = create_multimodal_dataloader(
        gin_train_emb, bert_train_emb, train_labels,
        batch_size=config.training.dnn_batch_size,
        shuffle=True
    )

    val_loader = None
    if gin_val_emb is not None:
        val_loader = create_multimodal_dataloader(
            gin_val_emb, bert_val_emb, val_labels,
            batch_size=config.training.dnn_batch_size,
            shuffle=False
        )

    # Create model
    model = MultimodalDNN(
        gin_dim=config.multimodal.gin_dim,
        bert_dim=config.multimodal.bert_dim,
        hidden_dims=config.multimodal.hidden_dims,
        num_tasks=config.multimodal.num_tasks,
        dropout=config.multimodal.dropout
    )

    trainer = MultimodalTrainer(
        model=model,
        device=config.training.device,
        lr=config.training.dnn_lr,
        weight_decay=config.training.dnn_weight_decay
    )

    history = trainer.fit(
        train_loader,
        val_loader,
        epochs=config.training.dnn_epochs,
        patience=config.training.patience,
        verbose=True
    )

    return model, trainer, history


def evaluate_model(trainer: MultimodalTrainer, gin_emb: np.ndarray,
                   bert_emb: np.ndarray, labels: np.ndarray,
                   task_names: list, config: Config):
    """Evaluate model and print metrics."""
    # Create dataloader
    test_loader = create_multimodal_dataloader(
        gin_emb, bert_emb, labels,
        batch_size=config.training.dnn_batch_size,
        shuffle=False
    )

    # Get predictions
    preds = trainer.predict(test_loader)

    # Compute metrics
    per_task_metrics, macro_metrics = compute_multitask_metrics(
        labels, preds, task_names
    )

    # Print results
    print_metrics_table(per_task_metrics, macro_metrics, task_names)

    return preds, per_task_metrics, macro_metrics


def train_with_cv(config: Config, dataset: Tox21Dataset, chemberta: ChemBERTaEmbedder,
                  output_dir: str):
    """Train with cross-validation."""
    print("\n" + "=" * 60)
    print(f"Training with {config.training.n_folds}-fold Cross-Validation")
    print("=" * 60)

    splits = dataset.get_kfold_splits(config.training.n_folds, stratify_task="NR-AR")
    all_fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(splits):
        print(f"\n{'=' * 60}")
        print(f"Fold {fold + 1}/{config.training.n_folds}")
        print(f"{'=' * 60}")

        # Create dataloaders
        train_loader = create_graph_dataloader(
            dataset.smiles, dataset.labels, train_idx,
            batch_size=config.training.gin_batch_size, shuffle=True
        )
        val_loader = create_graph_dataloader(
            dataset.smiles, dataset.labels, val_idx,
            batch_size=config.training.gin_batch_size, shuffle=False
        )

        # Train GIN
        gin_model, gin_trainer, _ = train_gin_model(config, train_loader, val_loader)

        # Extract embeddings
        gin_train_emb, gin_val_emb, bert_train_emb, bert_val_emb = extract_embeddings(
            config, gin_model, chemberta, dataset.smiles,
            train_loader, val_loader, train_idx, val_idx
        )

        # Train multimodal
        mm_model, mm_trainer, _ = train_multimodal_model(
            config, gin_train_emb, bert_train_emb, dataset.labels[train_idx],
            gin_val_emb, bert_val_emb, dataset.labels[val_idx]
        )

        # Evaluate
        _, per_task, macro = evaluate_model(
            mm_trainer, gin_val_emb, bert_val_emb, dataset.labels[val_idx],
            config.data.targets, config
        )

        all_fold_metrics.append(macro)

        # Save fold model
        fold_dir = os.path.join(output_dir, f"fold_{fold + 1}")
        os.makedirs(fold_dir, exist_ok=True)
        torch.save(gin_model.state_dict(), os.path.join(fold_dir, "gin_model.pt"))
        torch.save(mm_model.state_dict(), os.path.join(fold_dir, "multimodal_model.pt"))

    # Aggregate results
    print("\n" + "=" * 60)
    print("Cross-Validation Results Summary")
    print("=" * 60)

    cv_results = {}
    for metric in all_fold_metrics[0].keys():
        values = [m[metric] for m in all_fold_metrics]
        mean_val = np.nanmean(values)
        std_val = np.nanstd(values)
        cv_results[metric] = {"mean": mean_val, "std": std_val}
        print(f"{metric}: {mean_val:.4f} ± {std_val:.4f}")

    # Save CV results
    with open(os.path.join(output_dir, "cv_results.json"), "w") as f:
        json.dump(cv_results, f, indent=2)

    return cv_results


def train_single_split(config: Config, dataset: Tox21Dataset, chemberta: ChemBERTaEmbedder,
                       output_dir: str):
    """Train with single train/test split."""
    print("\n" + "=" * 60)
    print("Training with Single Split")
    print("=" * 60)

    # Split data
    train_idx, test_idx = dataset.get_train_test_split(
        test_ratio=config.data.test_ratio,
        stratify_task="NR-AR"
    )

    # Create dataloaders
    train_loader = create_graph_dataloader(
        dataset.smiles, dataset.labels, train_idx,
        batch_size=config.training.gin_batch_size, shuffle=True
    )
    test_loader = create_graph_dataloader(
        dataset.smiles, dataset.labels, test_idx,
        batch_size=config.training.gin_batch_size, shuffle=False
    )

    # Train GIN
    gin_model, gin_trainer, gin_history = train_gin_model(config, train_loader)

    # Extract embeddings
    gin_train_emb, gin_test_emb, bert_train_emb, bert_test_emb = extract_embeddings(
        config, gin_model, chemberta, dataset.smiles,
        train_loader, test_loader, train_idx, test_idx
    )

    # Train multimodal
    mm_model, mm_trainer, mm_history = train_multimodal_model(
        config, gin_train_emb, bert_train_emb, dataset.labels[train_idx]
    )

    # Evaluate
    print("\n" + "=" * 60)
    print("Test Set Evaluation")
    print("=" * 60)

    preds, per_task_metrics, macro_metrics = evaluate_model(
        mm_trainer, gin_test_emb, bert_test_emb, dataset.labels[test_idx],
        config.data.targets, config
    )

    # Save models
    torch.save(gin_model.state_dict(), os.path.join(output_dir, "gin_model.pt"))
    torch.save(mm_model.state_dict(), os.path.join(output_dir, "multimodal_model.pt"))

    # Save results
    results = {
        "per_task_metrics": {k: {mk: float(mv) for mk, mv in v.items()}
                            for k, v in per_task_metrics.items()},
        "macro_metrics": {k: float(v) for k, v in macro_metrics.items()}
    }

    with open(os.path.join(output_dir, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    return gin_model, mm_model, results


def main():
    parser = argparse.ArgumentParser(description="Train Multimodal Toxicity Prediction Model")
    parser.add_argument("--data_path", type=str, default="data/tox21.csv",
                        help="Path to Tox21 dataset")
    parser.add_argument("--output_dir", type=str, default="checkpoints",
                        help="Output directory for models and results")
    parser.add_argument("--cv", action="store_true",
                        help="Use cross-validation")
    parser.add_argument("--n_folds", type=int, default=5,
                        help="Number of folds for cross-validation")
    parser.add_argument("--gin_epochs", type=int, default=50,
                        help="Number of epochs for GIN training")
    parser.add_argument("--dnn_epochs", type=int, default=100,
                        help="Number of epochs for multimodal DNN training")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use (cuda or cpu)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)

    # Load config
    config = get_config()
    config.data.data_path = args.data_path
    config.training.device = args.device if torch.cuda.is_available() else "cpu"
    config.training.n_folds = args.n_folds
    config.training.gin_epochs = args.gin_epochs
    config.training.dnn_epochs = args.dnn_epochs

    # Create output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, timestamp)
    os.makedirs(output_dir, exist_ok=True)

    print(f"Output directory: {output_dir}")
    print(f"Device: {config.training.device}")

    # Save config
    with open(os.path.join(output_dir, "config.json"), "w") as f:
        json.dump({
            "data": vars(config.data),
            "gin": vars(config.gin),
            "chemberta": vars(config.chemberta),
            "multimodal": vars(config.multimodal),
            "training": {k: str(v) if not isinstance(v, (int, float, str, bool, list)) else v
                        for k, v in vars(config.training).items()}
        }, f, indent=2)

    # Load dataset
    dataset = Tox21Dataset(
        data_path=config.data.data_path,
        targets=config.data.targets,
        random_seed=config.data.random_seed
    )

    # Print missing rates
    print("\nMissing label rates:")
    for task, rate in dataset.get_missing_rates().items():
        print(f"  {task}: {rate:.2f}%")

    # Initialize ChemBERTa
    chemberta = ChemBERTaEmbedder(
        model_name=config.chemberta.model_name,
        device=config.training.device
    )

    # Train
    if args.cv:
        train_with_cv(config, dataset, chemberta, output_dir)
    else:
        train_single_split(config, dataset, chemberta, output_dir)

    print(f"\nTraining complete! Results saved to {output_dir}")


if __name__ == "__main__":
    main()
