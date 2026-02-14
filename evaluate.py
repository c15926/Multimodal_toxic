"""
Evaluation script for Multimodal Toxicity Prediction.

Usage:
    python evaluate.py --model_dir checkpoints/20241214_120000 --data_path data/tox21.csv
"""

import os
import argparse
import json
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import get_config
from data import Tox21Dataset, create_graph_dataloader, create_multimodal_dataloader
from models import GINModel, extract_gin_embeddings, ChemBERTaEmbedder, MultimodalDNN
from utils import compute_multitask_metrics, print_metrics_table


def load_models(model_dir: str, config):
    """Load trained models from directory."""
    # Load GIN model
    gin_model = GINModel(
        input_dim=config.gin.input_dim,
        hidden_dim=config.gin.hidden_dim,
        num_layers=config.gin.num_layers,
        dropout=config.gin.dropout,
        num_tasks=len(config.data.targets)
    )
    gin_path = os.path.join(model_dir, "gin_model.pt")
    gin_model.load_state_dict(torch.load(gin_path, map_location=config.training.device))
    gin_model = gin_model.to(config.training.device)
    gin_model.eval()

    # Load Multimodal model
    mm_model = MultimodalDNN(
        gin_dim=config.multimodal.gin_dim,
        bert_dim=config.multimodal.bert_dim,
        hidden_dims=config.multimodal.hidden_dims,
        num_tasks=config.multimodal.num_tasks,
        dropout=config.multimodal.dropout
    )
    mm_path = os.path.join(model_dir, "multimodal_model.pt")
    mm_model.load_state_dict(torch.load(mm_path, map_location=config.training.device))
    mm_model = mm_model.to(config.training.device)
    mm_model.eval()

    return gin_model, mm_model


def predict(gin_model, mm_model, chemberta, smiles_list, labels,
            indices, config):
    """Make predictions on data."""
    device = config.training.device

    # Create graph dataloader
    graph_loader = create_graph_dataloader(
        smiles_list, labels, indices,
        batch_size=config.training.gin_batch_size,
        shuffle=False
    )

    # Extract embeddings
    gin_emb = extract_gin_embeddings(gin_model, graph_loader, device)
    bert_emb = chemberta.embed_all(
        [smiles_list[i] for i in indices],
        batch_size=config.chemberta.batch_size
    )

    # Create multimodal dataloader
    mm_loader = create_multimodal_dataloader(
        gin_emb, bert_emb, labels[indices],
        batch_size=config.training.dnn_batch_size,
        shuffle=False
    )

    # Predict
    all_preds = []
    mm_model.eval()
    with torch.no_grad():
        for x, _ in mm_loader:
            x = x.to(device)
            pred = mm_model(x)
            all_preds.append(pred.cpu().numpy())

    return np.vstack(all_preds)


def evaluate_on_test_set(model_dir: str, data_path: str, device: str = "cuda"):
    """Evaluate model on test set."""
    # Load config
    config = get_config()
    config.training.device = device if torch.cuda.is_available() else "cpu"

    # Try to load saved config
    config_path = os.path.join(model_dir, "config.json")
    if os.path.exists(config_path):
        with open(config_path, "r") as f:
            saved_config = json.load(f)
        print("Loaded saved config")

    # Load dataset
    dataset = Tox21Dataset(
        data_path=data_path,
        targets=config.data.targets,
        random_seed=config.data.random_seed
    )

    # Split data (same split as training)
    train_idx, test_idx = dataset.get_train_test_split(
        test_ratio=config.data.test_ratio,
        stratify_task="NR-AR"
    )

    print(f"Test set size: {len(test_idx)}")

    # Load models
    print("Loading models...")
    gin_model, mm_model = load_models(model_dir, config)

    # Load ChemBERTa
    chemberta = ChemBERTaEmbedder(
        model_name=config.chemberta.model_name,
        device=config.training.device
    )

    # Make predictions
    print("Making predictions...")
    preds = predict(
        gin_model, mm_model, chemberta,
        dataset.smiles, dataset.labels, test_idx, config
    )

    # Compute metrics
    per_task_metrics, macro_metrics = compute_multitask_metrics(
        dataset.labels[test_idx], preds, config.data.targets
    )

    # Print results
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    print_metrics_table(per_task_metrics, macro_metrics, config.data.targets)

    return preds, per_task_metrics, macro_metrics


def evaluate_single_molecule(model_dir: str, smiles: str, device: str = "cuda"):
    """Evaluate a single molecule."""
    config = get_config()
    config.training.device = device if torch.cuda.is_available() else "cpu"

    # Load models
    gin_model, mm_model = load_models(model_dir, config)
    chemberta = ChemBERTaEmbedder(
        model_name=config.chemberta.model_name,
        device=config.training.device
    )

    # Create dummy labels
    dummy_labels = np.zeros((1, len(config.data.targets)))

    # Predict
    preds = predict(
        gin_model, mm_model, chemberta,
        [smiles], dummy_labels, np.array([0]), config
    )

    # Print results
    print("\n" + "=" * 60)
    print(f"Predictions for: {smiles}")
    print("=" * 60)
    for i, task in enumerate(config.data.targets):
        print(f"{task}: {preds[0, i]:.4f}")

    return preds[0]


def main():
    parser = argparse.ArgumentParser(description="Evaluate Multimodal Toxicity Prediction Model")
    parser.add_argument("--model_dir", type=str, required=True,
                        help="Directory containing trained models")
    parser.add_argument("--data_path", type=str, default="data/tox21.csv",
                        help="Path to Tox21 dataset")
    parser.add_argument("--smiles", type=str, default=None,
                        help="Single SMILES string to evaluate")
    parser.add_argument("--device", type=str, default="cuda",
                        help="Device to use")
    parser.add_argument("--output", type=str, default=None,
                        help="Output file for results (JSON)")
    args = parser.parse_args()

    if args.smiles:
        # Evaluate single molecule
        preds = evaluate_single_molecule(args.model_dir, args.smiles, args.device)
    else:
        # Evaluate on test set
        preds, per_task, macro = evaluate_on_test_set(
            args.model_dir, args.data_path, args.device
        )

        # Save results if requested
        if args.output:
            results = {
                "per_task_metrics": {k: {mk: float(mv) for mk, mv in v.items()}
                                    for k, v in per_task.items()},
                "macro_metrics": {k: float(v) for k, v in macro.items()}
            }
            with open(args.output, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\nResults saved to {args.output}")


if __name__ == "__main__":
    main()
