# Multimodal Toxicity Prediction

A multimodal deep learning framework for molecular toxicity prediction that combines **Graph Isomorphism Network (GIN)** and **ChemBERTa** embeddings.

## Overview

This project implements the model described in the paper:
> **"Multimodal Toxicity Prediction via Integrated ChemBERTa and GIN Architectures"**

The framework combines:
- **GIN (Graph Isomorphism Network)**: Captures local molecular topology from molecular graphs
- **ChemBERTa**: Captures global semantic context from SMILES sequences

## Architecture

```
                    SMILES Input
                         │
         ┌───────────────┴───────────────┐
         ▼                               ▼
    ┌─────────┐                    ┌───────────┐
    │   GIN   │                    │ ChemBERTa │
    │ (Graph) │                    │  (Text)   │
    └────┬────┘                    └─────┬─────┘
         │ 128-dim                       │ 384-dim
         └───────────────┬───────────────┘
                         ▼
                   ┌───────────┐
                   │  Concat   │
                   │ (512-dim) │
                   └─────┬─────┘
                         ▼
                   ┌───────────┐
                   │    DNN    │
                   └─────┬─────┘
                         ▼
                   ┌───────────┐
                   │ 12 Tasks  │
                   └───────────┘
```

## Project Structure

```
Multi_toxi/
├── config/
│   ├── __init__.py
│   └── config.py           # Configuration settings
├── data/
│   ├── __init__.py
│   └── dataset.py          # Dataset loading and preprocessing
├── models/
│   ├── __init__.py
│   ├── gin.py              # Graph Isomorphism Network
│   ├── chemberta.py        # ChemBERTa embeddings
│   └── multimodal.py       # Multimodal fusion model
├── utils/
│   ├── __init__.py
│   ├── graph_utils.py      # Molecular graph utilities
│   └── metrics.py          # Evaluation metrics
├── train.py                # Training script
├── evaluate.py             # Evaluation script
├── requirements.txt        # Dependencies
└── README.md
```

## Installation

```bash
# Clone or download the project
cd Multi_toxi

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt

# Install PyTorch Geometric (if not installed)
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.0.0+cu118.html
pip install torch-geometric
```

## Dataset

The model is trained on the **Tox21** dataset from MoleculeNet:
- 7,831 molecules
- 12 toxicity endpoints (NR-AR, NR-AhR, SR-MMP, etc.)
- Download: https://moleculenet.org/datasets-1

Place the dataset at `data/tox21.csv`.

## Usage

### Training

```bash
# Basic training (single split)
python train.py --data_path data/tox21.csv --output_dir checkpoints

# Training with 5-fold cross-validation
python train.py --data_path data/tox21.csv --cv --n_folds 5

# Custom training parameters
python train.py \
    --data_path data/tox21.csv \
    --gin_epochs 50 \
    --dnn_epochs 100 \
    --device cuda
```

### Evaluation

```bash
# Evaluate on test set
python evaluate.py --model_dir checkpoints/20241214_120000 --data_path data/tox21.csv

# Evaluate single molecule
python evaluate.py --model_dir checkpoints/20241214_120000 --smiles "CCO"

# Save results to JSON
python evaluate.py --model_dir checkpoints/20241214_120000 --output results.json
```

### Python API

```python
from config import get_config
from data import Tox21Dataset
from models import GINModel, ChemBERTaEmbedder, MultimodalDNN

# Load config
config = get_config()

# Load dataset
dataset = Tox21Dataset("data/tox21.csv", config.data.targets)

# Initialize models
gin_model = GINModel(
    input_dim=8,
    hidden_dim=128,
    num_layers=5,
    num_tasks=12
)

chemberta = ChemBERTaEmbedder(
    model_name="DeepChem/ChemBERTa-77M-MLM"
)

multimodal = MultimodalDNN(
    gin_dim=128,
    bert_dim=384,
    num_tasks=12
)
```

## Results

Performance on Tox21 test set:

| Model | Macro AUC |
|-------|-----------|
| GIN (single) | 0.7652 |
| ChemBERTa-XGBoost | 0.7756 |
| **Multimodal (ours)** | **0.8129** |

Per-task AUC improvements:
- NR-AR: 0.8920 (+0.16% vs GIN)
- NR-AR-LBD: 0.8895 (+5.07% vs GIN)
- SR-MMP: 0.8625 (+0.98% vs ChemBERTa)

## Features

- **Molecular Graph Features (8-dim)**:
  - Atomic number, Degree, Formal charge, Aromaticity
  - Total H count, Hybridization, Ring membership, Chirality

- **Bond Features (4-dim)**:
  - Bond type, Conjugation, Ring membership, Stereo configuration

- **ChemBERTa**:
  - Pretrained on millions of SMILES strings
  - 384-dimensional contextual embeddings

## Configuration

Edit `config/config.py` to modify:
- Model architecture (hidden dims, layers, dropout)
- Training parameters (learning rate, epochs, batch size)
- Data splits and cross-validation settings

## Citation

If you use this code, please cite:

```bibtex
@article{lee2024multimodal,
  title={Multimodal Toxicity Prediction via Integrated ChemBERTa and GIN Architectures},
  author={Lee, Junhyeong and Kwon, Hyun},
  journal={Scientific Reports},
  year={2024}
}
```

## License

This project is for research purposes.

## Acknowledgments

- Korea Military Academy, Hwarang-Dae Research Institute
- MoleculeNet for the Tox21 dataset
- DeepChem for ChemBERTa pretrained models
