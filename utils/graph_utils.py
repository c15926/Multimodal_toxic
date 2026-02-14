"""
Graph conversion utilities for molecular data.
"""

import torch
from torch_geometric.data import Data
from rdkit import Chem
from rdkit.Chem import Draw
from typing import Optional
import os


def smiles_to_graph(smiles: str, save_image: bool = False,
                    save_path: Optional[str] = None,
                    index: Optional[int] = None) -> Optional[Data]:
    """
    Convert SMILES string to PyTorch Geometric Data object.

    Args:
        smiles: SMILES string representation of molecule
        save_image: Whether to save molecule image
        save_path: Directory path to save images
        index: Index for naming saved image

    Returns:
        PyTorch Geometric Data object or None if invalid SMILES
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # Save molecule image if requested
    if save_image and save_path and index is not None:
        os.makedirs(save_path, exist_ok=True)
        img_path = os.path.join(save_path, f"mol_{index}.png")
        Draw.MolToFile(mol, img_path, size=(300, 300))

    # Extract atom features (8-dimensional)
    atom_features = []
    for atom in mol.GetAtoms():
        features = [
            atom.GetAtomicNum(),           # Atomic number
            atom.GetDegree(),              # Degree (number of bonds)
            atom.GetFormalCharge(),        # Formal charge
            int(atom.GetIsAromatic()),     # Is aromatic
            atom.GetTotalNumHs(),          # Number of hydrogens
            int(atom.GetHybridization()),  # Hybridization state
            int(atom.IsInRing()),          # Is in ring
            int(atom.GetChiralTag()),      # Chirality
        ]
        atom_features.append(features)

    x = torch.tensor(atom_features, dtype=torch.float)

    # Extract bond features (4-dimensional)
    edges = []
    edge_features = []

    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()

        bond_feat = [
            bond.GetBondTypeAsDouble(),    # Bond type
            int(bond.GetIsConjugated()),   # Is conjugated
            int(bond.IsInRing()),          # Is in ring
            int(bond.GetStereo())          # Stereo configuration
        ]

        # Add both directions for undirected graph
        edges.append([i, j])
        edges.append([j, i])
        edge_features.append(bond_feat)
        edge_features.append(bond_feat)

    if len(edges) > 0:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)
    else:
        # Handle molecules with single atom (no bonds)
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_attr = torch.empty((0, 4), dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


def validate_smiles(smiles: str) -> bool:
    """
    Validate if SMILES string can be parsed by RDKit.

    Args:
        smiles: SMILES string

    Returns:
        True if valid, False otherwise
    """
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None


def get_atom_feature_names() -> list:
    """Get names of atom features used in graph construction."""
    return [
        "atomic_num",
        "degree",
        "formal_charge",
        "is_aromatic",
        "total_num_hs",
        "hybridization",
        "is_in_ring",
        "chirality"
    ]


def get_bond_feature_names() -> list:
    """Get names of bond features used in graph construction."""
    return [
        "bond_type",
        "is_conjugated",
        "is_in_ring",
        "stereo"
    ]
