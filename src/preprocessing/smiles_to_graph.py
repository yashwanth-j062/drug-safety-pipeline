"""
src/preprocessing/smiles_to_graph.py
=====================================
Step 1: Data Preparation & Multimodal Representation
Converts SMILES strings into:
  - View A: 1D SMILES tokens
  - View B: 2D Molecular Graph (atoms + bonds)
  - View C: 3D Euclidean Distance Matrix
"""

import numpy as np
import pandas as pd
from pathlib import Path

# RDKit imports
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
    from rdkit.Chem.rdchem import BondType
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    print("[WARNING] RDKit not installed. Run: pip install rdkit-pypi")

# PyTorch Geometric imports
try:
    import torch
    from torch_geometric.data import Data
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("[WARNING] PyTorch/PyG not installed. Run: pip install torch torch-geometric")


# ─────────────────────────────────────────────
# ATOM FEATURE EXTRACTION
# ─────────────────────────────────────────────

ATOM_FEATURES = {
    'atomic_num': list(range(1, 119)),   # H to Og
    'degree': [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
    'formal_charge': [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5],
    'num_hs': [0, 1, 2, 3, 4, 5, 6, 7, 8],
    'num_radical_electrons': [0, 1, 2, 3, 4],
    'hybridization': [
        Chem.rdchem.HybridizationType.SP,
        Chem.rdchem.HybridizationType.SP2,
        Chem.rdchem.HybridizationType.SP3,
        Chem.rdchem.HybridizationType.SP3D,
        Chem.rdchem.HybridizationType.SP3D2,
    ] if RDKIT_AVAILABLE else [],
}

BOND_FEATURES = {
    'bond_type': [
        BondType.SINGLE,
        BondType.DOUBLE,
        BondType.TRIPLE,
        BondType.AROMATIC,
    ] if RDKIT_AVAILABLE else [],
    'is_conjugated': [False, True],
    'is_in_ring': [False, True],
    'stereo': [
        Chem.rdchem.BondStereo.STEREONONE,
        Chem.rdchem.BondStereo.STEREOANY,
        Chem.rdchem.BondStereo.STEREOZ,
        Chem.rdchem.BondStereo.STEREOE,
    ] if RDKIT_AVAILABLE else [],
}


def one_hot_encode(value, choices, include_unknown=True):
    """One-hot encode a value given a list of choices."""
    encoding = [0] * (len(choices) + (1 if include_unknown else 0))
    if value in choices:
        encoding[choices.index(value)] = 1
    elif include_unknown:
        encoding[-1] = 1  # Unknown category
    return encoding


def get_atom_features(atom):
    """Extract feature vector for a single atom."""
    features = []
    features += one_hot_encode(atom.GetAtomicNum(), ATOM_FEATURES['atomic_num'])
    features += one_hot_encode(atom.GetDegree(), ATOM_FEATURES['degree'])
    features += one_hot_encode(atom.GetFormalCharge(), ATOM_FEATURES['formal_charge'])
    features += one_hot_encode(atom.GetTotalNumHs(), ATOM_FEATURES['num_hs'])
    features += one_hot_encode(atom.GetNumRadicalElectrons(), ATOM_FEATURES['num_radical_electrons'])
    features += one_hot_encode(atom.GetHybridization(), ATOM_FEATURES['hybridization'])
    features += [1 if atom.GetIsAromatic() else 0]
    features += [1 if atom.IsInRing() else 0]
    return features


def get_bond_features(bond):
    """Extract feature vector for a single bond."""
    features = []
    features += one_hot_encode(bond.GetBondType(), BOND_FEATURES['bond_type'])
    features += one_hot_encode(bond.GetIsConjugated(), BOND_FEATURES['is_conjugated'])
    features += one_hot_encode(bond.IsInRing(), BOND_FEATURES['is_in_ring'])
    features += one_hot_encode(bond.GetStereo(), BOND_FEATURES['stereo'])
    return features


# ─────────────────────────────────────────────
# VIEW A: 1D SMILES TOKENIZER
# ─────────────────────────────────────────────

def canonicalize_smiles(smiles: str) -> str:
    """Convert SMILES to canonical form using RDKit."""
    if not RDKIT_AVAILABLE:
        return smiles
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")
    return Chem.MolToSmiles(mol)


def smiles_to_tokens(smiles: str) -> list:
    """
    Tokenize SMILES string character by character.
    Returns list of tokens for Transformer input.
    """
    import re
    # Regex pattern for SMILES tokens
    pattern = r"(\[[^\]]+\]|Br|Cl|[BCNOPSFIbcnops]|[^a-zA-Z])"
    tokens = re.findall(pattern, smiles)
    return tokens


# ─────────────────────────────────────────────
# VIEW B: 2D MOLECULAR GRAPH
# ─────────────────────────────────────────────

def smiles_to_graph(smiles: str):
    """
    Convert SMILES to PyTorch Geometric Data object.
    Returns graph with atom features (x) and edge features (edge_attr).
    """
    if not RDKIT_AVAILABLE or not TORCH_AVAILABLE:
        print("[ERROR] RDKit and PyTorch required for graph conversion.")
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    # Node features (atoms)
    atom_features_list = []
    for atom in mol.GetAtoms():
        atom_features_list.append(get_atom_features(atom))
    x = torch.tensor(atom_features_list, dtype=torch.float)

    # Edge indices and features (bonds) — bidirectional
    edge_indices = []
    edge_features = []
    for bond in mol.GetBonds():
        i = bond.GetBeginAtomIdx()
        j = bond.GetEndAtomIdx()
        bond_feat = get_bond_features(bond)

        edge_indices += [[i, j], [j, i]]  # Bidirectional
        edge_features += [bond_feat, bond_feat]

    if len(edge_indices) == 0:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, len(get_bond_features(
            mol.GetBondWithIdx(0))) if mol.GetNumBonds() > 0 else 10), dtype=torch.float)
    else:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles)


# ─────────────────────────────────────────────
# VIEW C: 3D EUCLIDEAN DISTANCE MATRIX
# ─────────────────────────────────────────────

def smiles_to_3d_distance_matrix(smiles: str, num_confs: int = 10) -> np.ndarray:
    """
    Generate 3D coordinates via MMFF force field and return Euclidean Distance Matrix.
    
    Based on: TheProperty paper approach — 3D shape determines how a drug
    'fits' into a liver enzyme (Lock and Key model).
    """
    if not RDKIT_AVAILABLE:
        print("[ERROR] RDKit required for 3D generation.")
        return None

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    mol = Chem.AddHs(mol)  # Add hydrogens for 3D

    # Generate 3D conformers
    params = AllChem.EmbedParameters()
    params.randomSeed = 42
    AllChem.EmbedMultipleConfs(mol, numConfs=num_confs, params=params)

    # Optimize with MMFF force field
    AllChem.MMFFOptimizeMoleculeConfs(mol)

    if mol.GetNumConformers() == 0:
        # Fallback: use 2D coordinates
        AllChem.Compute2DCoords(mol)
        mol = Chem.RemoveHs(mol)
        conf = mol.GetConformer()
        positions = conf.GetPositions()
    else:
        mol = Chem.RemoveHs(mol)
        conf = mol.GetConformer(0)  # Best conformer
        positions = conf.GetPositions()

    # Compute Euclidean Distance Matrix
    n_atoms = len(positions)
    dist_matrix = np.zeros((n_atoms, n_atoms))
    for i in range(n_atoms):
        for j in range(n_atoms):
            diff = positions[i] - positions[j]
            dist_matrix[i][j] = np.sqrt(np.sum(diff ** 2))

    return dist_matrix, positions


# ─────────────────────────────────────────────
# MULTI-MODAL DRUG REPRESENTATION
# ─────────────────────────────────────────────

class MultiModalDrugRepresentation:
    """
    Master class that combines all 3 views of a drug molecule:
      - View A: 1D SMILES tokens
      - View B: 2D Molecular Graph
      - View C: 3D Distance Matrix
    """

    def __init__(self, smiles: str):
        self.raw_smiles = smiles
        self.canonical_smiles = canonicalize_smiles(smiles)
        self._graph = None
        self._tokens = None
        self._dist_matrix = None
        self._positions = None

    @property
    def tokens(self):
        """View A: 1D SMILES token sequence."""
        if self._tokens is None:
            self._tokens = smiles_to_tokens(self.canonical_smiles)
        return self._tokens

    @property
    def graph(self):
        """View B: 2D Molecular Graph as PyG Data object."""
        if self._graph is None:
            self._graph = smiles_to_graph(self.canonical_smiles)
        return self._graph

    @property
    def dist_matrix(self):
        """View C: 3D Euclidean Distance Matrix."""
        if self._dist_matrix is None:
            result = smiles_to_3d_distance_matrix(self.canonical_smiles)
            if result:
                self._dist_matrix, self._positions = result
        return self._dist_matrix

    def get_molecular_descriptors(self) -> dict:
        """Compute RDKit molecular descriptors for ADMET prediction."""
        if not RDKIT_AVAILABLE:
            return {}
        mol = Chem.MolFromSmiles(self.canonical_smiles)
        if mol is None:
            return {}
        return {
            'MolWt': Descriptors.MolWt(mol),
            'LogP': Descriptors.MolLogP(mol),
            'NumHDonors': rdMolDescriptors.CalcNumHBD(mol),
            'NumHAcceptors': rdMolDescriptors.CalcNumHBA(mol),
            'TPSA': rdMolDescriptors.CalcTPSA(mol),
            'NumRotatableBonds': rdMolDescriptors.CalcNumRotatableBonds(mol),
            'NumAromaticRings': rdMolDescriptors.CalcNumAromaticRings(mol),
            'NumHeavyAtoms': mol.GetNumHeavyAtoms(),
            'RingCount': rdMolDescriptors.CalcNumRings(mol),
            'FractionCSP3': rdMolDescriptors.CalcFractionCSP3(mol),
        }

    def summary(self):
        """Print a quick summary of all views."""
        print(f"\n{'='*50}")
        print(f"Drug: {self.raw_smiles}")
        print(f"Canonical SMILES: {self.canonical_smiles}")
        print(f"View A (Tokens): {len(self.tokens)} tokens → {self.tokens[:10]}...")
        if RDKIT_AVAILABLE and TORCH_AVAILABLE:
            g = self.graph
            print(f"View B (Graph): {g.num_nodes} atoms, {g.num_edges//2} bonds")
        if RDKIT_AVAILABLE:
            dm = self.dist_matrix
            if dm is not None:
                print(f"View C (3D Matrix): {dm.shape} distance matrix")
        desc = self.get_molecular_descriptors()
        print(f"Descriptors: MolWt={desc.get('MolWt', 'N/A'):.2f}, "
              f"LogP={desc.get('LogP', 'N/A'):.2f}, "
              f"TPSA={desc.get('TPSA', 'N/A'):.2f}")
        print('='*50)


# ─────────────────────────────────────────────
# BATCH PROCESSING
# ─────────────────────────────────────────────

def process_smiles_dataset(smiles_list: list, save_dir: str = "data/processed") -> list:
    """Process a list of SMILES strings and save graphs to disk."""
    save_path = Path(save_dir)
    save_path.mkdir(parents=True, exist_ok=True)

    processed = []
    for i, smiles in enumerate(smiles_list):
        try:
            drug = MultiModalDrugRepresentation(smiles)
            if TORCH_AVAILABLE:
                graph = drug.graph
                torch.save(graph, save_path / f"drug_{i:05d}.pt")
            processed.append(drug)
            if (i + 1) % 100 == 0:
                print(f"[INFO] Processed {i+1}/{len(smiles_list)} molecules...")
        except Exception as e:
            print(f"[WARNING] Skipping SMILES '{smiles}': {e}")

    print(f"[INFO] Done. Saved {len(processed)} molecules to {save_dir}")
    return processed


# ─────────────────────────────────────────────
# QUICK TEST
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # Example: Aspirin and Warfarin (Blood Thinner + Anti-inflammatory)
    test_drugs = {
        "Aspirin":  "CC(=O)Oc1ccccc1C(=O)O",
        "Warfarin": "CC(=O)CC(c1ccccc1)c1c(O)c2ccccc2oc1=O",
        "Omeprazole (Antacid)": "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
    }

    for name, smiles in test_drugs.items():
        print(f"\n[Processing] {name}")
        drug = MultiModalDrugRepresentation(smiles)
        drug.summary()
