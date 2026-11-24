"""Bounded native weight with one shared candidate aromaticity coefficient."""
import torch
from torch import nn
from rdkit import Chem
from fusion_gate_model import FusionGate, spectrum_covariates, FEATURE_NAMES, applies

CANDIDATE_FEATURE = '2*fraction_aromatic_heavy_atoms-1'

def aromatic_fraction(smiles):
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None or molecule.GetNumHeavyAtoms() == 0:
        return 0.
    return sum(atom.GetIsAromatic() and atom.GetAtomicNum() > 1 for atom in molecule.GetAtoms()) / molecule.GetNumHeavyAtoms()

class CandidateFusionGate(FusionGate):
    def __init__(self, mean, scale):
        super().__init__(mean, scale, constant=False)
        # No additional RNG draws: same base initialization and batch sampling.
        self.candidate_coefficient = nn.Parameter(torch.zeros(()))

    def forward(self, features, aromatic):
        standardized = ((features - self.mean) / self.scale).clamp(-5, 5)
        logits = self.linear(standardized).squeeze(-1)
        logits = logits[:, None] + self.candidate_coefficient * (2 * aromatic - 1)
        return .25 + .5 * logits.sigmoid()
