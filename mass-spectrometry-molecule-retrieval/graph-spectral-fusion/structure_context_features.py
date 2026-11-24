"""Eight deterministic candidate descriptors; no learned external assets or labels."""
import math
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
FEATURE_NAMES=['structure_log_heavy_atoms_over5','structure_aromatic_atom_fraction',
 'structure_ring_atom_fraction','structure_heteroatom_fraction',
 'structure_rotatable_bonds_per_heavy_atom','structure_h_donors_per_heavy_atom',
 'structure_h_acceptors_per_heavy_atom','structure_sp3_carbon_fraction']
def structure_context(smiles):
    mol=Chem.MolFromSmiles(smiles)
    if mol is None: return np.zeros(8,dtype=np.float32)
    atoms=[a for a in mol.GetAtoms() if a.GetAtomicNum()>1]; n=max(1,len(atoms))
    return np.array([math.log1p(len(atoms))/5,
      sum(a.GetIsAromatic() for a in atoms)/n,
      sum(a.IsInRing() for a in atoms)/n,
      sum(a.GetAtomicNum()!=6 for a in atoms)/n,
      rdMolDescriptors.CalcNumRotatableBonds(mol)/n,
      rdMolDescriptors.CalcNumHBD(mol)/n,
      rdMolDescriptors.CalcNumHBA(mol)/n,
      rdMolDescriptors.CalcFractionCSP3(mol)],dtype=np.float32)
