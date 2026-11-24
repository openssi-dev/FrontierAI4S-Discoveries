"""Neutral compatibility for structures unsupported by the supplied fragment engine."""
import time
from rdkit import Chem
from ms_pred.common import chem_utils
from ms_pred.magma.fragmentation import TYPEW,MAX_ATOM_BONDS
from graph_fragment_features import generate as original_generate,encode
def generate(smiles):
 start=time.monotonic();mol=Chem.MolFromSmiles(smiles)
 def unavailable(reason):return None,dict(seconds=time.monotonic()-start,available=False,reason=reason)
 if mol is None:return unavailable('invalid_smiles')
 if not 3<=mol.GetNumHeavyAtoms()<=90:return unavailable('heavy_atom_range')
 if any(a.GetSymbol() not in chem_utils.ELEMENT_TO_MASS or a.GetSymbol() not in chem_utils.element_to_ind for a in mol.GetAtoms()):return unavailable('unsupported_element')
 if any(a.GetDegree()>MAX_ATOM_BONDS for a in mol.GetAtoms()):return unavailable('unsupported_atom_degree')
 if any(b.GetBondType() not in TYPEW for b in mol.GetBonds()):return unavailable('unsupported_bond_type')
 try:return original_generate(smiles)
 except (KeyError,ValueError,RuntimeError,IndexError) as error:return unavailable('fragment_engine_'+type(error).__name__)
