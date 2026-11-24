"""Owned molecular graph features; structures are supplied candidate inputs.

Canonical atom order fixes floating-point neighbor accumulation order. No graph
is truncated, and uncommon valid atoms/bonds map to explicit bounded categories.
"""
import numpy as np
from rdkit import Chem,RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
ATOM_SIZES=(119,9,9,9,9,2,2,4,256,5)
BOND_SIZES=(6,2,2,8)
BOND_TYPES={'SINGLE':1,'DOUBLE':2,'TRIPLE':3,'AROMATIC':4,'DATIVE':5}

def molecule_graph(smiles):
    original=Chem.MolFromSmiles(smiles)
    if original is None or original.GetNumAtoms()==0:
        return np.zeros((0,10),np.uint8),np.zeros((0,0),np.int32),np.zeros((0,0,4),np.uint8),0.,False
    canonical=Chem.MolToSmiles(original,canonical=True,isomericSmiles=True)
    mol=Chem.MolFromSmiles(canonical)
    if mol is None:raise ValueError('Canonical molecular graph failed to parse')
    Chem.AssignStereochemistry(mol,cleanIt=True,force=True)
    atoms=list(mol.GetAtoms());n=len(atoms);degree=max((a.GetDegree() for a in atoms),default=0);features=np.zeros((n,10),np.uint8);neighbors=np.full((n,degree),-1,np.int32);bonds=np.zeros((n,degree,4),np.uint8)
    for i,a in enumerate(atoms):
        number=a.GetAtomicNum();isotope=a.GetIsotope();cip=a.GetProp('_CIPCode') if a.HasProp('_CIPCode') else '';chirality={'':0,'R':1,'S':2}.get(cip,3)
        features[i]=[number if 0<=number<119 else 0,min(8,max(0,a.GetFormalCharge()+4)),min(8,a.GetTotalNumHs(includeNeighbors=True)),min(8,a.GetDegree()),min(8,int(a.GetHybridization())),int(a.GetIsAromatic()),int(a.IsInRing()),chirality,isotope if 0<=isotope<256 else 0,min(4,a.GetNumRadicalElectrons())]
        for column,j in enumerate(sorted(v.GetIdx() for v in a.GetNeighbors())):
            b=mol.GetBondBetweenAtoms(i,j);neighbors[i,column]=j;bonds[i,column]=[BOND_TYPES.get(str(b.GetBondType()),0),int(b.GetIsConjugated()),int(b.IsInRing()),min(7,int(b.GetStereo()))]
    assert all(int(features[:,j].max())<size for j,size in enumerate(ATOM_SIZES))
    assert all(bonds.size==0 or int(bonds[:,:,j].max())<size for j,size in enumerate(BOND_SIZES))
    return features,neighbors,bonds,float(rdMolDescriptors.CalcExactMolWt(mol)),True

def collate_graphs(graphs):
    """Independent dense batch for runtime and preflight, with no truncation."""
    n=max((len(v[0]) for v in graphs),default=0);d=max((v[1].shape[1] for v in graphs),default=0);n=max(n,1);d=max(d,1);features=np.zeros((len(graphs),n,10),np.uint8);neighbors=np.zeros((len(graphs),n,d),np.int64);bonds=np.zeros((len(graphs),n,d,4),np.uint8);node_mask=np.zeros((len(graphs),n),bool);edge_mask=np.zeros((len(graphs),n,d),bool)
    for i,(x,j,e,_,valid) in enumerate(graphs):
        length=len(x);degree=j.shape[1];features[i,:length]=x;node_mask[i,:length]=valid
        if degree:neighbors[i,:length,:degree]=np.maximum(j,0);bonds[i,:length,:degree]=e;edge_mask[i,:length,:degree]=j>=0
    return dict(atoms=features,neighbors=neighbors,bonds=bonds,node_mask=node_mask,edge_mask=edge_mask)
