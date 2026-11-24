"""Autoregressive elemental composition probabilities conditioned on a spectrum."""
import torch
from torch import nn

ELEMENTS=[6,1,7,8,16,15,9,17,35,53,5,14,33,34]
CLASSES=257

class CompositionHead(nn.Module):
    def __init__(self,input_width=768,hidden_width=512,dropout=.1,recurrent_width=256,count_embedding_width=128):
        super().__init__()
        self.initial=nn.Sequential(nn.LayerNorm(input_width),nn.Linear(input_width,hidden_width),nn.GELU(),nn.Dropout(dropout),nn.Linear(hidden_width,recurrent_width),nn.Tanh())
        self.count_embedding=nn.Embedding(CLASSES,count_embedding_width)
        self.element_embedding=nn.Parameter(torch.randn(len(ELEMENTS),count_embedding_width)*.02)
        self.recurrent=nn.GRUCell(count_embedding_width,recurrent_width)
        self.outputs=nn.ModuleList([nn.Linear(recurrent_width,CLASSES) for _ in ELEMENTS])

    def forward(self,embedding,counts):
        hidden=self.initial(embedding);logits=[]
        for e,output in enumerate(self.outputs):
            # Predict this element before observing its candidate count.
            logits.append(output(hidden))
            if e+1<len(ELEMENTS):hidden=self.recurrent(self.count_embedding(counts[:,e])+self.element_embedding[e],hidden)
        return torch.stack(logits,dim=1)

    def score(self,embedding,counts):
        batch,candidates,_=counts.shape
        initial=self.initial(embedding)
        hidden=initial[:,None,:].expand(-1,candidates,-1).reshape(batch*candidates,-1)
        counts=counts.reshape(batch*candidates,-1)
        evidence=[]
        for e,output in enumerate(self.outputs):
            log_prob=torch.log_softmax(output(hidden).float(),dim=-1)
            evidence.append(log_prob.gather(1,counts[:,e,None]).squeeze(1).clamp(min=-20.))
            if e+1<len(ELEMENTS):hidden=self.recurrent(self.count_embedding(counts[:,e])+self.element_embedding[e],hidden)
        return torch.stack(evidence,dim=-1).mean(-1).reshape(batch,candidates)


def candidate_chemistry(smiles):
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdMolDescriptors
    from features import MORGAN,RDK,FP_SIZE
    mol=Chem.MolFromSmiles(smiles)
    if mol is None:return np.zeros(FP_SIZE//8,np.uint8),0.,np.zeros(len(ELEMENTS),np.int64),False
    fp=np.concatenate([MORGAN.GetFingerprintAsNumPy(mol),RDK.GetFingerprintAsNumPy(mol)])
    counts=np.zeros(119,np.int64)
    for atom in mol.GetAtoms():
        counts[atom.GetAtomicNum()]+=1;counts[1]+=atom.GetTotalNumHs()
    return np.packbits(fp),float(rdMolDescriptors.CalcExactMolWt(mol)),np.minimum(counts[ELEMENTS],CLASSES-1),True
