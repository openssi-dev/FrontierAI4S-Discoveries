"""Shared, bounded native fusion weight from public spectrum metadata."""
import numpy as np
import torch
from torch import nn

FEATURE_NAMES=['log_neutral_precursor','log_positive_peaks','sqrt_intensity_entropy','precursor_intensity_fraction','mean_relative_fragment_mass','Orbitrap','QTOF','unknown_instrument']

def spectrum_covariates(row):
    mass=np.asarray(row['mzs'],dtype=np.float64); intensity=np.asarray(row['intensities'],dtype=np.float64)
    precursor=float(row['precursor_mz']); keep=(mass<=precursor+1)&(intensity>0)
    mass,intensity=mass[keep],intensity[keep]; count=len(intensity)
    if count:
        intensity=np.sqrt(intensity/intensity.max()); order=np.argsort(intensity)[::-1][:50]
        mass,intensity=mass[order],intensity[order]; probability=intensity/intensity.sum()
        entropy=float(-(probability*np.log(probability+1e-30)).sum())
        precursor_fraction=float(probability[np.abs(mass-precursor)<=.01].sum())
        mean_mass=float((probability*mass/precursor).sum())
    else:entropy=precursor_fraction=mean_mass=0.
    instrument=row['instrument_type'];neutral=max(0.,precursor-(22.989218 if row['adduct']=='[M+Na]+' else 1.007276))
    return np.array([np.log1p(neutral),np.log1p(count),entropy,precursor_fraction,mean_mass,instrument=='Orbitrap',instrument=='QTOF',instrument not in ['Orbitrap','QTOF']],dtype=np.float32)

class FusionGate(nn.Module):
    def __init__(self,mean,scale,constant=False):
        super().__init__();self.constant=constant
        self.register_buffer('mean',torch.as_tensor(mean).float());self.register_buffer('scale',torch.as_tensor(scale).float())
        self.linear=nn.Linear(1 if constant else len(mean),1)
        nn.init.zeros_(self.linear.weight);nn.init.zeros_(self.linear.bias)
    def forward(self,features):
        value=torch.zeros((len(features),1),device=features.device) if self.constant else ((features-self.mean)/self.scale).clamp(-5,5)
        return .25+.5*self.linear(value).squeeze(-1).sigmoid()

def applies(row):
    return row['adduct']=='[M+H]+' and row['collision_energy'] is None
