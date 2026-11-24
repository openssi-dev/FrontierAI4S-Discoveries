"""Shared small compatibility classifier, fitted only on TRAIN formula pairs."""
import torch
from torch import nn
class CompatibilityModel(nn.Module):
    def __init__(self,features=55,width=32,dropout=.1):
        super().__init__();self.register_buffer('mean',torch.zeros(features));self.register_buffer('scale',torch.ones(features))
        self.net=nn.Sequential(nn.Linear(features,width),nn.GELU(),nn.Dropout(dropout),nn.Linear(width,width),nn.GELU(),nn.Dropout(dropout),nn.Linear(width,1))
    def forward(self,x):return self.net(((x-self.mean)/self.scale).clamp(-10,10)).squeeze(-1)
