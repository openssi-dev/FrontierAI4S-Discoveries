"""Owned graph-conditioned spectrum simulator; no pretrained representations."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from direct_forward_model import DirectForward
from molecular_graph_features import ATOM_SIZES,BOND_SIZES

class MessageLayer(nn.Module):
    def __init__(self,width,dropout):
        super().__init__();self.epsilon=nn.Parameter(torch.zeros(()));self.mlp=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Dropout(dropout),nn.Linear(2*width,width));self.norm=nn.LayerNorm(width)
    def forward(self,h,neighbors,bond,edge_mask,node_mask):
        B,N,D=neighbors.shape;H=h.shape[-1];other=h.gather(1,neighbors.reshape(B,-1)[:,:,None].expand(-1,-1,H)).reshape(B,N,D,H);message=(F.relu(other+bond)*edge_mask[:,:,:,None]).sum(2);return self.norm(h+self.mlp((1+self.epsilon)*h+message))*node_mask[:,:,None]

class MolecularGraphForward(DirectForward):
    def __init__(self,graph_width=192,graph_layers=4,width=1024,residual_blocks=3,expansion=2,dropout=.1,spectrum_bins=4096,bin_width=.5,condition_features=9):
        super().__init__(fingerprint_size=2*graph_width*graph_layers,width=width,residual_blocks=residual_blocks,expansion=expansion,dropout=dropout,spectrum_bins=spectrum_bins,bin_width=bin_width,condition_features=condition_features);self.config=dict(graph_width=graph_width,graph_layers=graph_layers,width=width,residual_blocks=residual_blocks,expansion=expansion,dropout=dropout,spectrum_bins=spectrum_bins,bin_width=bin_width,condition_features=condition_features);self.atom_embeddings=nn.ModuleList([nn.Embedding(size,graph_width) for size in ATOM_SIZES]);self.bond_embeddings=nn.ModuleList([nn.Embedding(size,graph_width) for size in BOND_SIZES]);self.atom_norm=nn.LayerNorm(graph_width);self.message_layers=nn.ModuleList([MessageLayer(graph_width,dropout) for _ in range(graph_layers)])
    def encode(self,atoms,neighbors,bonds,node_mask,edge_mask):
        h=sum(layer(atoms[:,:,j].long()) for j,layer in enumerate(self.atom_embeddings));h=self.atom_norm(h)*node_mask[:,:,None];bond=sum(layer(bonds[:,:,:,j].long()) for j,layer in enumerate(self.bond_embeddings));counts=node_mask.sum(1).float().clamp_min(1);pooled=[]
        for layer in self.message_layers:
            h=layer(h,neighbors,bond,edge_mask,node_mask);total=h.sum(1);pooled.extend([total/counts[:,None],total/counts.sqrt()[:,None]])
        return torch.cat(pooled,-1)
    def forward_from_embedding(self,embedding,neutral_mass,meta):return super().forward(embedding,neutral_mass,meta)
    def forward(self,graph,neutral_mass,meta):return self.forward_from_embedding(self.encode(**graph),neutral_mass,meta)
