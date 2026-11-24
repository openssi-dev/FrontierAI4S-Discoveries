"""Candidate-conditioned peak/atom compatibility with a frozen owned graph encoder."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from molecular_graph_features import ATOM_SIZES,BOND_SIZES
from molecular_graph_forward_model import MessageLayer
from direct_forward_model import ION_H,ION_NA

class FrozenGraphEncoder(nn.Module):
    def __init__(self,width=192,layers=4,dropout=.1):
        super().__init__();self.atom_embeddings=nn.ModuleList([nn.Embedding(n,width) for n in ATOM_SIZES]);self.bond_embeddings=nn.ModuleList([nn.Embedding(n,width) for n in BOND_SIZES]);self.atom_norm=nn.LayerNorm(width);self.message_layers=nn.ModuleList([MessageLayer(width,dropout) for _ in range(layers)]);self.requires_grad_(False)
    def forward(self,atoms,neighbors,bonds,node_mask,edge_mask):
        h=sum(layer(atoms[:,:,j].long()) for j,layer in enumerate(self.atom_embeddings));h=self.atom_norm(h)*node_mask[:,:,None];bond=sum(layer(bonds[:,:,:,j].long()) for j,layer in enumerate(self.bond_embeddings))
        for layer in self.message_layers:h=layer(h,neighbors,bond,edge_mask,node_mask)
        return h

class Attention(nn.Module):
    def __init__(self,width,heads,dropout):
        super().__init__();self.heads=heads;self.dropout=dropout;self.q=nn.Linear(width,width);self.kv=nn.Linear(width,2*width);self.projection=nn.Linear(width,width)
    def forward(self,query,context,key_mask):
        b,t,d=query.shape;n=context.shape[1];q=self.q(query).reshape(b,t,self.heads,d//self.heads).transpose(1,2);k,v=self.kv(context).reshape(b,n,2,self.heads,d//self.heads).permute(2,0,3,1,4).unbind(0)
        with torch.autocast(device_type=query.device.type,enabled=False):
            logits=q.float()@k.float().transpose(-2,-1)/math.sqrt(d//self.heads);probability=logits.masked_fill(~key_mask[:,None,None,:],-1e9).softmax(-1)*key_mask[:,None,None,:];probability=F.dropout(probability,p=self.dropout,training=self.training)
        value=(probability.to(v.dtype)@v).transpose(1,2).reshape(b,t,d);return self.projection(value)

class AttentionBlock(nn.Module):
    def __init__(self,width,heads,dropout,cross=False):
        super().__init__();self.cross=cross;self.dropout=dropout;self.norm=nn.LayerNorm(width);self.context_norm=nn.LayerNorm(width) if cross else None;self.attention=Attention(width,heads,dropout);self.ff_norm=nn.LayerNorm(width);self.ff=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Dropout(dropout),nn.Linear(2*width,width))
    def forward(self,x,valid,context=None,context_valid=None):
        normalized=self.norm(x);other=self.context_norm(context) if self.cross else normalized;mask=context_valid if self.cross else valid;x=x+F.dropout(self.attention(normalized,other,mask),p=self.dropout,training=self.training);x=x+F.dropout(self.ff(self.ff_norm(x)),p=self.dropout,training=self.training);return x*valid[:,:,None]

class GraphPeakCrossEncoder(nn.Module):
    def __init__(self,width=192,heads=6,self_layers=2,cross_layers=2,frequencies=64,dropout=.1,graph_layers=4,head_width=512):
        super().__init__();self.config=dict(width=width,heads=heads,self_layers=self_layers,cross_layers=cross_layers,frequencies=frequencies,dropout=dropout,graph_layers=graph_layers,head_width=head_width);self.graph=FrozenGraphEncoder(width,graph_layers,dropout);self.register_buffer('frequencies',torch.logspace(-2.5,2.5,frequencies)*2*math.pi);self.mass_bins=nn.Embedding(2049,width);self.loss_bins=nn.Embedding(2049,width);self.numeric=nn.Sequential(nn.Linear(4*frequencies+12,width),nn.GELU(),nn.Linear(width,width));self.adduct=nn.Embedding(2,width);self.instrument=nn.Embedding(3,width);self.condition=nn.Sequential(nn.Linear(6,width),nn.GELU(),nn.Linear(width,width));self.cls=nn.Parameter(torch.randn(width)*.02);self.input_norm=nn.LayerNorm(width);self.spectrum_layers=nn.ModuleList([AttentionBlock(width,heads,dropout) for _ in range(self_layers)]);self.cross_layers=nn.ModuleList([AttentionBlock(width,heads,dropout,cross=True) for _ in range(cross_layers)]);self.output=nn.Sequential(nn.LayerNorm(3*width+9),nn.Linear(3*width+9,head_width),nn.GELU(),nn.Dropout(dropout),nn.Linear(head_width,1));nn.init.zeros_(self.output[-1].bias);self.graph.eval()
    def train(self,mode=True):
        super().train(mode);self.graph.eval();return self
    def encode_spectrum(self,peaks,meta):
        with torch.autocast(device_type=peaks.device.type,enabled=False):
            mass=peaks[:,:,0].float();intensity=peaks[:,:,1].float();precursor=meta[:,None,0].float();loss=precursor-mass;valid=intensity>0;valid[:,0]=True;phase=mass[:,:,None]*self.frequencies;reverse=loss[:,:,None]*self.frequencies;numeric=torch.stack([mass/1000,loss/1000,mass/(precursor+1e-6),loss/(precursor+1e-6),intensity.clamp_min(0).sqrt(),intensity,torch.log1p(intensity.clamp_min(0)*100)/5,mass/1.00048-torch.round(mass/1.00048),loss/1.00048-torch.round(loss/1.00048),mass-torch.round(mass),loss-torch.round(loss),(intensity>1.5).float()],-1);numeric=torch.cat([phase.sin(),phase.cos(),reverse.sin(),reverse.cos(),numeric],-1);energy=meta[:,3].float()/100;condition=torch.stack([meta[:,0]/1000,energy,energy.square().clamp_max(100),energy.sin(),energy.cos(),meta[:,4]],-1)
        x=self.numeric(numeric)+self.mass_bins(mass.long().clamp(0,2048))+self.loss_bins(loss.long().clamp(0,2048));c=self.adduct(meta[:,1].long())+self.instrument(meta[:,2].long())+self.condition(condition);x=x+c[:,None,:];x[:,0]=x[:,0]+self.cls;x=self.input_norm(x)*valid[:,:,None]
        for layer in self.spectrum_layers:x=layer(x,valid)
        weight=intensity.clamp_min(0).sqrt()*valid;weight[:,0]=0;return x,valid,weight
    def compatibility(self,spectrum,valid,weight,nodes,node_mask,neutral_mass,meta):
        x=spectrum
        for layer in self.cross_layers:x=layer(x,valid,nodes,node_mask)
        average=(x*weight[:,:,None]).sum(1)/weight.sum(1,keepdim=True).clamp_min(1);graph_average=(nodes*node_mask[:,:,None]).sum(1)/node_mask.sum(1,keepdim=True).clamp_min(1);precursor=neutral_mass.float()+torch.where(meta[:,1]>0,ION_NA,ION_H);condition=torch.cat([torch.stack([meta[:,0]/1000,precursor/1000,meta[:,3]/100,meta[:,4]],-1),F.one_hot(meta[:,1].long(),2).float(),F.one_hot(meta[:,2].long(),3).float()],-1);return self.output(torch.cat([x[:,0],average,graph_average,condition],-1))[:,0].float()
    def forward(self,peaks,meta,graph,neutral_mass):
        spectrum,valid,weight=self.encode_spectrum(peaks,meta)
        with torch.no_grad():nodes=self.graph(**graph)
        return self.compatibility(spectrum,valid,weight,nodes,graph['node_mask'],neutral_mass,meta)

def pair_loss(positive,negative,available):
    positive=positive.float();negative=negative.float();mask=available.float();ranking=(F.softplus(negative-positive)*mask).sum()/mask.sum().clamp_min(1);classification=.5*(F.softplus(-positive).mean()+(F.softplus(negative)*mask).sum()/mask.sum().clamp_min(1));loss=ranking+.1*classification;return loss,dict(ranking=ranking.detach(),classification=classification.detach(),positive_probability=positive.sigmoid().mean().detach(),negative_probability=(negative.sigmoid()*mask).sum().detach()/mask.sum().clamp_min(1),valid_negative_fraction=mask.mean())
