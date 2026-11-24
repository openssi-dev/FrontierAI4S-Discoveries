"""Independent spectrum and molecular graph embeddings; no candidate-conditioned query features."""
import torch
from torch import nn
from torch.nn import functional as F
from graph_peak_cross_model import GraphPeakCrossEncoder
from direct_forward_model import ION_H,ION_NA

class GraphPeakDualEncoder(GraphPeakCrossEncoder):
    def __init__(self,embedding_dim=256,projection_width=512,**kwargs):
        super().__init__(**kwargs);del self.cross_layers;del self.output
        self.config=dict(self.config,embedding_dim=embedding_dim,projection_width=projection_width);width=self.config['width'];dropout=self.config['dropout'];self.graph.requires_grad_(True)
        self.query_projection=nn.Sequential(nn.LayerNorm(2*width+9),nn.Linear(2*width+9,projection_width),nn.GELU(),nn.Dropout(dropout),nn.Linear(projection_width,embedding_dim))
        self.molecule_projection=nn.Sequential(nn.LayerNorm(2*width+2),nn.Linear(2*width+2,projection_width),nn.GELU(),nn.Dropout(dropout),nn.Linear(projection_width,embedding_dim));self.graph.eval()
    def encode_query(self,peaks,meta):
        tokens,valid,weight=self.encode_spectrum(peaks,meta)
        with torch.autocast(device_type=peaks.device.type,enabled=False):
            average=(tokens.float()*weight[:,:,None]).sum(1)/weight.sum(1,keepdim=True).clamp_min(1);neutral=meta[:,0].float()-torch.where(meta[:,1]>0,ION_NA,ION_H);condition=torch.cat([torch.stack([meta[:,0]/1000,neutral/1000,meta[:,3]/100,meta[:,4]],-1),F.one_hot(meta[:,1].long(),2).float(),F.one_hot(meta[:,2].long(),3).float()],-1);pooled=torch.cat([tokens[:,0].float(),average,condition],-1)
        value=self.query_projection(pooled)
        with torch.autocast(device_type=peaks.device.type,enabled=False):return F.normalize(value.float(),dim=-1,eps=1e-12)
    def encode_molecule(self,graph,neutral_mass):
        nodes=self.graph(**graph)
        with torch.autocast(device_type=nodes.device.type,enabled=False):
            mask=graph['node_mask'];count=mask.sum(1);average=(nodes.float()*mask[:,:,None]).sum(1)/count[:,None].clamp_min(1);maximum=nodes.float().masked_fill(~mask[:,:,None],float('-inf')).amax(1);maximum=torch.where(count[:,None]>0,maximum,torch.zeros_like(maximum));pooled=torch.cat([average,maximum,torch.stack([neutral_mass.float()/1000,torch.log1p(count.float())/5],-1)],-1)
        value=self.molecule_projection(pooled)
        with torch.autocast(device_type=nodes.device.type,enabled=False):return F.normalize(value.float(),dim=-1,eps=1e-12)
    def forward(self,peaks,meta,graph,neutral_mass):return self.encode_query(peaks,meta),self.encode_molecule(graph,neutral_mass)

def dual_loss(query,molecule,query_groups,candidate_groups,candidate_valid,available,temperature=.1,pair_weight=.5):
    batch=len(query);assert len(molecule)==2*batch and candidate_valid[:batch].all()
    similarity=query.float()@molecule.float().T;logits=similarity/temperature;positive=query_groups[:,None]==candidate_groups[None,:];valid=candidate_valid[None,:].expand_as(positive);positive=positive&valid;assert positive.any(1).all()
    row=(torch.logsumexp(logits.masked_fill(~valid,float('-inf')),1)-torch.logsumexp(logits.masked_fill(~positive,float('-inf')),1)).mean()
    reverse=logits[:,:batch].T;reverse_positive=query_groups[:,None]==query_groups[None,:];column=(torch.logsumexp(reverse,1)-torch.logsumexp(reverse.masked_fill(~reverse_positive,float('-inf')),1)).mean()
    pos=similarity[:,:batch].diagonal();neg=similarity[:,batch:].diagonal();mask=available.float();pair=(F.softplus((neg-pos)/temperature)*mask).sum()/mask.sum().clamp_min(1);loss=.5*(row+column)+pair_weight*pair
    return loss,dict(global_row=row.detach(),global_column=column.detach(),pair=pair.detach(),positive_cosine=pos.mean().detach(),negative_cosine=(neg*mask).sum().detach()/mask.sum().clamp_min(1),valid_negative_fraction=mask.mean(),inbatch_positive_fraction=positive.float().mean())
