"""Fixed spatial uncertainty shrinkage and nonnegative material scalars."""
import torch

def regularize(pred,meta,profile_mix=0.75,horizon=30,pressure_mix=0.,pressure_start=10,pressure_end=30):
    bc=meta.get('boundary_conditions',['periodic']*4)
    axes=tuple(axis for axis,edge in [(-2,0),(-1,2)] if bc[edge]=='periodic')
    y=pred
    if axes and profile_mix:
        weight=(torch.arange(1,len(pred)+1,device=pred.device,dtype=pred.dtype)/horizon).clamp_max(1)*profile_mix
        y=pred*(1-weight[:,None,None,None])+pred.mean(axes,keepdim=True)*weight[:,None,None,None]
    y=y.clone()
    for i,name in enumerate(meta.get('fields',[])):
        if i<y.shape[1] and str(name) in ['density','concentration']:
            y[:,i].clamp_min_(0)
        if i<y.shape[1] and str(name)=='pressure' and pressure_mix:
            weight=((torch.arange(1,len(pred)+1,device=pred.device,dtype=pred.dtype)-pressure_start)/max(pressure_end-pressure_start,1)).clamp(0,1)*pressure_mix
            pressure=y[:,i];y[:,i]=pressure*(1-weight[:,None,None])+pressure.mean((-2,-1),keepdim=True)*weight[:,None,None]
    return y
