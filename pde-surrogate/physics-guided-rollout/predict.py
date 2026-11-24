import os
os.environ.setdefault('OMP_NUM_THREADS','4')
import json,sys,time
from pathlib import Path
import numpy as np
import h5py
import torch
import torch.nn.functional as F
from model import Operator,metadata,MAXC
from coarse_model import CoarseForecast,forecast_coarse,correct_coarse
from spectral import SpectralUpdate,eligible
from constraints import project_active
from arena import ArenaOperator,eligible as arena_eligible
from regularize import regularize
from physical_cache import shared_solver,shared_kinetic,shared_initial_state
from momentum import pressure_projection
from mean_model import MeanForecast, forecast_statistics, correct_statistics

@torch.no_grad()
def predict_member(model,x,meta,ds,steps,device='cuda',detail_decay=0.8,physics=False,active_tau=None,kinetic_cfg=None,arena=False,neural_regularization=None,native_rectangular=False,spectral_options=None,physical_tape=None):
 if steps==0:return np.empty((0,*x.shape[1:]),dtype=np.float32)
 x=torch.as_tensor(x,device=device,dtype=torch.float32)
 t,c,h,w=x.shape
 if c>MAXC:
  return np.concatenate([predict_member(model,x[:,i:i+MAXC].cpu().numpy(),meta,ds,steps,device,detail_decay,physics,active_tau,kinetic_cfg,arena,neural_regularization,native_rectangular,spectral_options,None if physical_tape is None else physical_tape.setdefault(('channel',i),{})) for i in range(0,c,MAXC)],1)
 factor=2 if min(h,w)>=192 or min(h,w)>=128 and max(h,w)/min(h,w)>2 and not native_rectangular else 1
 z=F.avg_pool2d(x,factor) if factor>1 else x
 md,di,bc=metadata(meta,ds);md=torch.tensor(md,device=device)[None];ids=torch.tensor([di],device=device)
 future_means,future_profiles=forecast_statistics(model.mean_forecast,x,md,ids,steps) if hasattr(model,'mean_forecast') else (None,None)
 future_coarse=forecast_coarse(model.coarse_forecast,x,md,ids,steps) if hasattr(model,'coarse_forecast') else None
 kinetic_steps=0
 detail=x[-1]-F.interpolate(z[-1,None],size=(h,w),mode='bilinear',align_corners=False)[0] if factor>1 else None
 ctx=z[None];out=[]
 def create_initial_state():
  with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):
   _,coefficients=model.initial_state_encoder(ctx,md,ids,bc,guidance=(future_means[0:1],future_profiles[0:1]) if future_means is not None else None,return_latent=True)
  return coefficients[0]
 latent=shared_initial_state(physical_tape,create_initial_state)
 def create_solver():
  solver=SpectralUpdate(meta,(h,w),device,**(spectral_options or {})) if physics and eligible(meta,c) else None
  if arena and arena_eligible(meta,c) and min(h,w)>1:solver=ArenaOperator(meta,x[-1])
  return solver
 solver=shared_solver(physical_tape,create_solver)
 fullstate=x[-1];physical_steps=0;physical_name=getattr(solver,'physical_name',type(solver).__name__) if solver is not None else None
 for k in range(steps):
  with torch.autocast(device_type=device,dtype=torch.bfloat16,enabled=device=='cuda'):y=model(ctx,md,ids,bc,guidance=(future_means[k:k+1],future_profiles[k:k+1]) if future_means is not None else None)
  if not torch.isfinite(y).all():y=ctx[:,-1].clone()
  if solver is not None:
   candidate=solver.step(fullstate)
   if torch.isfinite(candidate).all():
    physical_steps+=1
    fullstate=candidate;y=(F.avg_pool2d(candidate,factor) if factor>1 else candidate)[None]
   else:solver=None
  ctx=torch.cat([ctx[:,1:],y[:,None]],1)
  yh=F.interpolate(y,size=(h,w),mode='bilinear',align_corners=False)[0] if factor>1 else y[0]
  if detail is not None:yh=yh+detail*(detail_decay**(k+1))
  if solver is not None:yh=fullstate
  yh=torch.where(torch.isfinite(yh),yh,x[-1])
  out.append(yh.cpu().numpy())
 pred=np.stack(out).astype(np.float32)
 if physical_name:print(f'physical steps: {physical_name} {physical_steps}/{steps}',flush=True)
 if neural_regularization is not None and solver is None:
  raw=torch.as_tensor(pred,device=device);pred=regularize(raw,meta,**neural_regularization).cpu().numpy()
 if future_means is not None and solver is None:
  pred=correct_statistics(torch.as_tensor(pred,device=device),future_means,future_profiles,model.mean_weight,model.profile_weight,bc).cpu().numpy()
 if active_tau is not None:
  raw=torch.as_tensor(pred,device=device);projected=project_active(x,raw,meta,active_tau)
  pred=torch.where(torch.isfinite(projected),projected,raw).cpu().numpy()
 if kinetic_cfg and str(meta.get('pde',''))=='active_matter' and c==11 and list(meta.get('fields',[]))==['concentration','velocity_0','velocity_1','D_0','D_1','D_2','D_3','E_0','E_1','E_2','E_3'] and all(k in meta.get('constants',{}) for k in ['L','alpha','zeta']):
  from kinetic import KineticOperator
  def create_kinetic():
   cfg=dict(kinetic_cfg);cfg['latent_coefficients']=latent
   try:
    op=KineticOperator(meta,x,**cfg)
   except RuntimeError:
    if not cfg.get('cuda_graph',False):raise
    cfg['cuda_graph']=False;op=KineticOperator(meta,x,**cfg)
   return op.rollout(steps,guard=True)
  physical=shared_kinetic(physical_tape,create_kinetic);used=len(physical);kinetic_steps=used
  if used:pred[:used]=physical.cpu().numpy()
  print(f'kinetic frames: {used}/{steps}',flush=True)
 if getattr(model,'momentum_pressure_weight',0):
  pred=pressure_projection(x,torch.as_tensor(pred,device=device),meta,model.momentum_pressure_weight).cpu().numpy()
 if future_coarse is not None and solver is None:
  prefix=max(physical_steps,kinetic_steps)
  if prefix<steps:
   raw=torch.as_tensor(pred[prefix:],device=device)
   corrected=correct_coarse(raw,future_coarse[prefix:],model.coarse_weight,bc)
   pred[prefix:]=torch.where(torch.isfinite(corrected),corrected,raw).cpu().numpy()
 return pred


@torch.no_grad()
def predict(model,x,meta,ds,steps,*args,physical_tapes=None,**kwargs):
 bc=list(meta.get('boundary_conditions',[]));h=x.shape[-2]
 periodic=len(bc)==4 and bc[:2]==['periodic','periodic']
 fractions=(0.,2/128,4/128,6/128)
 shifts=[int(round(h*f))%h if periodic else 0 for f in fractions]
 predictions={};total=None
 print('translation ensemble shifts:',','.join(map(str,shifts)),flush=True)
 for shift in shifts:
  if shift not in predictions:
   y=predict_member(model,np.roll(x,shift,axis=-2),meta,ds,steps,*args,physical_tape=None if physical_tapes is None else physical_tapes.setdefault(shift,{}),**kwargs)
   predictions[shift]=np.roll(y,-shift,axis=-2)
  value=predictions[shift].astype(np.float64)
  total=value if total is None else total+value
 return (total/len(shifts)).astype(np.float32)

def main():
 torch.set_num_threads(4);torch.manual_seed(0);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 inp,out=map(Path,sys.argv[1:]);here=Path(os.environ['PDE_SURROGATE_PACKAGE_DIR']) if 'PDE_SURROGATE_PACKAGE_DIR' in os.environ else Path(__file__).resolve().parent
 device='cuda' if torch.cuda.is_available() else 'cpu';cfg=json.loads((here/'config.json').read_text())
 model=Operator(cfg['width'],cfg['depth']).to(device).eval()
 model.load_state_dict(torch.load(here/'weights.pt',map_location=device,weights_only=True));(out/'cases').mkdir(parents=True,exist_ok=True)
 if cfg.get('mean_forecast'):
  model.mean_forecast=MeanForecast(cfg['mean_forecast']['width']).to(device).eval()
  model.mean_forecast.load_state_dict(torch.load(here/'mean_weights.pt',map_location=device,weights_only=True))
  model.mean_weight=float(cfg['mean_forecast']['weight'])
  model.profile_weight=float(cfg['mean_forecast']['profile_weight'])
 model.momentum_pressure_weight=float(cfg.get('momentum_pressure',{}).get('weight',0))
 if cfg.get('coarse_forecast'):
  model.coarse_forecast=CoarseForecast(cfg['coarse_forecast']['width']).to(device).eval()
  model.coarse_forecast.load_state_dict(torch.load(here/'coarse_weights.pt',map_location=device,weights_only=True))
  model.coarse_weight=float(cfg['coarse_forecast']['weight'])
 from state_encoder_model import Operator as StateEncoder
 encoder_cfg=cfg['initial_state_encoder']
 model.initial_state_encoder=StateEncoder(encoder_cfg['width'],encoder_cfg['depth']).to(device).eval()
 model.initial_state_encoder.load_state_dict(torch.load(here/encoder_cfg['weights'],map_location=device,weights_only=True))
 members=[model]
 for member_cfg in cfg['model_ensemble']['additional_members']:
  member=Operator(member_cfg['width'],member_cfg['depth']).to(device).eval()
  member.load_state_dict(torch.load(here/member_cfg['weights'],map_location=device,weights_only=True))
  for name in ['mean_forecast','mean_weight','profile_weight','coarse_forecast','coarse_weight','momentum_pressure_weight','initial_state_encoder']:
   if hasattr(model,name):setattr(member,name,getattr(model,name))
  members.append(member)
 assert len(members)==1 and cfg['model_ensemble']['coefficients']==[1.]
 index=json.loads((inp/'index.json').read_text());t0=time.time()
 for i,case in enumerate(index['cases']):
  with h5py.File(inp/'cases'/(case['case_id']+'.h5'),'r') as f:
   x=f['input'][()];meta=dict(f.attrs);meta['constants']=json.loads(meta.get('constants','{}'))
  tapes={} if cfg['model_ensemble']['share_physical_work'] else None
  forecasts=[]
  for member in members:
   y=predict(member,x,meta,case['dataset'],int(case['n_steps_out']),device,cfg.get('detail_decay',0.8),cfg.get('physics',False),cfg.get('active_tau',None),cfg.get('kinetic',None),cfg.get('arena',False),cfg.get('neural_regularization',None),cfg.get('native_rectangular',False),cfg.get('spectral_options',None),physical_tapes=tapes)
   for channel,field in enumerate(meta.get('fields',[])):
    if channel<y.shape[1] and field in cfg.get('final_nonnegative_fields',[]):y[:,channel]=np.maximum(y[:,channel],0.)
   if cfg.get('density_transport'):
    from density_transport import correct_density
    y=correct_density(x,y,meta,device=device,**cfg['density_transport'])
   forecasts.append(y.astype(np.float64))
  y=forecasts[0].astype(np.float32)
  with h5py.File(out/'cases'/(case['case_id']+'.h5'),'w') as f:f.create_dataset('prediction',data=y)
  print(i+1,len(index['cases']),case['dataset'],'seconds',round(time.time()-t0,1),flush=True)
if __name__=='__main__':main()
