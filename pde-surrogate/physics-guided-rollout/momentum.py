"""Fixed pressure-gradient projection from forecast momentum; PyTorch only."""
import math
import torch


def gradient(values,spacing,axis):
    x=values.movedim(axis,0);out=torch.empty_like(x)
    out[1:-1]=(x[2:]-x[:-2])/(2*spacing)
    out[0]=(-3*x[0]+4*x[1]-x[2])/(2*spacing)
    out[-1]=(3*x[-1]-4*x[-2]+x[-3])/(2*spacing)
    return out.movedim(0,axis)


def project_faces(fx,fy,dx,dy):
    nx,ny=fx.shape[-2:];device=fx.device;dtype=fx.dtype
    rhs=(torch.roll(fx,1,-2)-fx)/dx
    rhs[...,:-1]-=fy/dy;rhs[...,1:]+=fy/dy
    kx=torch.fft.fftfreq(nx,device=device,dtype=dtype)
    ky=torch.arange(ny,device=device,dtype=dtype)
    eigen=4*torch.sin(math.pi*kx[:,None]).square()/dx**2+4*torch.sin(math.pi*ky[None,:]/(2*ny)).square()/dy**2
    eigen[0,0]=1
    cosine=(2/ny)**.5*torch.cos(math.pi/ny*ky[:,None]*(ky[None,:]+.5));cosine[0]*=2**-.5
    coefficients=torch.fft.fft(rhs@cosine.T,dim=-2,norm='ortho')/eigen
    coefficients[...,0,0]=0
    return torch.fft.ifft(coefficients,dim=-2,norm='ortho').real@cosine


@torch.no_grad()
def pressure_projection(context,prediction,meta,weight=.05):
    fields=list(meta.get('fields',[]));bc=list(meta.get('boundary_conditions',[]))
    names=['density','pressure','velocity_0','velocity_1']
    if len(fields)!=prediction.shape[1] or not all(name in fields for name in names):return prediction
    if len(bc)!=4 or bc[:2]!=['periodic','periodic'] or 'periodic' in bc[2:]:return prediction
    if min(prediction.shape[-2:])<3 or not len(prediction) or not weight:return prediction
    try:
        dt=float(meta.get('dt',0));lx,ly=map(float,meta.get('domain_extent',[0,0]))
    except (ValueError,TypeError):return prediction
    if not all(math.isfinite(v) and v>0 for v in [dt,lx,ly]):return prediction
    state=torch.cat([context,prediction]).double();density,pressure,vx,vy=[fields.index(name) for name in names]
    rho=state[:,density];u=state[:,vx];v=state[:,vy];nx,ny=rho.shape[-2:];dx=lx/nx;dy=ly/ny
    ddx=lambda value:(torch.roll(value,-1,-2)-torch.roll(value,1,-2))/(2*dx)
    force_x=-gradient(rho*u,dt,0)-ddx(rho*u*u)-gradient(rho*u*v,dy,-1)
    force_y=-gradient(rho*v,dt,0)-ddx(rho*u*v)-gradient(rho*v*v,dy,-1)
    faces_x=.5*(force_x+torch.roll(force_x,-1,-2));faces_y=.5*(force_y[...,:-1]+force_y[...,1:])
    estimate=project_faces(faces_x,faces_y,dx,dy)[len(context):]
    original=prediction[:,pressure].double();center=original.mean((-2,-1),keepdim=True)
    updated=(1-weight)*original+weight*(estimate+center)
    result=prediction.clone();result[:,pressure]=torch.where(torch.isfinite(updated),updated,original).float()
    return result
