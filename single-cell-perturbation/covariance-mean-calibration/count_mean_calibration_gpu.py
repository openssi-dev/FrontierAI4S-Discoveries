"""One-H100 float64 implementation of the fixed40-step mean calibration map."""
import numpy as np,torch
from scipy import sparse
from scipy.optimize import minimize

class Objective:
    def __init__(self,counts,target,eligible,ridge):
        self.x=torch.as_tensor(sparse.csr_matrix(counts).toarray(),dtype=torch.float64,device='cuda');self.target=torch.as_tensor(target,dtype=torch.float64,device='cuda');self.eligible=torch.as_tensor(eligible,dtype=torch.bool,device='cuda');self.ridge=ridge
    def __call__(self,beta):
        b=torch.as_tensor(beta,dtype=torch.float64,device='cuda');x=self.x*torch.exp(b)[None,:];tot=x.sum(1);inv=1/torch.clamp(tot,min=1);cp=1e4*x*inv[:,None];mean=torch.log1p(cp).mean(0);residual=(mean-self.target)*self.eligible;a=cp/(1+cp);frac=x*(inv*(tot>1))[:,None];gradient=(residual*a.mean(0)-(frac.T@(a@residual))/len(x)+self.ridge*b)*self.eligible;loss=.5*torch.sum(residual*residual)+.5*self.ridge*torch.sum(b*b);return float(loss),gradient.cpu().numpy(),mean.cpu().numpy()

def calibrate(counts,target,target_index=None,ridge=.001,max_iterations=40,log_bound=np.log(4)):
    x=sparse.csr_matrix(counts,dtype=np.float32);target=np.maximum(np.asarray(target,np.float64),0);eligible=np.asarray(x.sum(0)).ravel()>0
    if target_index is not None:eligible[target_index]=False
    objective=Objective(x,target,eligible,ridge);initial=np.zeros(x.shape[1]);before,grad,mu=objective(initial)
    if not eligible.any() or np.max(abs(grad),initial=0)<1e-10:return x.copy(),{'active':False,'reason':'no adjustable residual','initial_loss':before,'final_loss':before}
    trace=[]
    def fun(beta):
        loss,g,_=objective(beta);trace.append(float(loss));return loss,g
    bounds=[(-float(log_bound),float(log_bound)) if ok else (0.,0.) for ok in eligible];fit=minimize(fun,initial,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':max_iterations,'maxls':20,'ftol':1e-9,'gtol':1e-7});after,_,achieved=objective(fit.x);accepted=bool(np.isfinite(fit.x).all() and np.isfinite(after) and after<=before)
    if not accepted:return x.copy(),{'active':False,'reason':'nonfinite or nonimproving solve','initial_loss':before,'final_loss':after,'message':str(fit.message),'training_curve':trace}
    result=x.copy();result.data*=np.exp(fit.x[result.indices]).astype(np.float32);error0=float(np.sum((mu[eligible]-target[eligible])**2));error1=float(np.sum((achieved[eligible]-target[eligible])**2));return result,{'active':True,'success':bool(fit.success),'message':str(fit.message),'iterations':int(fit.nit),'evaluations':int(fit.nfev),'initial_loss':before,'final_loss':after,'initial_mean_error':error0,'final_mean_error':error1,'mean_error_ratio':error1/max(error0,1e-20),'multiplier_min_max':np.exp([fit.x[eligible].min(),fit.x[eligible].max()]).tolist(),'at_bound':int((abs(fit.x[eligible])>=log_bound-1e-8).sum()),'training_curve':trace}
