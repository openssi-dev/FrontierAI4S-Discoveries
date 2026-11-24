"""Bounded count multipliers targeting the scorer's actual logCP pseudobulk."""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize

def objective(counts,target,beta,eligible,ridge=.001):
    x=sparse.csr_matrix(counts,dtype=np.float64,copy=True);x.data*=np.exp(beta[x.indices]);tot=np.asarray(x.sum(1)).ravel();inv=1/np.maximum(tot,1.);cp=(sparse.diags(1e4*inv)@x).tocsr();log=cp.copy();log.data=np.log1p(log.data);mean=np.asarray(log.mean(0)).ravel();residual=mean-target;residual[~eligible]=0.;a=cp.copy();a.data=a.data/(1+a.data);frac=sparse.diags(inv*(tot>1))@x;gradient=residual*np.asarray(a.mean(0)).ravel()-np.asarray(frac.T@(a@residual)).ravel()/x.shape[0]+ridge*beta;gradient[~eligible]=0.;loss=.5*float(np.dot(residual,residual))+ridge*.5*float(np.dot(beta,beta));return loss,gradient,mean

def calibrate(counts,target,target_index=None,ridge=.001,max_iterations=40,log_bound=np.log(4)):
    x=sparse.csr_matrix(counts,dtype=np.float32);target=np.maximum(np.asarray(target,np.float64),0);eligible=np.asarray(x.sum(0)).ravel()>0
    if target_index is not None:eligible[target_index]=False
    initial=np.zeros(x.shape[1]);before,grad,mu=objective(x,target,initial,eligible,ridge)
    if not eligible.any() or np.max(abs(grad),initial=0)<1e-10:return x.copy(),{'active':False,'reason':'no adjustable residual','initial_loss':before,'final_loss':before}
    bounds=[(-float(log_bound),float(log_bound)) if ok else (0.,0.) for ok in eligible];trace=[]
    def fun(beta):
        loss,g,_=objective(x,target,beta,eligible,ridge);trace.append(float(loss));return loss,g
    fit=minimize(fun,initial,jac=True,method='L-BFGS-B',bounds=bounds,options={'maxiter':max_iterations,'maxls':20,'ftol':1e-9,'gtol':1e-7});after,_,achieved=objective(x,target,fit.x,eligible,ridge);accepted=bool(np.isfinite(fit.x).all() and np.isfinite(after) and after<=before)
    if not accepted:return x.copy(),{'active':False,'reason':'nonfinite or nonimproving solve','initial_loss':before,'final_loss':after,'message':str(fit.message),'training_curve':trace}
    result=x.copy();result.data*=np.exp(fit.x[result.indices]).astype(np.float32);error0=float(np.sum((mu[eligible]-target[eligible])**2));error1=float(np.sum((achieved[eligible]-target[eligible])**2));return result,{'active':True,'success':bool(fit.success),'message':str(fit.message),'iterations':int(fit.nit),'evaluations':int(fit.nfev),'initial_loss':before,'final_loss':after,'initial_mean_error':error0,'final_mean_error':error1,'mean_error_ratio':error1/max(error0,1e-20),'mean_multiplier':float(np.exp(fit.x[eligible]).mean()),'multiplier_min_max':np.exp([fit.x[eligible].min(),fit.x[eligible].max()]).tolist(),'at_bound':int((abs(fit.x[eligible])>=log_bound-1e-8).sum()),'training_curve':trace}
