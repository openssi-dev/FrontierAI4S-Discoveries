"""Fixed fingerprint scoring methods; no inference-time calibration or fitting."""
import torch
from model import normalized_fp

def rank_scores(prob,fp,rule,idf=None):
 if rule in ['cosine','cosine_squared','idf_cosine']:
  if rule=='cosine_squared':prob=prob.square()
  if rule=='idf_cosine':prob=prob*idf;fp=fp*idf
  return (normalized_fp(prob).bfloat16().float()*normalized_fp(fp).bfloat16().float()).sum(-1)
 if rule=='log_likelihood':return (torch.logit(prob.clamp(.00001,.99999))*fp).mean(-1)
 if rule.startswith('binary_tanimoto_'):prob=(prob>=float(rule.rsplit('_',1)[1])).float()
 elif rule!='continuous_tanimoto':raise ValueError('Unknown fixed scoring rule: '+rule)
 result=0.
 for lo,hi,weight in [(0,4096,.7),(4096,6144,.3)]:
  p=prob[...,lo:hi];f=fp[...,lo:hi];dot=(p*f).sum(-1)
  result=result+weight*dot/(p.sum(-1)+f.sum(-1)-dot).clamp(min=1e-8)
 return result
