"""Entropy overlap with one nearest observed peak per predicted peak."""
import math
import torch

TOLERANCES = {'tight': (.002, 5.), 'moderate': (.005, 10.), 'broad': (.01, 20.)}

def entropy_tolerant(masses, intensities, counts, observed_masses, observed_probs,
                     assignment_rows, assignment_queries, modes):
    # Predicted duplicate formula masses may contribute to the same observation.
    # Each predicted peak is assigned at most once, so probability is conserved.
    indices = torch.floor(masses*((150000-1)/1500)).long()+1
    valid = ((torch.arange(masses.shape[1],device=masses.device)[None,:]<counts[:,None])
             & (indices>=0) & (indices<150000) & (intensities>0))
    values = torch.where(valid,intensities,torch.zeros_like(intensities)).float()
    values = values/values.sum(-1,keepdim=True).clamp(min=1e-22)
    output = {mode:[] for mode in modes}
    for start in range(0,len(assignment_rows),256):
        ar=assignment_rows[start:start+256];aq=assignment_queries[start:start+256]
        om=observed_masses[aq];q=observed_probs[aq]
        distance=(masses[ar,:,None]-om[:,None,:]).abs()
        distance=distance.masked_fill(q[:,None,:]<=0,float('inf'))
        nearest_distance,nearest=distance.min(-1)
        matched_mass=om.gather(1,nearest)
        for mode in modes:
            absolute,ppm=TOLERANCES[mode]
            tolerance=(matched_mass*(ppm*1e-6)).clamp(min=absolute)
            matched=values[ar]*(nearest_distance<=tolerance)
            p=torch.zeros_like(q).scatter_add_(1,nearest,matched)
            mixture=p+q
            score=(mixture*torch.log(mixture+1e-22)-p*torch.log(p+1e-22)-q*torch.log(q+1e-22)).sum(-1)/math.log(4)
            output[mode].append(score.clamp(0,1))
    return {mode:torch.cat(parts) for mode,parts in output.items()}
