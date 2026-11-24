"""Package jointly fitted availability and covariance strengths."""
import argparse,json,time
from pathlib import Path
import numpy as np
from joint_context_fit import fit

def main():
    p=argparse.ArgumentParser();p.add_argument('--package',type=Path,required=True);a=p.parse_args();start=time.time()
    root=a.package.parent;result=fit(a.package,root/'covariance_training',root/'joint_context_training')
    covariance=json.loads((a.package/'covariance.json').read_text());methods=result['methods']
    # Only allow rotation if the separate covariance-versus-variance controls
    # passed as well. Otherwise fall back to a validated scalar gate or zero.
    if result['accepted'] and covariance['accepted']:selected='joint'
    else:
        candidates=['availability']+(['covariance'] if covariance['accepted'] else [])
        selected=min(candidates,key=lambda k:methods[k]['validation_relative_mse'])
        if methods[selected]['validation_relative_mse']>=.999:selected='none'
    beta=methods[selected]['beta'] if selected!='none' else 0.
    alpha=methods[selected]['alpha'] if selected!='none' else 0.
    validation=methods[selected]['validation_relative_mse'] if selected!='none' else 1.
    training=methods[selected]['training_relative_mse'] if selected!='none' else 1.
    (root/'standalone_covariance.json').write_text(json.dumps(covariance,indent=2)+'\n')
    availability={'beta':beta,'offset':.05,'logratio_clip':float(np.log(4)),'penalty':.01,'seed':20261021,
        'joint_context':True,'selected_mechanism':selected,'source_only_validation_mse':validation,
        'definition':'Scale downstream source responses by query/source basal-expression availability, then apply covariance transport. Preserve the direct target before mixing.',
        'loss':'Equal source-query response-vector MSE, training targets only, fixed disjoint validation. Joint beta in [0,1] and alpha in [0,0.5], quadratic penalties 0.01.',
        'seconds':time.time()-start}
    covariance.update(alpha=alpha,accepted=alpha>0,joint_context=True,selected_mechanism=selected,
        source_only_training_mse=training,source_only_validation_mse=validation,
        acceptance_rule='Joint model must beat both separately fitted mechanisms by 0.001 on disjoint source targets and the standalone covariance-versus-variance test must pass. Otherwise choose a separately validated mechanism or no adjustment.')
    (a.package/'gene_availability.json').write_text(json.dumps(availability,indent=2)+'\n')
    (a.package/'covariance.json').write_text(json.dumps(covariance,indent=2)+'\n')
    selection={'selected_mechanism':selected,'beta':beta,'alpha':alpha,'validation_relative_mse':validation,
        'seconds':time.time()-start}
    (root/'joint_context_selection.json').write_text(json.dumps(selection,indent=2)+'\n');print(json.dumps(selection),flush=True)

if __name__=='__main__':main()
