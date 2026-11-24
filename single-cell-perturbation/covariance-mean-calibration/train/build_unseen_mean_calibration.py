"""Compose source-validated unseen calibration with an unchanged parent model."""
import json
import shutil
from pathlib import Path
import numpy as np
from record import snapshot,file_hash

FILES={'predict.py':'predict_unseen_mean_calibration.py','mean_calibration_model.py':'mean_calibration_domains.py',
       'count_mean_calibration_gpu.py':'count_mean_calibration_gpu.py','count_mean_calibration_cpu.py':'count_mean_calibration_floor.py'}


def build(parent,output,validation,source,candidate):
    parent,output,validation,source=map(Path,[parent,output,validation,source])
    before_sha,before=snapshot(parent)
    summary=json.loads((validation/'summary.json').read_text())
    contexts=[s['context'] for s in json.loads((parent/'mixture.json').read_text())['sources']]
    assert contexts==summary['source_contexts']
    table=json.loads((parent/'table.json').read_text())
    assert len(table.get('excluded_targets',[]))==summary['audit_excluded_targets']
    assert not output.exists();shutil.copytree(parent,output)
    for dest,name in FILES.items():shutil.copyfile(source/name,output/dest)
    if (parent/'mean_calibration.json').exists():
        meta=json.loads((parent/'mean_calibration.json').read_text())
        assert meta['anchor']=='population'
        known=meta.get('known_active',meta['active'])
    else:
        known=False
        meta={'anchor':'population','maximum_GPU_dense_elements':20000000,'ridge':.001,'maximum_iterations':40,
              'log_multiplier_bound':float(np.log(4)),'seed':20261021}
    unseen=summary['passes_rule']['population']
    meta.update(active=bool(known or unseen),known_active=bool(known),unseen_active=bool(unseen),unseen_anchor='population',
                unseen_source_validation={'summary_sha256':file_hash(validation/'summary.json'),'metrics':summary['metrics'],
                    'passes_rule':summary['passes_rule'],'audit_excluded_targets':summary['audit_excluded_targets'],
                    'n_validation_targets':len(summary['targets']),
                    'activation_rule':'Population source cosine > original+.002 and relative vectorMSE<.99. Separate source views preserve all global audit target exclusions when applicable.',
                    'design':'Nested held-target GO/ridge predictions, direct coordinate excluded, source-query contexts represented through other training targets. Same40step solver; adaptive model selection.'})
    (output/'mean_calibration.json').write_text(json.dumps(meta,indent=2)+'\n')
    cfg=json.loads((output/'config.json').read_text());cfg.update(candidate_id=candidate,mean_calibration=True,unseen_mean_calibration=True)
    (output/'config.json').write_text(json.dumps(cfg,indent=2)+'\n')
    with (output/'README.md').open('a') as f:
        f.write(f'\nUnseen-target mean calibration ({candidate}): known branch active={known}, unseen branch active={unseen}. Preserve all parent response weights and existing known-target behavior. Only unseen targets receiving a GO or semantic response receive the added bounded40step population-mean calibration; unsupported and direct-only fallbacks remain unchanged. Direct raw counts and zeros are protected. Source activation is fitted with the same response exclusions as the parent. This corrects finite-cell mean realization, not newly learned context biology. Numeric settings, active domains and validation hashes are in mean_calibration.json.\n')
    sha,after=snapshot(output)
    changed={n for n,h in before.items() if after[n]!=h}
    assert changed <= {'config.json','README.md','predict.py','mean_calibration_model.py','mean_calibration.json'}
    assert {'config.json','README.md','predict.py'} <= changed
    return {'submission_sha256':sha,'files':after,'parent_snapshot':before_sha,'known_active':bool(known),'unseen_active':bool(unseen),
            'all_original_learned_arrays_exact':True,'validation_summary_sha256':file_hash(validation/'summary.json')}
