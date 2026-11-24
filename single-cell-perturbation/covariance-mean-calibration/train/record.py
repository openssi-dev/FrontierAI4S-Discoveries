"""Append-only evaluation ledger and regenerated living report."""
from pathlib import Path
import datetime, hashlib, json, math, fcntl, os

ROOT = Path(__file__).resolve().parent
RENDERER_SHA256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def file_hash(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()

def snapshot(p):
    files = {str(f.relative_to(p)): file_hash(f) for f in sorted(Path(p).rglob('*'))
             if f.is_file() and '__pycache__' not in str(f) and not f.name.endswith('.pyc')}
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(), files

def clean_json(value):
    # Normalize NumPy scalar/zero-dimensional values without adding a NumPy
    # dependency to the report renderer. Scientific arrays must still be
    # explicitly serialized by their caller.
    if type(value).__module__.startswith('numpy') and getattr(value,'ndim',None)==0:
        return clean_json(value.item())
    if isinstance(value,float) and not math.isfinite(value): return None
    if isinstance(value,dict): return {k:clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)): return [clean_json(v) for v in value]
    return value

def evaluation_kind(row):
    """Recovery events repair one existing evaluation; they are not new trials."""
    return row.get('recovered_evaluation_kind', row['kind'])

def evaluation_status(row):
    return row['status'] + (' (cache finalization recovered; no rescore)' if row['kind']=='evaluation_recovery' else '')

def append(row):
    with (ROOT / '.ledger.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        with (ROOT / 'evaluation_history.jsonl').open('a') as f:
            f.write(json.dumps(clean_json(row), allow_nan=False) + '\n')
            f.flush();os.fsync(f.fileno())
    refresh()

def refresh():
    with (ROOT / '.report.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        _refresh()

def _research_metadata_paths():
    """One traversal for the three historical fit-metadata filename families."""
    names=('denoising.json','semantic.json','semantic_ridge.json')
    paths={name:[] for name in names}
    for directory,_,files in os.walk(ROOT,followlinks=False):
        for name in names:
            if name in files:paths[name].append(Path(directory)/name)
    return paths

def _refresh():
    rows = [json.loads(l) for l in (ROOT / 'evaluation_history.jsonl').read_text().splitlines()]
    current_path = ROOT / 'current_submission.json'
    current = json.loads(current_path.read_text()) if current_path.exists() else {'candidate_id':'B0-noeffect', 'state':'initial contract check passed'}
    config_path=ROOT/'candidates'/current['candidate_id']/'package/config.json'
    if not config_path.exists():config_path=Path('/workspace/submission/config.json')
    current_config=json.loads(config_path.read_text()) if config_path.exists() else {}
    unknown_parts=[]
    if current_config.get('semantic_encoder'):unknown_parts.append('neural semantic response prior')
    if current_config.get('semantic_ridge'):unknown_parts.append('GO-anchored semantic ridge residual')
    if current_config.get('go'):unknown_parts.append('GO-neighbor transfer')
    if current_config.get('unknown_direct'):unknown_parts.append('direct knockdown fallback')
    unknown_summary=', '.join(unknown_parts) if unknown_parts else 'sampled basal cells (no-effect fallback)'
    notes_path = ROOT / 'findings.md'
    notes = notes_path.read_text() if notes_path.exists() else 'No new scored experiment has completed yet. Baseline numbers are imported, not rerun.\n'
    next_path=ROOT/'next_hypotheses.md'
    next_hypotheses=next_path.read_text() if next_path.exists() else 'See the dated findings below.'
    table = ['| Candidate | Parent | k562 | jurkat | hct116 | hek293t | Mean of completed folds | Status |',
             '|---|---|---:|---:|---:|---:|---:|---|',
             '| B0-noeffect | — | 0 | 0 | 0 | 0 | 0 | supplied RESULTS.md |']
    ids = list(dict.fromkeys(r['candidate_id'] for r in rows if r['kind'] == 'dev_loco'))
    for cid in ids:
        rs = [r for r in rows if r['candidate_id'] == cid and r['kind'] == 'dev_loco']
        ds = {r['holdout_context']: r for r in rs}
        values = [f"{ds[c]['score']:.5f}" if c in ds and ds[c].get('score') is not None else '—' for c in ['k562','jurkat','hct116','hek293t']]
        scores = [r['score'] for r in ds.values() if r.get('score') is not None]
        mean = f'{sum(scores)/len(scores):.5f}' if scores else '—'
        table.append('| ' + ' | '.join([cid,rs[0].get('parent_candidate_id') or '—'] + values + [mean, ', '.join(sorted(set(r['status']+(' (verified score reuse)' if r.get('score_reuse') else '') for r in rs)))]) + ' |')
    matched_table=['| Supplemental matched-Q3 candidate | k562 | jurkat | hct116 | hek293t | Completed-fold mean | Status |','|---|---:|---:|---:|---:|---:|---|']
    for cid in dict.fromkeys(r['candidate_id'] for r in rows if evaluation_kind(r)=='matched_q3'):
        rs=[r for r in rows if r['candidate_id']==cid and evaluation_kind(r)=='matched_q3'];ds={r['holdout_context']:r for r in rs}
        values=[f"{ds[c]['score']:.5f}" if c in ds and ds[c].get('score') is not None else '—' for c in ['k562','jurkat','hct116','hek293t']]
        scores=[r['score'] for r in ds.values() if r.get('score') is not None]
        matched_table.append('| '+' | '.join([cid]+values+[f'{sum(scores)/len(scores):.5f}' if scores else '—',', '.join(sorted(set(evaluation_status(r) for r in rs)))])+' |')
    mixed_table=['| Supplemental mixed-Q3 candidate | k562 | jurkat | hct116 | hek293t | Completed-fold mean | Status |','|---|---:|---:|---:|---:|---:|---|']
    for cid in dict.fromkeys(r['candidate_id'] for r in rows if evaluation_kind(r)=='mixed_q3'):
        rs=[r for r in rows if r['candidate_id']==cid and evaluation_kind(r)=='mixed_q3'];ds={r['holdout_context']:r for r in rs}
        values=[f"{ds[c]['score']:.5f}" if c in ds and ds[c].get('score') is not None else '—' for c in ['k562','jurkat','hct116','hek293t']]
        scores=[r['score'] for r in ds.values() if r.get('score') is not None]
        mixed_table.append('| '+' | '.join([cid]+values+[f'{sum(scores)/len(scores):.5f}' if scores else '—',', '.join(sorted(set(evaluation_status(r) for r in rs)))])+' |')
    verifier_table=['| Supplied baseline | LB near | LB mid | LB far | Final near | Final mid | Final far | Final reward |',
                    '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['kind']!='verifier':continue
        values=[r['contexts'][c][key] for key in ['leaderboard_score','final_score'] for c in ['ctx_near','ctx_mid','ctx_far']]
        verifier_table.append('| '+r['candidate_id']+' | '+' | '.join(f'{x:.5f}' for x in values+[r['score']])+' |')
    history=[]
    for r in rows:
        if evaluation_kind(r) in ['dev_loco','matched_q3','mixed_q3'] and r['candidate_id'].startswith('C'):
            reuse=f" Score reused after exact output verification from {r['score_reuse']['reference_candidate']}; not an independent measurement." if r.get('score_reuse') else ''
            recovery=f" Recovery of an existing evaluation only; scorer_rerun=False. Original failure: `{r['recovery']['original_record_path']}`." if r['kind']=='evaluation_recovery' else ''
            history.append(f"- {r['utc_time']}: {r['candidate_id']} / {r['holdout_context']}: {evaluation_status(r)}; score={r.get('score')}; {r.get('failure_reason') or r.get('hypothesis','')}.{reuse}{recovery} Config: `{r.get('config_path')}`; report: `{r.get('report_path')}`.")
    pilot_table=['| Pilot / excluded outer context | Local-state relative MSE | Target-expression control | Pair-constant diagnostic | Decision |','|---|---:|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_pilot':
            m=r['validation_metrics']
            pilot_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {m['local_state_relative_mse']:.4f} | {m['target_expression_relative_mse']:.4f} | {m['pair_constant_relative_mse']:.4f} | {r['decision']} |")
    covariance_pilot_table=['| Covariance pilot / excluded outer context | Response-vector relative MSE | Best expression-matched target shuffle | Decision |','|---|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_covariance_pilot':
            m=r['validation_metrics']
            covariance_pilot_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {m['relative_mse']:.6f} | {m['best_shuffled_relative_mse']:.6f} | {r['decision']} |")
    qc_pilot_table=['| QC covariance pilot / excluded outer context | Original | Exact unadjusted | QC residualized | Best control | Decision |','|---|---:|---:|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_qc_covariance_pilot':
            if r['status']!='ok':
                qc_pilot_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | — | — | — | — | Failed: {r.get('failure_reason')} |")
                continue
            m=r['validation_metrics'];best=min(v for k,v in m.items() if k!='qc_full')
            qc_pilot_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {m['original']:.6f} | {m['exact_unadjusted']:.6f} | {m['qc_full']:.6f} | {best:.6f} | {r['decision']} |")
    mediation_table=['| Response-mediation pilot / excluded outer context | Mediation | Availability | Reversed sign | Best shuffled graph | Decision |','|---|---:|---:|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_response_mediation_pilot':
            if r['status']!='ok':
                mediation_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | — | — | — | — | Failed: {r.get('failure_reason')} |")
                continue
            m=r['validation_metrics'];best=min(v for k,v in m.items() if k.startswith('shuffle_'))
            mediation_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {m['mediation']:.6f} | {m['availability']:.6f} | {m['sign_reversed']:.6f} | {best:.6f} | {r['decision']} |")
    gene_slope_table=['| Strict gene-availability pilot / excluded outer context | Gene-specific | Global | Norm only | Best shuffled slopes | Decision |','|---|---:|---:|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_gene_specific_availability_pilot':
            if r['status']!='ok':
                gene_slope_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | — | — | — | — | Failed: {r.get('failure_reason')} |")
                continue
            m=r['validation_metrics'];best=min(v for k,v in m.items() if k.startswith('shuffle_'))
            gene_slope_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {m['gene_specific']:.6f} | {m['global']:.6f} | {m['norm_only']:.6f} | {best:.6f} | {r['decision']} |")
    context_dependency_table=['| Strict context-dependency pilot / excluded outer context | Source-specific gated | Shared residual gated | Swapped residual gated | Norm only | Decision |','|---|---:|---:|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_context_dependency_pilot':
            if r['status']!='ok':
                context_dependency_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | — | — | — | — | Failed: {r.get('failure_reason')} |")
                continue
            m=r['validation_metrics']
            context_dependency_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {m['source_gated']:.6f} | {m['shared_residual_gate']:.6f} | {m['swapped_residual_gate']:.6f} | {m['norm_only']:.6f} | {r['decision']} |")
    efficacy_table=['| Strict knockdown-efficacy pilot / excluded outer context | Efficacy | Expression only | Constant amplitude | Norm only | Best shuffled efficacy | Decision |','|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_knockdown_efficacy_pilot':
            if r['status']!='ok':
                efficacy_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | — | — | — | — | — | Failed: {r.get('failure_reason')} |")
                continue
            m=r['validation_metrics'];best=min(v for k,v in m.items() if k.startswith('shuffle_'))
            efficacy_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {m['efficacy']:.6f} | {m['expression']:.6f} | {m['constant']:.6f} | {m['norm_only']:.6f} | {best:.6f} | {r['decision']} |")
    signed_table=['| Signed availability pilot / excluded outer context | Signed | Nonnegative | Exponential | Norm only | Best shuffle | Decision |','|---|---:|---:|---:|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_signed_availability_pilot':
            if r['status']!='ok':
                signed_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | — | — | — | — | — | Failed: {r.get('failure_reason')} |")
                continue
            m=r['validation_metrics'];best=min(v for k,v in m.items() if k.startswith('shuffle_'))
            signed_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {m['signed']:.6f} | {m['nonnegative']:.6f} | {m['exponential']:.6f} | {m['norm_only']:.6f} | {best:.6f} | {r['decision']} |")
    anchor_table=['| GO-anchor attribution / excluded outer context | GO + dependency | Dependency alone | GO + constant | Constant alone |','|---|---:|---:|---:|---:|']
    for r in rows:
        if r['kind']=='source_GO_anchor_attribution':
            if r['status']!='ok':
                anchor_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | Failed: {r.get('failure_reason')} | — | — | — |")
                continue
            anchor_table.append('| '+r['candidate_id']+' / '+r['holdout_context']+' | '+' | '.join(f"{r['validation_metrics'][k]:.6f}" for k in ['GO_dependency','dependency_only','GO_constant','constant_only'])+' |')
    anchor_mix_table=['| GO-anchor mixture / excluded outer context | Learned mixture | Pure dependency | GO + dependency | Fixed half | Decision |','|---|---:|---:|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_GO_anchor_mixing':
            if r['status']!='ok':
                anchor_mix_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | Failed: {r.get('failure_reason')} | — | — | — | — |")
                continue
            anchor_mix_table.append('| '+r['candidate_id']+' / '+r['holdout_context']+' | '+' | '.join(f"{r['validation_metrics'][k]:.6f}" for k in ['learned','pure_dependency','GO_dependency','fixed_half'])+' | '+r['decision']+' |')
    rank_gate_table=['| Effect-rank pilot / excluded outer context | Basal-gated rho | Source rho | Best control rho | Relative rank MSE | Decision |','|---|---:|---:|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_effect_rank_pilot':
            if r['status']!='ok':
                rank_gate_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | Failed: {r.get('failure_reason')} | — | — | — | — |")
                continue
            rank_gate_table.append('| '+r['candidate_id']+' / '+r['holdout_context']+' | '+' | '.join(f"{r['validation_metrics'][k]:.6f}" for k in ['basal_spearman','source_spearman','best_control_spearman','relative_rank_MSE'])+' | '+r['decision']+' |')
    semantic_pilot_table=['| Semantic pilot / excluded outer context | Full-gene MSE relative to GO | Selected ridge | Decision |','|---|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_semantic_pilot':
            m=r['validation_metrics']
            semantic_pilot_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {m['full_gene_mse_relative_GO']:.6f} | {m['ridge']} | {r['decision']} |")
    modality_pilot_table=['| Semantic modality pilot / excluded outer context | All features | No ESM | No GO | No dependency | Constant residual |','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['kind']=='source_semantic_modality_pilot':
            m=r['validation_metrics']
            modality_pilot_table.append('| '+f"{r['candidate_id']} / {r['holdout_context']}"+' | '+' | '.join(f'{m[k]:.6f}' for k in ['all','no_ESM','no_GO','no_dependency','constant_residual'])+' |')
    pathway_pilot_table=['| Pathway pilot / excluded outer context | Pathway | Global SD | Collapsed local | Shuffled GO | Decision |','|---|---:|---:|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_pathway_context_pilot':
            m=r['validation_metrics']
            pathway_pilot_table.append('| '+f"{r['candidate_id']} / {r['holdout_context']}"+' | '+' | '.join(f'{m[k]:.6f}' for k in ['pathway','global_sd','collapsed_local','shuffled_GO'])+' | '+r['decision']+' |')
    batch_pilot_table=['| Batch-frequency pilot / source context | Relative split-half offset MSE | Decision |','|---|---:|---|']
    for r in rows:
        if r['kind']=='source_batch_frequency_pilot':
            batch_pilot_table.append(f"| {r['candidate_id']} / {r['source_context']} | {r['validation_metrics']['relative_split_mse']:.6f} | {r['decision']} |")
    joint_pilot_table=['| Joint-context pilot / excluded outer context | Joint relative MSE | Availability only | Covariance only | Decision |','|---|---:|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_joint_pilot':
            m=r['validation_metrics']
            joint_pilot_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {m['joint']:.6f} | {m['availability']:.6f} | {m['covariance']:.6f} | {r['decision']} |")
    amplitude_pilot_table=['| Amplitude pilot / excluded outer context | Strength-objective norm MSE | Strength-objective vector MSE | Vector-objective vector MSE | Decision |','|---|---:|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_amplitude_pilot':
            m=r['validation_metrics']
            amplitude_pilot_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {m['norm_mse']:.6f} | {m['strength_vector_mse']:.6f} | {m['vector_vector_mse']:.6f} | {r['decision']} |")
    transport_pilot_table=['| Transport pilot / excluded outer context | Symmetric map MSE | Whitening/recoloring MSE | Decision |','|---|---:|---:|---|']
    for r in rows:
        if r['kind']=='source_transport_pilot':
            m=r['validation_metrics']
            transport_pilot_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {m['symmetric']:.6f} | {m['whitening']:.6f} | {r['decision']} |")
    metrics=['des','pds','mae','pearson_delta','spearman_lfc','auprc_de','spearman_effect']
    audit_metric_table=['| Audit / candidate / fold | '+' | '.join(metrics)+' |','|---|'+'---:|'*len(metrics)]
    audit_rows={}
    for r in rows:
        if evaluation_kind(r) in ['matched_q3','mixed_q3'] and r['status']=='ok':
            audit_rows[(evaluation_kind(r),r['candidate_id'],r['holdout_context'])]=r
    for (view,cid,fold),r in audit_rows.items():
        values=r['normalised']
        audit_metric_table.append('| '+view+' / '+cid+' / '+fold+' | '+' | '.join(f'{values[m]:.4f}' for m in metrics)+' |')
    audit_context_summary='The context-specific strength diagnostic is registered in `matched_q3_context_analysis/specification.json` and awaits both completed models.'
    audit_summary_path=ROOT/'matched_q3_context_analysis/summary.json'
    if audit_summary_path.exists():
        analysis=json.loads(audit_summary_path.read_text());parts=[]
        for cid,result in analysis['context_variation'].items():
            point=result['point'];corr=point['context_rank_residual_correlation']
            parts.append(f"{cid}: centered within-context rank correlation {corr if corr is None else round(corr,4)}, residual MSE relative to context-invariant ordering {point['relative_rank_residual_mse']:.4f}.")
        audit_context_summary=' '.join(parts)+' Shared-target conditional intervals, six-metric GO/dependency strata and target-level outputs are in `matched_q3_context_analysis/summary.json`. '+analysis['limitations']
    metric_table=['| Candidate / fold | '+' | '.join(metrics)+' |','|---|'+'---:|'*len(metrics)]
    group_table=['| Candidate / fold | Group | Targets | Six-metric score | DES | PDS |','|---|---|---:|---:|---:|---:|']
    q3_table=['| Candidate / fold | Deliberately withheld targets | Six-metric score | DES | PDS | Pearson-delta |','|---|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['kind']!='dev_loco' or r['status']!='ok':continue
        values=r.get('normalised',{})
        if values:metric_table.append('| '+r['candidate_id']+' / '+r['holdout_context']+' | '+' | '.join(f'{values[m]:.4f}' if values.get(m) is not None else '—' for m in metrics)+' |')
        for category,groups in r.get('groups',{}).items():
            for name,g in groups.items():
                group_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {category}: {name} | {g['n_perturbations']} | {g['score']:.4f} | {g['normalised']['des']:.4f} | {g['normalised']['pds']:.4f} |")
                if category=='q3_design' and name=='deliberately_withheld':
                    q3_table.append(f"| {r['candidate_id']} / {r['holdout_context']} | {g['n_perturbations']} | {g['score']:.4f} | {g['normalised']['des']:.4f} | {g['normalised']['pds']:.4f} | {g['normalised']['pearson_delta']:.4f} |")
    gene_table=['| Candidate / fold | Gene-set category | Real DE pairs | Recall | Signed recall | Observed DE precision |','|---|---|---:|---:|---:|---:|']
    for p in sorted((ROOT/'runs').glob('*/*/gene_set_analysis.json')):
        a=json.loads(p.read_text())
        for name,g in a['summary'].items():
            rec='—' if g['micro_recall'] is None else f"{g['micro_recall']:.4f}"
            signed='—' if g['micro_signed_recall'] is None else f"{g['micro_signed_recall']:.4f}"
            prec='—' if g.get('observed_de_precision') is None else f"{g['observed_de_precision']:.4f}"
            gene_table.append(f"| {a['candidate']} / {a['holdout']} | {name} | {g['n_real_de']} | {rec} | {signed} | {prec} |")
    research_metadata_paths=_research_metadata_paths()
    gpu_fits=[json.loads(p.read_text()) for p in research_metadata_paths['denoising.json']]
    gpu_seconds=sum(x['seconds'] for x in gpu_fits)
    gpu_peak=max([x['gpu_peak_allocated_gib'] for x in gpu_fits] or [0])
    basal_fits=[json.loads(p.read_text()) for p in (ROOT/'basal_decoders').glob('*/metadata.json')]
    basal_seconds=sum(x['seconds'] for x in basal_fits)
    semantic_fits=[json.loads(p.read_text()) for p in research_metadata_paths['semantic.json']]
    semantic_seconds=sum(x.get('seconds',0) for x in semantic_fits)
    semantic_peak=max([x.get('gpu_peak_allocated_gib',0) for x in semantic_fits] or [0])
    covariance_paths=list(ROOT.glob('covariance_preparation/*/pilot.json'))+list(ROOT.glob('covariance_factor_preparation/*/pilot.json'))+list(ROOT.glob('runs/*/*/covariance_training/pilot.json'))+list(ROOT.glob('candidates/*/covariance_training/pilot.json'))
    covariance_fits={file_hash(p):json.loads(p.read_text()) for p in covariance_paths}
    covariance_seconds=sum(x['seconds'] for x in covariance_fits.values())
    covariance_peak=max([x.get('gpu_peak_allocated_gib',0) for x in covariance_fits.values()] or [0])
    joint_paths=list(ROOT.glob('joint_context_preparation/*/pilot.json'))+list(ROOT.glob('*/joint_context_training/pilot.json'))+list(ROOT.glob('runs/*/*/joint_context_training/pilot.json'))+list(ROOT.glob('candidates/*/joint_context_training/pilot.json'))
    joint_fits={file_hash(p):json.loads(p.read_text()) for p in joint_paths}
    joint_seconds=sum(x.get('seconds',0) for x in joint_fits.values());joint_peak=max([x.get('gpu_peak_allocated_gib',0) for x in joint_fits.values()] or [0])
    amplitude_paths=list(ROOT.glob('*/global_amplitude_training/fit.json'))+list(ROOT.glob('runs/*/*/global_amplitude_training/fit.json'))+list(ROOT.glob('candidates/*/global_amplitude_training/fit.json'))
    amplitude_fits={file_hash(p):json.loads(p.read_text()) for p in amplitude_paths}
    amplitude_seconds=sum(x.get('seconds',0) for x in amplitude_fits.values())
    ridge_fits={file_hash(p):json.loads(p.read_text()) for p in research_metadata_paths['semantic_ridge.json']}
    ridge_seconds=sum(x.get('seconds',0) for x in ridge_fits.values());ridge_peak=max([x.get('gpu_peak_allocated_gib',0) for x in ridge_fits.values()] or [0])
    gating_table=['| Fold / group | Targets | Median real DE | Median predicted DE | AUROC (>=10 real DE) | AUROC (>=100 real DE) |','|---|---:|---:|---:|---:|---:|']
    for p in sorted((ROOT/'runs'/current.get('candidate_id','')).glob('*/effect_gating_analysis.json')):
        a=json.loads(p.read_text())
        for name,g in a['summary'].items():
            auc=g['thresholds']['10']['auroc_pred_de_count'];auc='—' if auc is None else f'{auc:.3f}'
            auc100=g['thresholds']['100']['auroc_pred_de_count'];auc100='—' if auc100 is None else f'{auc100:.3f}'
            gating_table.append(f"| {a['holdout']} / {name} | {g['n']} | {g['median_real_de']:.1f} | {g['median_pred_de']:.1f} | {auc} | {auc100} |")
    folds=['k562','jurkat','hct116','hek293t'];effect_summaries=[];gene_summaries=[]
    for c in folds:
        folder=ROOT/'runs'/current.get('candidate_id','')/c
        ep=folder/'effect_gating_analysis.json';gp=folder/'gene_set_analysis.json'
        if ep.exists():effect_summaries.append(json.loads(ep.read_text())['summary']['all'])
        if gp.exists():gene_summaries.append(json.loads(gp.read_text()))
    scientific_summary=''
    if len(effect_summaries)==4:
        aucs=' / '.join('undefined' if g['thresholds']['100']['auroc_pred_de_count'] is None else f"{g['thresholds']['100']['auroc_pred_de_count']:.3f}" for g in effect_summaries)
        ratios=' / '.join(f"{g['median_pred_de']:.1f} vs {g['median_real_de']:.1f}" for g in effect_summaries)
        scientific_summary+=f'**Q1.** In K562 / Jurkat / HCT116 / HEK293T order, the current model ranks targets with at least 100 observed DE genes at AUROC {aucs}. Predicted versus observed median DE counts are {ratios}. Ranking strong effects and calibrating their absolute size are distinct: the model still overcalls many effects, especially on the Orion development panels. These counts depend on unequal prediction/response cell numbers.\n\n'
    if len(gene_summaries)==4:
        core=' / '.join(f"{100*g['summary']['conserved']['micro_signed_recall']:.1f}%" for g in gene_summaries)
        specific=' / '.join(f"{100*g['summary']['context_specific']['micro_signed_recall']:.1f}%" for g in gene_summaries)
        reversed_n=sum(g['summary']['direction_reversed']['n_real_de'] for g in gene_summaries)
        reversed_hit=sum(g['summary']['direction_reversed']['n_correct_direction'] for g in gene_summaries)
        precision=' / '.join(f"{100*g['overall']['observed_de_precision']:.1f}%" for g in gene_summaries)
        scientific_summary+=f'**Q2.** Signed recall is {core} for training-conserved DE pairs and {specific} for observed context-specific pairs, in the same fold order. Overall observed DE precision is {precision}; high recall alone therefore overstates reconstruction quality. The model gets {reversed_hit} of {reversed_n} observed source-conserved direction reversals correct. Source significance and held-context DE use different tests, so these categories also reflect detection power.\n\n'
    scientific_summary+='**Q3.** The fixed all-context target holdout is the relevant unseen-target evidence. Conservative GO transfer averages 0.04390 on its six-metric subgroup score versus 0.03155 for direct knockdown alone. Constant GO amplification reaches 0.05096 but substantially regresses on K562. The neural ESM/GO prior averages 0.04558, with a conditional paired gain interval spanning zero against conservative GO. These subgroup scores exclude global effect-size rank and are not comparable numerically to the seven-metric full-fold score. Current deployment behavior is stated above; experimental priors are integrated only through a separate full-model evaluation.\n'
    ridge_q3={r['holdout_context']:r['groups']['q3_design']['deliberately_withheld']['score'] for r in rows if r['candidate_id']=='C33-q3-semantic-ridge' and r['kind']=='dev_loco' and r['status']=='ok'}
    if len(ridge_q3)==4:
        scientific_summary+=f"\nThe GO-anchored linear semantic residual has completed all four Q3 folds: {' / '.join(f'{ridge_q3[c]:.5f}' for c in folds)}, mean {sum(ridge_q3.values())/4:.5f}. "
        comparison=ROOT/'runs/C33-q3-semantic-ridge/q3_paired_bootstrap_vs_C05-q3-go.json'
        if comparison.exists():
            try:
                interval=json.loads(comparison.read_text())['mean_difference_quantiles_025_50_975']
                scientific_summary+=f'Its conditional paired mean gain interval against conservative GO is [{interval[0]:.6f}, {interval[2]:.6f}]. '
            except json.JSONDecodeError:pass
        scientific_summary+='This remains a source-prior experiment until integrated and evaluated as a complete model.\n'
    comparison=ROOT/'runs/C54-batch-joint-dependency-weight/paired_bootstrap_vs_C51-batch-joint-semantic.json'
    if current.get('candidate_id')=='C54-batch-joint-dependency-weight' and comparison.exists():
        ci=json.loads(comparison.read_text())['mean_difference_quantiles_025_50_975']
        published_loco+=f"The increment over C51 is only 0.00000180621, with conditional paired interval [{ci[0]:.8f}, {ci[2]:.8f}]. Only K562 changes; the other three folds have verified identical outputs and reused scores. All four point scores still exceed supplied B1. This tiny development increment is uncertain and is not evidence of improved hidden-context performance.\n"
        published_loco+="The four-context refit rejects the dependency extension. Its learned arrays are byte-identical to C51 and the only inference-code addition is inactive. Therefore the published full model predicts the same responses as C51 under the same inputs/runtime; the higher LOCO configuration score does not change its expected hidden reward. Structural proof: `candidates/C54-batch-joint-dependency-weight/full_model_equivalence_to_C51.json`.\n"
    body = f'''# Research report

<!-- renderer-sha256: {RENDERER_SHA256} -->

## Current best candidate
Published package: `{current.get('candidate_id')}`. Snapshot SHA-256: `{current.get('submission_sha256','pending')}`.
Published UTC: {current.get('utc_time','initialization')}. State: {current.get('state','published')}.
No new isolated-verifier scores are available. Baseline B1 final reward is 0.10316 (near 0.14967 / mid 0.11785 / far 0.04195); these are supplied results, not measurements of a new model.

The published model uses `{current_config.get('transport','unknown')}` cell transport, source batch adjustment `{current_config.get('batch_corrected',False)}`, and basal-dependent source weighting `{current_config.get('source_mixture',False)}`. Its current unseen-target behavior is: **{unknown_summary}**. Separate Q3 experiments below are development evidence and may not yet be integrated into this publication. Full-fold LOCO has far fewer naturally unseen targets than the test request design, so its mean alone understates the importance of Q3. Composition experiments must pass the same package and fold checks before adoption.

## What the evidence supports
{scientific_summary}

## Model, data, training, reproducibility
All inputs are mounted release v1; network access is not used. Full source pseudobulks train response tables; LOCO excludes all perturbation data from the held context. Basal cells are allowed at inference. Each evaluation archives its package, configuration, checksums, logs, and per-target results under `runs/`. Seeds: 20261021 for development, request seeds for cell sampling. The initial B1 is built by `python initial_b1/build_table.py --data /workspace/data --contexts k562 jurkat hct116 hek293t`. The frozen SE encoder is unchanged. Initial statistical models do not use it.
`src/build_model.py` fits tables and `src/predict.py` maps basal cells to counts. `run_experiment.py` builds each fold, runs the relocated contract checker, invokes infer.sh, and scores with unchanged evaluation/cellscore.py, then appends the ledger even on failure. `record.py` regenerates this report. Initial B0 and B1 are staging milestones; their supplied scores are never recomputed for confirmation.

## Candidate table and baselines on the same folds
The chronological table includes every scored candidate, even if unpublished. A partial-fold mean is not comparable to a complete four-fold mean.

![LOCO fold scores and gene-set recovery](figures/loco_and_gene_sets.png)
Figure data, snapshot hash, and exact candidate labels are archived in figures/figure_metadata.json. Both panels use the publication when its gene-set diagnostics are complete; the right panel falls back to the explicitly labelled C01 otherwise. Recall is shown with observed DE precision so that excess predicted effects remain visible. The tables below are refreshed after every evaluation.

{chr(10).join(table)}

Baseline verifier final rewards: B0 0; B1 0.10316; B1g 0.10223; B2 0.04620. B2's missing Orion folds remain missing. Full per-metric baseline records are in evaluation_history.jsonl.

The leaderboard and final subsets are separate scorer runs. Only the supplied baselines have isolated-verifier results; no new candidate has a measured near/mid/far score.

{chr(10).join(verifier_table)}

## Current ranked next hypotheses
{next_hypotheses}

## Findings by question, ablations, and chronological error analysis
Earlier plans in this chronological record describe what was pending at that point; the current queue and priorities are above.
{notes}

## Source-only pilot validation
These rows are internal target-disjoint validation experiments, not outer-context cell-eval scores. A pair-constant diagnostic uses only training targets in known source pairs and is never a deployable context lookup. Earlier pilots remain documented in the chronological findings and their archived preparation directories.

{chr(10).join(pilot_table)}

The following pilots use response-vector squared error, a different objective from log-norm-ratio error above. Their target-shuffle controls preserve source-pair changes and expression bins while disrupting target-specific covariance identity.

{chr(10).join(covariance_pilot_table)}

The QC covariance pilot keeps the original response basis, source banks and target split. It regresses within-batch log library size and detected-gene count from basal coordinates, then compares against unadjusted exact covariance, variance-only models and three within-batch shuffled-covariate controls. These are source-only response losses; depth/complexity may contain biology, so removal is not assumed beneficial.

{chr(10).join(qc_pilot_table)}

The response-mediation pilot uses source intervention responses as a signed propagation heuristic, modulated by query/source basal mediator expression. Validation-target interventions are excluded from every graph. Shuffled graph rows, reversed sign and diagonal availability are controls; total effects are not assumed to identify structural regulatory edges.

{chr(10).join(mediation_table)}

Gene-specific availability exponents are tested with an entire inner query context excluded from coefficient fitting, in addition to target holdout. The same strict split fits the global exponent control. Shuffled slopes and norm-only adjustments test gene identity and response direction.

{chr(10).join(gene_slope_table)}

The context-dependency residual pilot excludes both the inner query response context and validation-target interventions from prior fitting. Source coefficients shrink toward a pooled dependency-only model. Availability gates use only query basal means and a source-fitted exponent. Swapping source residual assignments and sharing a pooled residual test whether context-specific loadings add information. Losses are relative to the pooled ridge prior; GO-only and pooled-availability controls are also archived.

{chr(10).join(context_dependency_table)}

The knockdown-efficacy pilot uses observed direct source knockdown only as a seen-target input. The query context supplies basal expression only; its responses and all validation targets are excluded from coefficient and reference-efficiency fitting. Expression-only, constant-amplitude, shuffled-efficacy and norm-only controls share the strict split. This is not an unseen-target experiment.

{chr(10).join(efficacy_table)}

The effect-rank pilot changes the source-only objective to percentile ordering of full-source z-significant-gene counts. Basal target-expression contrasts must improve ranking beyond source target ranks, refitted shrinkage and expression-matched shuffles. An entire inner response context and validation targets are excluded from coefficient fitting; donor responses remain available because this is seen-target transfer. Source z-count is a sampling-dependent proxy, not the official cell-eval count.

{chr(10).join(rank_gate_table)}

Signed availability tests a linear basal-ratio gain that may change regulatory sign, using the same strict inner-context and target split. A separately fitted nonnegative linear map, the existing exponential gene map, global scaling, shuffled slopes and a norm-only control distinguish useful reversals from generic scaling. Actual sign-change counts are archived separately from response losses.

{chr(10).join(signed_table)}

The joint-context pilot fits availability and covariance strengths on the same source training targets. The basis and validation masks are fixed, direct target coordinates are excluded, and each mechanism alone is a separately fitted control. These are source response-vector losses, not official LOCO scores.

{chr(10).join(joint_pilot_table)}

The global-amplitude pilot uses one context-wide basal-SD contrast. Its two objectives target different errors; no target-local pathway information is claimed.

{chr(10).join(amplitude_pilot_table)}

The symmetric transport pilot changes only the covariance-matching map, retaining the fixed source basis, split and coefficient-fitting rule.

{chr(10).join(transport_pilot_table)}

GO-anchored semantic residuals preserve the baseline response outside a source-trained response basis. Their ridge grid is selected on internal source-target validation; these are not outer-context results.

{chr(10).join(semantic_pilot_table)}

Source-only semantic modality attribution (same basis and target split; independently selected fixed-grid ridge strengths, no outer scores):

{chr(10).join(modality_pilot_table)}

The GO-anchor diagnostic refits the dependency-only or constant program on full responses after removing the GO response prior, on the exact same source target split and basis. Losses are relative to GO alone. It isolates the response anchor rather than the GO feature modality; it creates no independent outer-context evidence.

{chr(10).join(anchor_table)}

The follow-up anchor mixture fixes ridge .1 and fits one coefficient between the refitted dependency program and GO-plus-dependency model on training targets only. Both endpoints and a fixed half mixture are controls. Full-gene sufficient statistics and explicit checks use float64. This remains a prior experiment without a context gate.

{chr(10).join(anchor_mix_table)}

Source-only pathway amplitude test with both inner query context and target holdout:

{chr(10).join(pathway_pilot_table)}

Control-offset estimation pilots (indexed by individual source context, not an outer holdout; only batch metadata and control offsets):

{chr(10).join(batch_pilot_table)}

## Per-metric comparison on unchanged folds
All values below are normalized by the scorer against no effect; missing values remain missing.

{chr(10).join(metric_table)}

## Per-stratum scores
These are six-metric scores, excluding global effect-size rank correlation. The detailed raw values and the remaining metrics are retained in each scorer report and the ledger.

{chr(10).join(group_table)}

## Q1 effect-existence calibration of the current publication
DE count is an observed, detection-power-dependent proxy for responsiveness. These diagnostics use existing official outputs without rescoring. The archive also reports thresholds of 1 and 100 DE genes, sensitivity, specificity, and the largest missed or unsupported effects by training-defined stratum.

{chr(10).join(gating_table)}

![Effect-strength calibration](figures/effect_calibration.png)
The diagonal marks equal observed and predicted DE counts. Figure metadata identifies the publication and snapshot when rendered; DE counts depend on detection power.

## Q2 conserved and context-specific DE gene sets
Post-hoc analysis of completed scored outputs. Conserved means significant with a consistent direction in at least two training contexts, no opposite training direction, and significant in the held context with that same direction. Context-specific means held-context significant with no significant training response despite measurement in at least two contexts. Source significance uses |z| > 3 and held significance uses cell-eval FDR < .05; unequal power and assay panels are material limitations. These recall values are diagnostic, not additional reward metrics.

{chr(10).join(gene_table)}

## Q3 never-seen targets on the fixed development holdout
The same response-free hash-selected set of 1,785 targets is excluded from every source context in these experiments. It covers 37 / 34 / 28 / 25 requests in K562 / Jurkat / HCT116 / HEK293T. Features from ESM/GO and allowed training-line dependency priors remain available, but response labels do not. These six-metric subgroup scores exclude global effect-size rank and retain the full-fold real-response PDS competitors. They are not fresh self-contained subset scorer runs. Naturally unseen targets are kept separate in the detailed table above. A high overall fold score can coexist with a worse deliberately-withheld score, as C13 K562 demonstrates.

{chr(10).join(q3_table)}

## Supplemental matched-target Q3 audit
The specification in `matched_q3/specification.json` fixes the same 80 withheld genes across all four training contexts using cell-count availability and a response-free hash. They are disjoint from all original development requests and the original Q3 exclusion set. Each future audit fit excludes all 80 source responses; fresh source tables and response bases are required. It uses a self-contained 80-target seven-metric score and a newly computed no-effect normalization for that competitor set. These scores are separate from unchanged original LOCO and are never publication criteria by themselves. Common-source availability and prior architecture development limit independence; see the specification for details.

{chr(10).join(matched_table)}

The separate `mixed_q3/specification.json` retains those 80 genes and adds 220 source-measured targets per context, selected from original development requests by availability and a fixed hash. This was specified after C45 revealed a six-metric versus global-ranking tradeoff. It uses all seven metrics on 300 competitors and fresh no-effect normalization. The original and pure-80 audits remain unchanged. C49 must reproduce C48 seen-target counts exactly before scoring. Mixed-audit scores also do not replace original LOCO publication criteria.

{chr(10).join(mixed_table)}

The following normalized metrics are for their distinct audit views. Recovery events resolve the original evaluation and are shown once here; all original failure and recovery rows remain in the chronological record.

{chr(10).join(audit_metric_table)}

{audit_context_summary}

![Matched Q3 and context-specific strength](figures/matched_q3.png)
This supplemental figure compares C46 and C47 with standard source batch adjustment. It is not a score for the current frequency-corrected publication. Intervals condition on shared targets and fixed DE tests.

## Chronological evaluation record
{chr(10).join(history) or 'No new evaluations completed.'}

## Compute use
Allocation: exactly one H100 80 GB GPU, 22 CPU cores, 224 GiB RAM. Two evaluator processes each use up to 20 threads on the same 22-core affinity set; preparation jobs share that allocation. Statistical inference and cell-eval are CPU work. Per-evaluation wall time is recorded in the ledger. Recorded low-rank GPU fits: {len(gpu_fits)}; summed fit wall time {gpu_seconds:.1f} seconds; peak allocated GPU memory {gpu_peak:.2f} GiB. Basal-only decoder preparation: {len(basal_fits)} context fits, {basal_seconds:.1f} seconds including data loading and validation. SE encoding probes record runtime separately in encoder_probe/result.json. These sums include preparation experiments, not just published models, and are not total end-to-end research wall time.

Neural target-encoder fits recorded so far: {len(semantic_fits)}, summed fit/preparation wall time {semantic_seconds:.1f} seconds, peak allocated GPU memory {semantic_peak:.2f} GiB. Fixed gene-feature preparation is separately recorded in semantic_features/features.json. The optimized SE loader's controlled parity test is in encoder_loader_parity.json; its seeded 64-cell probe used 42.95 seconds and 4.33 GiB peak allocated GPU memory.

Unique recorded covariance pilots/fits: {len(covariance_fits)}, summed fit wall time {covariance_seconds:.1f} seconds, peak allocated GPU memory {covariance_peak:.2f} GiB. Identical copied pilot metadata are counted once. Closed-form covariance coefficients have no iterative optimizer state; response bases, learned covariance factors, sufficient statistics, validation membership and coefficient curves are retained. Scalar gene-availability fits retain bounded-optimizer results; explicitly labeled deterministic replays recover omitted statistics for earlier executions. Future fold evaluations score the exact relocated-check output, saving duplicate inference without changing the scorer.

Unique recorded joint-context fits/pilots: {len(joint_fits)}, {joint_seconds:.1f} seconds summed wall time, peak allocated GPU memory {joint_peak:.2f} GiB. Generic global-amplitude fits: {len(amplitude_fits)}, {amplitude_seconds:.1f} CPU fit seconds. Semantic ridge fits: {len(ridge_fits)}, {ridge_seconds:.1f} seconds summed wall time, peak allocated GPU memory {ridge_peak:.2f} GiB. Identical copied metadata are counted once; these totals can overlap whole-run evaluation wall times and must not be added to them as elapsed experiment time. Exploratory pilot times and engineering failures also remain in their individual records.

## Limitations
Only four training contexts constrain identifiable context interactions. LOCO hyperparameter selection can overfit these contexts. Near/mid/far test responses are inaccessible; no claim of improved test reward is possible from LOCO alone. Early candidates do not model unseen targets or cell-state-dependent response variability; Q3 requires a separate target-holdout experiment. Per-stratum means use six per-target metrics, excluding the global effect-rank metric, as specified by the scorer.
'''
    tmp = ROOT / '.research_report.tmp'
    tmp.write_text(body)
    tmp.replace(ROOT / 'research_report.md')

if __name__ == '__main__':
    refresh()
