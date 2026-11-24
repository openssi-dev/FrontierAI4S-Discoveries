"""Portable graph reranking with fixed candidate-size-specific compatibility scores."""
from pathlib import Path
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
import hashlib,json,sys,time
import numpy as np
import torch
from rdkit import Chem
sys.path.insert(0,str(Path(__file__).resolve().parent/'vendor'))
from graph_fragment_features import encode
from safe_graph_fragment_features import generate
from graph_fragment_model import CompatibilityModel
from structure_context_features import structure_context
def initialize(queries,small_features):
 global QUERIES,SMALL_FEATURES
 QUERIES=queries;SMALL_FEATURES=small_features
def worker(task):
 smiles,requests=task;mol=Chem.MolFromSmiles(smiles);large=mol is not None and mol.GetNumHeavyAtoms()>50;values,stats=generate(smiles);features=[];valid=[];context=structure_context(smiles) if SMALL_FEATURES==98 and not large else np.zeros(8,np.float32)
 for row,column in requests:
  x,available,_=encode(QUERIES[row],values);features.append(np.concatenate([x,context]) if SMALL_FEATURES==98 else x);valid.append(available)
 return np.asarray(requests,np.int32),np.stack(features),np.array(valid,bool),stats,large
def rerank(queries, pools, base_scores, base_rankings, configuration, root):
    cross_scores = np.zeros((len(queries), 8), np.float32)
    cross_report = None
    start = time.monotonic()
    root = Path(root)
    asset = configuration['asset']
    checkpoint = root / asset['path']
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == asset['sha256']
    assert configuration['k'] == 8 and configuration['coefficient'] == 0.01 and (configuration['domain'] in ['outside', 'all'])
    assert configuration['max_heavy_atoms'] == 90 and configuration['large_threshold'] == 50
    mode = configuration['large_mode']
    assert mode in ['zeroshot', 'specialist', 'raw_coverage']
    if mode == 'specialist':
        large_asset = configuration['large_asset']
        large_checkpoint = root / large_asset['path']
        assert hashlib.sha256(large_checkpoint.read_bytes()).hexdigest() == large_asset['sha256']
    small_features = configuration.get('small_features', 90)
    assert small_features in [90, 98]
    if small_features == 98:
        descriptor = configuration['structure_context_asset']
        assert hashlib.sha256((root / descriptor['path']).read_bytes()).hexdigest() == descriptor['sha256']
    direct_scores = np.zeros((len(queries), 8), np.float32)
    direct_report = None
    cnn_scores = np.zeros((len(queries), 8), np.float32)
    cnn_report = None
    selected = []
    positions = []
    tasks = defaultdict(list)
    output = [list(r) for r in base_rankings]
    all_positions = np.full((len(queries), 8), -1, np.int32)
    all_scores = np.zeros((len(queries), 8), np.float32)
    all_usable = np.zeros((len(queries), 8), bool)
    for i, q in enumerate(queries):
        candidates = pools[q['candidate_pool_id']]
        order = sorted(range(len(candidates)), key=lambda j: (-float(base_scores[i, j]), candidates[j]['candidate_id']))
        assert [candidates[j]['candidate_id'] for j in order] == base_rankings[i]
        known = q['adduct'] == '[M+H]+' and q['instrument_type'] in ['Orbitrap', 'QTOF'] and (q['collision_energy'] is not None)
        if known and configuration['domain'] == 'outside':
            continue
        row = len(selected)
        selected.append(i)
        pos = np.full(8, -1, np.int32)
        pos[:min(8, len(order))] = order[:8]
        positions.append(pos)
        for column, j in enumerate(order[:8]):
            tasks[candidates[j]['smiles']].append((row, column))
    active = [queries[i] for i in selected]
    features = np.zeros((len(selected), 8, small_features), np.float32)
    usable = np.zeros((len(selected), 8), bool)
    large = np.zeros((len(selected), 8), bool)
    reasons = Counter()
    worker_seconds = 0.0
    if selected:
        positions = np.stack(positions)
        with ProcessPoolExecutor(max_workers=configuration['workers'], initializer=initialize, initargs=(active, small_features)) as ex:
            for n, (rc, x, valid, stats, is_large) in enumerate(ex.map(worker, sorted(tasks.items()), chunksize=1)):
                features[rc[:, 0], rc[:, 1]] = x
                usable[rc[:, 0], rc[:, 1]] = valid
                large[rc[:, 0], rc[:, 1]] = is_large
                worker_seconds += stats['seconds']
                reasons['available' if stats['available'] else stats.get('reason', 'unavailable')] += 1
                if n % 2048 == 2047:
                    print(json.dumps(dict(event='graph_rerank', structures=n + 1, total=len(tasks), elapsed_seconds=time.monotonic() - start)), flush=True)
        torch.set_num_threads(2)

        def predict(path):
            state = torch.load(path, map_location='cpu', weights_only=False)
            head = CompatibilityModel(**state['model_config']).eval()
            head.load_state_dict(state['state_dict'], strict=True)
            dimensions = state['model_config']['features']
            assert dimensions in [90, small_features]
            flat = torch.from_numpy(np.ascontiguousarray(features[:, :, :dimensions]).reshape(-1, dimensions))
            with torch.inference_mode():
                return torch.cat([head(flat[b:b + 4096]).sigmoid() - 0.5 for b in range(0, len(flat), 4096)]).numpy().reshape(len(selected), 8)
        prediction = predict(checkpoint)
        if mode == 'specialist':
            other = predict(large_checkpoint)
            prediction[large] = other[large]
        elif mode == 'raw_coverage':
            prediction[large] = features[:, :, 69][large] - 0.5
        specialist = configuration.get('sodium_specialist')
        if specialist is not None:
            assert specialist['extra_features'] == 63 and specialist['extra_feature_mode'] == 'train_mean'
            sodium = np.array([q['adduct'] == '[M+Na]+' for q in active])[:, None]
            for size, dimensions in [('small', small_features), ('large', 90)]:
                item = specialist[size + '_asset']
                path = root / item['path']
                assert hashlib.sha256(path.read_bytes()).hexdigest() == item['sha256']
                state = torch.load(path, map_location='cpu', weights_only=False)
                assert state['model_config']['features'] == dimensions + 63
                head = CompatibilityModel(**state['model_config']).eval()
                head.load_state_dict(state['state_dict'], strict=True)
                assert torch.count_nonzero(head.net[0].weight[:, dimensions:]) == 0
                extended = np.empty((len(selected), 8, dimensions + 63), np.float32)
                extended[:, :, :dimensions] = features[:, :, :dimensions]
                extended[:, :, dimensions:] = state['state_dict']['mean'][dimensions:].numpy()
                flat = torch.from_numpy(np.ascontiguousarray(extended).reshape(-1, dimensions + 63))
                with torch.inference_mode():
                    other = torch.cat([head(flat[b:b + 4096]).sigmoid() - 0.5 for b in range(0, len(flat), 4096)]).numpy().reshape(len(selected), 8)
                mask = sodium & usable & (large if size == 'large' else ~large)
                prediction[mask] = other[mask]
        prediction[~usable] = 0
        assert np.isfinite(prediction).all() and np.abs(prediction).max() <= 0.5
        if configuration.get('direct_forward') is not None:
            from direct_forward_runtime import score as direct_forward_score
            all_positions[selected] = positions
            direct_scores, direct_report = direct_forward_score(queries, pools, all_positions, configuration['direct_forward'], root)
        if configuration.get('binned_inverse') is not None:
            from binned_inverse_runtime import score as binned_inverse_score
            all_positions[selected] = positions
            cnn_scores, cnn_report = binned_inverse_score(queries, pools, all_positions, configuration['binned_inverse'], root)
        if configuration.get('cross_attention') is not None:
            from graph_peak_cross_runtime import score as cross_attention_score
            cross_scores, cross_report = cross_attention_score(queries, pools, all_positions, configuration['cross_attention'], root)
        for row, i in enumerate(selected):
            q = queries[i]
            cs = pools[q['candidate_pool_id']]
            chosen = positions[row][positions[row] >= 0].tolist()
            value = base_scores[i, chosen] + np.float32(0.01) * prediction[row, :len(chosen)]
            value = value + np.float32(0.03125) * direct_scores[i, :len(chosen)] if configuration.get('direct_forward') is not None else value
            value = value + np.float32(0.03125) * cnn_scores[i, :len(chosen)] if configuration.get('binned_inverse') is not None else value
            value = value + np.float32(0.03125) * cross_scores[i, :len(chosen)] if configuration.get('cross_attention') is not None else value
            first = [cs[chosen[j]]['candidate_id'] for j in sorted(range(len(chosen)), key=lambda j: (-float(value[j]), cs[chosen[j]]['candidate_id']))]
            output[i] = first + base_rankings[i][len(chosen):]
        all_positions[selected] = positions
        all_scores[selected] = prediction
        all_usable[selected] = usable
    if configuration.get('global_dual') is not None:
        if configuration['global_dual']['architecture'] == 'graph_peak_dual_split/v1':
            from graph_peak_dual_split_runtime import score as global_dual_score, outside as global_dual_outside
        elif configuration['global_dual']['architecture'] == 'graph_peak_dual_wide/v1':
            from graph_peak_dual_wide_runtime import score as global_dual_score, outside as global_dual_outside
        elif configuration['global_dual']['architecture'] == 'graph_peak_dual_mean/v1':
            from graph_peak_dual_mean_runtime import score as global_dual_score, outside as global_dual_outside
        elif configuration['global_dual']['architecture'] == 'graph_peak_global_local/v1':
            from graph_peak_global_local_runtime import score as global_dual_score, outside as global_dual_outside
        elif configuration['global_dual']['architecture'] == 'graph_peak_late/v1':
            from graph_peak_late_runtime import score as global_dual_score, outside as global_dual_outside
        else:
            assert configuration['global_dual']['architecture'] == 'graph_peak_dual/v1'
            from graph_peak_dual_runtime import score as global_dual_score, outside as global_dual_outside
        dual_scores, dual_report = global_dual_score(queries, pools, configuration['global_dual'], root)
        assert dual_scores.shape == base_scores.shape
        for i, q in enumerate(queries):
            if not global_dual_outside(q):
                assert np.count_nonzero(dual_scores[i]) == 0
                continue
            cs = pools[q['candidate_pool_id']]
            n = len(cs)
            chosen = all_positions[i][all_positions[i] >= 0].tolist()
            value = base_scores[i, :n].copy()
            retained = base_scores[i, chosen] + np.float32(0.01) * all_scores[i, :len(chosen)]
            retained = retained + np.float32(0.03125) * direct_scores[i, :len(chosen)] if configuration.get('direct_forward') is not None else retained
            retained = retained + np.float32(0.03125) * cnn_scores[i, :len(chosen)] if configuration.get('binned_inverse') is not None else retained
            retained = retained + np.float32(0.03125) * cross_scores[i, :len(chosen)] if configuration.get('cross_attention') is not None else retained
            value[chosen] = retained
            value = value + np.float32(0.125) * dual_scores[i, :n]
            output[i] = [cs[j]['candidate_id'] for j in sorted(range(n), key=lambda j: (-float(value[j]), cs[j]['candidate_id']))]
    details = dict(positions=all_positions, scores=all_scores, usable=all_usable, report=dict(queries=len(queries), outside_queries=sum((not (q['adduct'] == '[M+H]+' and q['instrument_type'] in ['Orbitrap', 'QTOF'] and (q['collision_energy'] is not None)) for q in queries)), active_queries=len(selected), domain=configuration['domain'], unique_structures=len(tasks), structure_availability=dict(reasons), usable_conditions=int(usable.sum()), usable_large_conditions=int((usable & large).sum()), large_mode=mode, worker_seconds=worker_seconds, elapsed_seconds=time.monotonic() - start))
    details['direct_forward_scores'] = direct_scores
    details['report']['direct_forward'] = direct_report
    details['binned_inverse_scores'] = cnn_scores
    details['report']['binned_inverse'] = cnn_report
    details['cross_attention_scores'] = cross_scores
    details['report']['cross_attention'] = cross_report
    if configuration.get('global_dual') is not None:
        details['global_dual_scores'] = dual_scores
        details['report']['global_dual'] = dual_report
    return (output, details)
