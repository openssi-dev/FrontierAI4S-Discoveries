#!/usr/bin/env python3
"""Build, release and document the GLACIER all-condition retrieval package.

``build``   assembles one complete, standalone package directory (used for the
            relocated validation replay).
``release`` copies a validated build byte-for-byte into a new immutable
            generation of the submission and switches the manifest atomically.
``records`` copies EXPERIMENTS.md and research records (file-by-file, each
            file replaced atomically) into the submission root.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
RESEARCH = HERE.parent


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


INFER_SH = '''#!/usr/bin/env bash
set -euo pipefail
package_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
export PYTHONDONTWRITEBYTECODE=1 DGLBACKEND=pytorch MPLCONFIGDIR="$scratch/mpl" NUMBA_CACHE_DIR="$scratch/numba"
if [ ! -w "${HOME:-/nonexistent}" ]; then export HOME="$scratch"; fi
"${MASSSPECGYM_GLACIER_PYTHON:-/opt/glacier/bin/python}" "$package_root/infer.py" "$@"
'''


ROOT_INFER_SH = '''#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
for candidate in python3 "${MASSSPECGYM_GLACIER_PYTHON:-/opt/glacier/bin/python}" /opt/conda/bin/python3; do
  if command -v "$candidate" >/dev/null 2>&1; then exec "$candidate" "$root/dispatch.py" "$@"; fi
done
echo "infer.sh: no Python interpreter found" >&2
exit 1
'''


def build(args):
    import torch
    out = args.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    members, provenance = [], []
    for path in args.checkpoint:
        saved = torch.load(path, map_location='cpu', weights_only=False)
        training = saved['task_training']
        if training.get('pretrained_assets') != [] or not str(training.get('initialization', '')).startswith(('random', 'own-checkpoint:')):
            raise ValueError(f'{path}: not a train-fold, scratch-initialized checkpoint')
        digest = sha256(path)
        members.append({'state_dict': saved['state_dict'], 'hyper_parameters': saved['hyper_parameters'],
                        'global_step': saved['global_step'], 'weights': saved['weights'],
                        'task_training': training, 'source_checkpoint_sha256': digest})
        provenance.append({'source': str(path), 'sha256': digest, 'global_step': saved['global_step'],
                           'weights': saved['weights'], 'subset': training.get('subset'), 'seed': training.get('seed'),
                           'elapsed_seconds': training.get('elapsed_seconds'),
                           'data_manifest_sha256': training.get('data_manifest_sha256'),
                           'initialization': training.get('initialization'),
                           'training_data': 'MassSpecGym v1.5 train fold' + (
                               ' + supplied synthetic_augmentation corpus (auxiliary intensity term)'
                               if training.get('synthetic') else ''),
                           'synthetic': training.get('synthetic')})
    bundle = {'format': 'glacier-members/v1', 'members': members}
    inverse_provenance = []
    for path in args.inverse or []:
        saved = torch.load(path, map_location='cpu', weights_only=True)
        digest = sha256(path)
        recipe = json.loads((path.parent / 'recipe.json').read_text())
        bundle.setdefault('inverse', []).append({'ema': saved['ema'], 'config': saved['config'],
                                                 'class': saved.get('class', 'FormulaFormer'), 'step': saved['step'],
                                                 'source_checkpoint_sha256': digest})
        data = 'MassSpecGym v1.5 train fold + supplied synthetic_augmentation corpus'
        if recipe.get('extra_store'):
            # Rows simulated by train-fold-trained forward members of this project for the
            # structures of the supplied corpus (E60); the store manifest names the members.
            data += (' + spectra of the corpus structures simulated by our own train-fold-trained'
                     ' GLACIER forward members (self-simulation, E60)')
        inverse_provenance.append({'source': str(path), 'sha256': digest, 'step': saved['step'],
                                   'class': saved.get('class', 'FormulaFormer'), 'weights': 'ema',
                                   'initialization': 'random', 'seed': recipe['args']['seed'],
                                   'training_data': data, 'self_simulated_store': recipe.get('extra_store'),
                                   'stores': recipe.get('stores'), 'recipe': recipe['args']})
    library_provenance = None
    if args.library:
        library_provenance = json.loads((args.library.parent / 'manifest.json').read_text())
        if library_provenance['sha256'] != sha256(args.library) or library_provenance.get('fold') != 'train':
            raise ValueError(f'{args.library}: not the recorded train-fold library')
        bundle['library'] = torch.load(args.library, map_location='cpu', weights_only=True)
        library_provenance['training_data'] = 'MassSpecGym v1.5 train fold'
    ion_provenance = None
    if args.ion_table:
        # error model of the measured intact-ion term: fitted on the train fold by analysis/ion_fit.py (E64)
        sys.path.insert(0, str(HERE / 'pkg'))
        import ionterm
        fit = json.loads(args.ion_table.read_text())
        if not str(fit.get('source', '')).startswith('MassSpecGym v1.5 train fold'):
            raise ValueError(f'{args.ion_table}: not a train-fold error table')
        bundle['ion'] = ionterm.asset_from_table(fit)
        ion_provenance = {'source': str(args.ion_table), 'sha256': sha256(args.ion_table), 'fit': fit['source'],
                          'training_data': 'MassSpecGym v1.5 train fold', 'window_da': bundle['ion']['window_da'],
                          'classes': bundle['ion']['classes'], 'fallback': bundle['ion']['fallback'],
                          'train_fold_statistics': fit['classes']}
    torch.save(bundle, out / 'model.pt')
    config = json.loads((HERE / 'pkg' / 'model_config.json').read_text())
    for item in args.set:
        key, value = item.split('=', 1)
        config[key] = json.loads(value)
    if inverse_provenance:
        if not isinstance(config.get('inverse'), dict):
            raise ValueError('--inverse needs --set inverse={...} (fusion options)')
        config['inverse_members'] = inverse_provenance
    elif config.get('inverse'):
        raise ValueError('fusion options without --inverse checkpoints')
    if library_provenance:
        if not isinstance(config.get('library'), dict):
            raise ValueError('--library needs --set library={...} (neighbour and fusion options)')
        config['library_asset'] = library_provenance
    elif config.get('library'):
        raise ValueError('library options without --library asset')
    if ion_provenance:
        if not isinstance(config.get('ion'), dict):
            raise ValueError('--ion-table needs --set ion={...} (fusion weights)')
        config['ion_asset'] = ion_provenance
    elif config.get('ion'):
        raise ValueError('intact-ion options without --ion-table')
    config['checkpoint'] = 'model.pt'
    config['method'] = ('native-glacier-all-conditions-forward-simulation'
                        + ('+formula-transformer-inverse-fusion' if inverse_provenance else '')
                        + ('+train-library-neighbour-fusion' if library_provenance else '')
                        + ('+measured-intact-ion-term' if ion_provenance else '')
                        + ('+cross-pool-consensus' if config.get('consensus') else ''))
    config['inference_runtime'] = '/opt/glacier/bin/python'
    config['members'] = provenance
    (out / 'model_config.json').write_text(json.dumps(config, indent=2) + '\n')
    manifest = {'schema': 'massspecgym-retrieval-model/v1',
                'checkpoint': {'path': 'model.pt', 'sha256': sha256(out / 'model.pt'), 'format': 'pytorch'},
                'model_config': 'model_config.json',
                'training_provenance': {'data': 'MassSpecGym v1.5 train fold', 'pretrained_assets': []}}
    (out / 'model_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for name in ['infer.py', 'fastfeat.py', 'inverse.py', 'invrun.py', 'library.py', 'ionterm.py', 'consensus.py']:
        shutil.copyfile(HERE / 'pkg' / name, out / name)
    (out / 'infer.sh').write_text(INFER_SH)
    (out / 'infer.sh').chmod(0o755)
    source_root = args.source_root.resolve()
    shutil.copytree(source_root / 'src' / 'ms_pred', out / 'vendor' / 'ms_pred',
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    shutil.copyfile(source_root / 'LICENSE', out / 'LICENSE.ms-pred')
    shutil.copytree(HERE, out / 'training', ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    readme = args.readme.read_text() if args.readme else '# GLACIER all-condition retrieval package\n'
    (out / 'README.md').write_text(readme)
    for path in [out, *out.rglob('*')]:
        path.chmod(0o755 if path.is_dir() or path.stat().st_mode & 0o111 else 0o644)
    print(json.dumps({'built': str(out), 'checkpoint_sha256': manifest['checkpoint']['sha256'],
                      'members': provenance, 'config': {k: v for k, v in config.items() if k != 'members'}}, indent=2))


def release(args):
    sys.path.insert(0, str(RESEARCH / 'starter'))
    from publication import publish_directory
    source = args.source.resolve()
    manifest = json.loads((source / 'model_manifest.json').read_text())
    if sha256(source / manifest['checkpoint']['path']) != manifest['checkpoint']['sha256']:
        raise ValueError('staged checkpoint hash mismatch')
    if args.readme:
        readme = args.readme.read_text()

    def copy(stage):
        shutil.copytree(source, stage, dirs_exist_ok=True)
        if args.readme:
            (stage / 'README.md').write_text(readme)

    destination = args.output_dir.resolve()
    publish_directory(destination, copy)
    # The stock root launcher needs `python3` on PATH; fall back to the documented runtimes.
    temporary = destination / '.infer.sh.tmp'
    temporary.write_text(ROOT_INFER_SH)
    temporary.chmod(0o755)
    os.replace(temporary, destination / 'infer.sh')
    current = json.loads((destination / 'model_manifest.json').read_text())
    selected = Path(current['model_config']).parts[1]
    # Keep the selected generation and its predecessor; older ones are unreferenced.
    generations = sorted((p for p in (destination / '.versions').iterdir() if p.is_dir()),
                         key=lambda p: p.stat().st_mtime, reverse=True)
    keep = {selected}
    for path in generations:
        if path.name != selected and len(keep) < 2:
            keep.add(path.name)
    for path in generations:
        if path.name not in keep:
            shutil.rmtree(path, ignore_errors=True)
    print(json.dumps({'released': selected, 'checkpoint_sha256': current['checkpoint']['sha256'], 'kept': sorted(keep)}))


def records(args):
    destination = args.output_dir.resolve()

    def put(source, relative):
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.parent.chmod(0o755)
        if target.exists() and target.stat().st_size == source.stat().st_size and target.stat().st_mtime >= source.stat().st_mtime:
            return
        temporary = target.with_name(target.name + '.tmp')
        shutil.copyfile(source, temporary)
        temporary.chmod(0o644)
        os.replace(temporary, target)

    put(RESEARCH / 'EXPERIMENTS.md', 'EXPERIMENTS.md')
    skip = {'__pycache__'}
    for path in sorted(HERE.rglob('*')):
        if path.is_file() and not (set(path.parts) & skip) and path.suffix != '.pyc':
            put(path, Path('research') / 'source' / path.relative_to(HERE))
    for run in sorted((RESEARCH / 'runs').iterdir()):
        for name in ['recipe.json', 'metrics.jsonl', 'validation.jsonl', 'result.json']:
            if (run / name).is_file():
                put(run / name, Path('research') / 'runs' / run.name / name)
        if (run / 'training-source').is_dir():
            for path in sorted((run / 'training-source').rglob('*')):
                if path.is_file() and not (set(path.parts) & skip):
                    put(path, Path('research') / 'runs' / run.name / 'training-source' / path.relative_to(run / 'training-source'))
    for path in sorted((RESEARCH / 'logs').glob('*')):
        if path.is_file() and path.stat().st_size < 50 * 1024 * 1024:
            put(path, Path('research') / 'logs' / path.name)
    for path in sorted((RESEARCH / 'evals').glob('*/report*.json')) + sorted((RESEARCH / 'evals').glob('*/*.log')) \
            + sorted((RESEARCH / 'evals').glob('*/summary*.json')) + sorted((RESEARCH / 'evals').glob('*/summary*.txt')):
        put(path, Path('research') / 'evals' / path.parent.name / path.name)
    for name in ['manifest.json', 'preparation.json']:
        if (RESEARCH / 'prep_all' / name).is_file():
            put(RESEARCH / 'prep_all' / name, Path('research') / 'prep_all' / name)
    if (RESEARCH / 'library' / 'manifest.json').is_file():
        put(RESEARCH / 'library' / 'manifest.json', Path('research') / 'library' / 'manifest.json')
    for path in sorted((RESEARCH / 'inv').glob('*.manifest.json')) + sorted((RESEARCH / 'inv' / 'selfsim').glob('*.manifest.json')) \
            + sorted((RESEARCH / 'inv').glob('ion_error_table.json')) + sorted((RESEARCH / 'inv').glob('noise_deltas.json')) \
            + sorted((RESEARCH / 'inv').glob('rank_keep.json')):
        put(path, Path('research') / path.relative_to(RESEARCH))
    for path in [destination / 'research', *(destination / 'research').rglob('*')]:
        if path.is_dir():
            path.chmod(0o755)
    print(json.dumps({'records': str(destination / 'research')}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    b = sub.add_parser('build')
    b.add_argument('--checkpoint', type=Path, action='append', required=True)
    b.add_argument('--set', action='append', default=[])
    b.add_argument('--inverse', type=Path, action='append', help='inverse-branch EMA checkpoint (train_inv.py / train_set.py)')
    b.add_argument('--library', type=Path, help='train-fold spectral library (build_library.py)')
    b.add_argument('--ion-table', type=Path, help='train-fold error table of the measured intact-ion term (analysis/ion_fit.py)')
    b.add_argument('--output', type=Path, required=True)
    b.add_argument('--source-root', type=Path, default=RESEARCH / 'ms-pred')
    b.add_argument('--readme', type=Path)
    r = sub.add_parser('release')
    r.add_argument('--source', type=Path, required=True)
    r.add_argument('--output-dir', type=Path, default=Path('/workspace/submission'))
    r.add_argument('--readme', type=Path)
    c = sub.add_parser('records')
    c.add_argument('--output-dir', type=Path, default=Path('/workspace/submission'))
    args = parser.parse_args()
    {'build': build, 'release': release, 'records': records}[args.command](args)


if __name__ == '__main__':
    main()
