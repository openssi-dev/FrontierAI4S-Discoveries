"""Package a fresh fit using the released search code and MP-20 priors."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('released_package', type=Path)
    parser.add_argument('training_run', type=Path)
    parser.add_argument('output_package', type=Path)
    args = parser.parse_args()
    fitted = json.loads((args.training_run / 'config.json').read_text())
    original = json.loads((args.released_package / 'config.json').read_text())
    manifest = json.loads((args.released_package / 'model_manifest.json').read_text())
    weights = args.training_run / 'best.safetensors'
    data = Path(fitted['args']['train_csv'])
    with data.open('rb') as stream:
        data_sha256 = hashlib.file_digest(stream, 'sha256').hexdigest()
    if data_sha256 != manifest['training_data']['source_sha256']:
        raise ValueError('The released priors require the exact MP-20 training CSV. Fit new priors for other inputs.')
    with weights.open('rb') as stream:
        manifest['checkpoint']['sha256'] = hashlib.file_digest(stream, 'sha256').hexdigest()
    manifest['parameter_count'] = fitted['n_params']
    manifest['model_config'].update(fitted['model'])
    original.update(model=fitted['model'], sg_hall=fitted['sg_hall'], elements=fitted['elements'],
                    training_args=fitted['args'])
    shutil.copytree(args.released_package, args.output_package, ignore=shutil.ignore_patterns('model.safetensors'))
    shutil.copyfile(weights, args.output_package / 'model.safetensors')
    (args.output_package / 'config.json').write_text(json.dumps(original, indent=2) + '\n')
    (args.output_package / 'model_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (args.output_package / 'README.md').write_text(
        '# Refit WyckoffLM-CF\n\nFresh checkpoint selected using validation NLL. Uses the archived MP-20 priors.\n'
    )


if __name__ == '__main__':
    main()
