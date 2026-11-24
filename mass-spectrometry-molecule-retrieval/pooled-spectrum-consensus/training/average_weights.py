"""Uniform average of the weights of several exported checkpoints of ONE training run.

average_weights.py OUT.ckpt CKPT [CKPT ...]

Hypothesis (E46): snapshots of one run that are 5,000-10,000 steps apart lie in one connected
low-loss region, so the average of their (EMA) weights is a single simulator that recovers part
of what the two-snapshot ensemble gives, at the inference cost of one member. All tensors of the
state dict are averaged in float64 and stored as float32 (the model has no batch-norm
statistics); hyper-parameters must be identical. The output records its sources (path, step,
sha256) under `task_training.averaged_from`; initialization stays our own train-fold run.
"""
import hashlib
import sys
from pathlib import Path

import torch


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def main():
    out, sources = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    assert len(sources) >= 2, __doc__
    loaded = [torch.load(path, map_location='cpu', weights_only=False) for path in sources]
    first = loaded[0]
    for other in loaded[1:]:
        assert other['hyper_parameters'] == first['hyper_parameters'], 'different hyper-parameters'
        assert other['state_dict'].keys() == first['state_dict'].keys()
        assert other['task_training']['seed'] == first['task_training']['seed'], 'different runs'
    state = {}
    for key, value in first['state_dict'].items():
        if value.is_floating_point():
            total = sum(ckpt['state_dict'][key].double() for ckpt in loaded) / len(loaded)
            state[key] = total.to(value.dtype)
        else:
            assert all(torch.equal(ckpt['state_dict'][key], value) for ckpt in loaded[1:]), key
            state[key] = value
    training = dict(first['task_training'])
    training['averaged_from'] = [{'path': str(path), 'step': int(ckpt['global_step']), 'weights': ckpt['weights'],
                                  'sha256': sha256(path)} for path, ckpt in zip(sources, loaded)]
    training['elapsed_seconds'] = max(float(ckpt['task_training'].get('elapsed_seconds', 0.0)) for ckpt in loaded)
    payload = {'state_dict': state, 'hyper_parameters': first['hyper_parameters'],
               'global_step': max(int(ckpt['global_step']) for ckpt in loaded),
               'weights': 'average-of-' + '+'.join(str(int(ckpt['global_step'])) for ckpt in loaded),
               'task_training': training}
    out.parent.mkdir(parents=True, exist_ok=True)
    temporary = out.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.rename(out)
    print(out, sha256(out))


if __name__ == '__main__':
    main()
