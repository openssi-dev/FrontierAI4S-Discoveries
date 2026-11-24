#!/usr/bin/env python3
"""New structures for self-simulation from a SMILES language model of the supplied structures (lab, E71).

E61 made new structures by joining halves of supplied molecules; they were a different kind of
molecule and hurt the inverse network. Here the generator is a character-level language model
(LSTM) fitted to the 2D SMILES of the supplied structures (simulation corpus + train fold) and
sampled at temperature 1: new molecules drawn from (an estimate of) the distribution the
supplied structures come from. Only train-fold and corpus structures are read; no validation or
test structure, label or candidate pool is involved, and nothing conditions the sampler.

genlm.py train NAME [--steps 20000] [--batch 256] [--hidden 1024] [--layers 3] [--seed 0]
    -> inv/gen/lm-NAME.pt (weights, vocabulary), logs to stdout
genlm.py sample OUT --lm NAME --count N [--temperature 1.0] [--seed 0] [--workers 12]
    -> inv/gen-OUT.json / .npz / .manifest.json (the layout of genstruct.py build, read by selfsim.py)
    Kept (as in genstruct.py): sanitizable, supported elements, net charge 0, no radical, <= 1000 Da,
    formula table within the package limit, 2D structure (InChIKey block 1) not among the supplied
    structures and not generated before.
"""
import argparse
import json
import multiprocessing
import pickle
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'pkg'))
sys.path.insert(0, str(HERE))
import inverse
import invrun
import genstruct

ROOT = Path('/workspace/research')
STORE = ROOT / 'inv'
TOKEN = re.compile(r'(\[[^\]]+\]|Br|Cl|%\d{2}|.)')
MAX_TOKENS = 160
PAD, BOS, EOS = 0, 1, 2


def canonical_chunk(items):
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog('rdApp.*')
    out = []
    for text in items:
        mol = Chem.MolFromSmiles(text) if text else None
        out.append(Chem.MolToSmiles(mol, isomericSmiles=False) if mol is not None else None)
    return out


def supplied(workers):
    """2D canonical SMILES of every supplied structure (corpus + train fold), deduplicated, sorted."""
    texts = genstruct.supplied_smiles()
    chunks = [texts[i:i + 2000] for i in range(0, len(texts), 2000)]
    with multiprocessing.Pool(workers) as pool:
        out = [t for part in pool.imap(canonical_chunk, chunks, chunksize=4) for t in part if t]
    return sorted(set(out))


def make_model(vocab, hidden, layers, dropout):
    import torch

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(vocab, 256, padding_idx=PAD)
            self.rnn = torch.nn.LSTM(256, hidden, layers, batch_first=True, dropout=dropout)
            self.drop = torch.nn.Dropout(dropout)
            self.out = torch.nn.Linear(hidden, vocab)

        def forward(self, tokens, state=None):
            hidden_states, state = self.rnn(self.embed(tokens), state)
            return self.out(self.drop(hidden_states)), state

    return Model()


def train(args):
    import torch
    started = time.monotonic()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    texts = supplied(args.workers)
    split = [TOKEN.findall(t) for t in texts]
    counts = {}
    for tokens in split:
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
    vocab = ['<pad>', '<bos>', '<eos>'] + sorted(t for t, c in counts.items() if c >= args.min_count)
    index = {t: n for n, t in enumerate(vocab)}
    rows = [np.array([BOS] + [index[t] for t in tokens] + [EOS], dtype=np.int64) for tokens in split
            if len(tokens) + 2 <= MAX_TOKENS and all(t in index for t in tokens)]
    order = rng.permutation(len(rows))
    held = [rows[i] for i in order[:len(rows) // 50]]
    rows = [rows[i] for i in order[len(rows) // 50:]]
    print(json.dumps({'supplied_2d': len(texts), 'usable': len(rows) + len(held), 'held_out': len(held), 'vocabulary': len(vocab),
                      'seconds': time.monotonic() - started}), flush=True)
    device = torch.device('cuda')
    model = make_model(len(vocab), args.hidden, args.layers, args.dropout).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optim, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)

    def batch_of(items):
        width = max(len(r) for r in items)
        block = np.zeros((len(items), width), dtype=np.int64)
        for n, r in enumerate(items):
            block[n, :len(r)] = r
        return torch.from_numpy(block).to(device)

    def loss_of(block):
        logits, _ = model(block[:, :-1])
        return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), block[:, 1:].reshape(-1), ignore_index=PAD)

    def held_loss():
        model.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for low in range(0, len(held), 1024):
                block = batch_of(held[low:low + 1024])
                tokens = int((block[:, 1:] != PAD).sum())
                total += float(loss_of(block)) * tokens
                count += tokens
        model.train()
        return total / count

    step, lengths = 0, np.array([len(r) for r in rows])
    model.train()
    while step < args.steps:
        # buckets of similar length: shuffle, sort inside windows of 64 batches, shuffle the batches
        perm = rng.permutation(len(rows))
        window = args.batch * 64
        batches = []
        for low in range(0, len(perm), window):
            part = perm[low:low + window]
            part = part[np.argsort(lengths[part], kind='stable')]
            batches += [part[i:i + args.batch] for i in range(0, len(part), args.batch)]
        for b in rng.permutation(len(batches)):
            if step >= args.steps:
                break
            block = batch_of([rows[i] for i in batches[b]])
            loss = loss_of(block)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            schedule.step()
            step += 1
            if step % 500 == 0:
                record = {'step': step, 'loss': float(loss), 'seconds': time.monotonic() - started}
                if step % 2000 == 0 or step == args.steps:
                    record['held_out_loss'] = held_loss()
                print(json.dumps(record), flush=True)
    target = STORE / 'gen' / f'lm-{args.name}.pt'
    torch.save({'model': model.state_dict(), 'vocab': vocab, 'hidden': args.hidden, 'layers': args.layers, 'dropout': args.dropout,
                'steps': args.steps, 'seed': args.seed, 'batch': args.batch, 'lr': args.lr, 'held_out_loss': held_loss(),
                'train_structures': len(rows)}, str(target) + '.tmp')
    Path(str(target) + '.tmp').replace(target)
    print(json.dumps({'wrote': str(target), 'seconds': time.monotonic() - started}), flush=True)


def check_chunk(texts):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog('rdApp.*')
    out = []
    for text in texts:
        try:
            mol = Chem.MolFromSmiles(text)
            if mol is None or '.' in text:
                out.append(None)
                continue
            text = Chem.MolToSmiles(mol, isomericSmiles=False)
            mol = Chem.MolFromSmiles(text)
            formula = inverse.mol_formula(mol) if mol is not None else None
            if formula is not None and (Chem.GetFormalCharge(mol) != 0 or Descriptors.NumRadicalElectrons(mol) != 0):
                formula = None
        except Exception:
            formula = None
        if formula is None or float(formula.astype(np.float64) @ inverse.MONO) > genstruct.MAX_MASS \
                or float(np.prod(formula[inverse.HEAVY].astype(np.float64) + 1)) > invrun.MAX_TABLE:
            out.append(None)
            continue
        out.append((text, Chem.MolToInchiKey(mol)[:14], formula.astype(np.int16), inverse.fingerprint(mol)))
    return out


def sample(args):
    import torch
    started = time.monotonic()
    state = torch.load(STORE / 'gen' / f'lm-{args.lm}.pt', weights_only=False)
    vocab = state['vocab']
    device = torch.device('cuda')
    model = make_model(len(vocab), state['hidden'], state['layers'], state['dropout']).to(device)
    model.load_state_dict(state['model'])
    model.eval()
    with (STORE / 'gen' / 'cuts.pkl').open('rb') as stream:
        seen = set(pickle.load(stream)['keys'])                                   # 2D keys of every supplied structure
    known = len(seen)
    generator = torch.Generator(device=device)
    generator.manual_seed(args.seed)
    smiles, formulae, fps = [], [], []
    drawn = invalid = duplicate = unfinished = 0
    with multiprocessing.Pool(args.workers) as pool:
        while len(smiles) < args.count:
            with torch.no_grad():
                tokens = torch.full((args.batch, 1), BOS, dtype=torch.long, device=device)
                hidden = None
                done = torch.zeros(args.batch, dtype=torch.bool, device=device)
                columns = []
                for _ in range(MAX_TOKENS):
                    logits, hidden = model(tokens, hidden)
                    probs = torch.softmax(logits[:, -1].float() / args.temperature, dim=-1)
                    probs[:, PAD] = 0.0
                    probs[:, BOS] = 0.0
                    tokens = torch.multinomial(probs, 1, generator=generator)
                    columns.append(tokens[:, 0])
                    done |= tokens[:, 0] == EOS
                    if bool(done.all()):
                        break
                block = torch.stack(columns, 1).cpu().numpy()
            texts = []
            for row in block:
                stop = np.flatnonzero(row == EOS)
                if not len(stop):
                    unfinished += 1
                    continue
                texts.append(''.join(vocab[t] for t in row[:stop[0]]))
            drawn += len(block)
            chunks = [texts[i:i + 500] for i in range(0, len(texts), 500)]
            for part in pool.imap(check_chunk, chunks, chunksize=1):
                for item in part:
                    if item is None:
                        invalid += 1
                    elif item[1] in seen:
                        duplicate += 1
                    elif len(smiles) < args.count:
                        seen.add(item[1])
                        smiles.append(item[0]); formulae.append(item[2]); fps.append(item[3])
            print(json.dumps({'kept': len(smiles), 'drawn': drawn, 'invalid': invalid, 'duplicate_or_supplied': duplicate,
                              'unfinished': unfinished, 'seconds': time.monotonic() - started}), flush=True)
    name = f'gen-{args.out}'
    root = np.stack(formulae)
    (STORE / f'{name}.json').write_text(json.dumps(smiles))
    np.savez(STORE / f'{name}.npz', fps=np.stack(fps), root=root, mol=np.arange(len(smiles), dtype=np.int32))
    mass = root.astype(np.float64) @ inverse.MONO
    manifest = {'schema': 'allcond-generated-structures/v1', 'name': name, 'generator': f'genlm.py lm-{args.lm}', 'structures': len(smiles),
                'seed': args.seed, 'temperature': args.temperature, 'supplied_2d_keys': known, 'drawn': drawn, 'invalid_or_filtered': invalid,
                'duplicate_or_supplied': duplicate, 'unfinished': unfinished,
                'mass_percentiles_1_10_50_90_99': [float(x) for x in np.percentile(mass, [1, 10, 50, 90, 99])],
                'seconds': time.monotonic() - started}
    (STORE / f'{name}.manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(manifest), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='cmd', required=True)
    a = sub.add_parser('train')
    a.add_argument('name')
    a.add_argument('--steps', type=int, default=20000)
    a.add_argument('--batch', type=int, default=256)
    a.add_argument('--hidden', type=int, default=1024)
    a.add_argument('--layers', type=int, default=3)
    a.add_argument('--dropout', type=float, default=0.2)
    a.add_argument('--lr', type=float, default=0.001)
    a.add_argument('--min-count', type=int, default=20)
    a.add_argument('--seed', type=int, default=0)
    a.add_argument('--workers', type=int, default=12)
    b = sub.add_parser('sample')
    b.add_argument('out')
    b.add_argument('--lm', required=True)
    b.add_argument('--count', type=int, required=True)
    b.add_argument('--temperature', type=float, default=1.0)
    b.add_argument('--batch', type=int, default=8192)
    b.add_argument('--seed', type=int, default=0)
    b.add_argument('--workers', type=int, default=12)
    args = p.parse_args()
    {'train': train, 'sample': sample}[args.cmd](args)


if __name__ == '__main__':
    main()
