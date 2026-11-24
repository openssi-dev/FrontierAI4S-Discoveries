"""Pipeline check of the decoy term: library groups, decoy validity, loss / gradient scale on I3 100k."""
import sys, json
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, '/workspace/research/allcond/pkg'); sys.path.insert(0, '/workspace/research/allcond/inv')
import inverse, invdata, train_inv
dev = torch.device('cuda')
real = invdata.load_padded('/workspace/research/inv/real-train.npz', dev)
synth = invdata.load_padded('/workspace/research/inv/synth.npz', dev)
lib = train_inv.isomer_library(real, synth)
fps, order, start, size = lib
print('library', fps.shape, 'groups ok:', bool((size >= 1).all()), 'max group', int(size.max()))
# group integrity: every member of a molecule's group has the same root
def roots(store):
    mol = store['mol'].cpu().numpy(); first = np.full(store['fps'].shape[0], -1, dtype=np.int64)
    first[mol[::-1]] = np.arange(len(mol))[::-1]; return store['root'].cpu().numpy()[first]
allroots = torch.from_numpy(np.concatenate([roots(real), roots(synth)])).to(dev)
m = torch.randint(0, fps.shape[0], (4096,), device=dev)
j = order[start[m] + (torch.rand(4096, device=dev) * size[m]).long().minimum(size[m] - 1)]
print('sampled decoys share the formula:', bool((allroots[j] == allroots[m]).all()), '| own index reachable:', bool((order[start[m]:start[m]+1] >= 0).all()) if False else '')
state = torch.load('/workspace/research/runs/I3-ff512x6-real08/step-0100000-ema.pt', map_location=dev, weights_only=True)
model = inverse.FormulaFormer(**state['config']).to(dev); model.load_state_dict(state['ema']); model.train()
gen = torch.Generator(device=dev); gen.manual_seed(5)
for name, store, off in (('real', real, 0), ('synth', synth, real['fps'].shape[0])):
    index = torch.randint(0, store['root'].shape[0], (512,), device=dev, generator=gen)
    inputs = invdata.batch_of(store, index, dict(peak_drop=0.3, truncate=0.3, min_keep=4, jitter=0.15), gen)
    bits = inverse.unpack_bits(store['fps'][store['mol'][index]])
    with torch.autocast('cuda', dtype=torch.bfloat16):
        logits = model(*inputs)
    bce = F.binary_cross_entropy_with_logits(logits.float(), bits, reduction='none').mean(1).mean()
    for tau in (0.02, 0.05, 0.1):
        nce, first, has = train_inv.contrast_term(logits, bits, store['mol'][index] + off, lib, 31, tau, gen)
        g1 = torch.autograd.grad(bce, [p for p in model.parameters()], retain_graph=True, allow_unused=True)
        g2 = torch.autograd.grad(nce.mean(), [p for p in model.parameters()], retain_graph=True, allow_unused=True)
        n1 = torch.sqrt(sum((g ** 2).sum() for g in g1 if g is not None)).item()
        n2 = torch.sqrt(sum((g ** 2).sum() for g in g2 if g is not None)).item()
        print(f'{name} tau {tau}: bce {bce.item():.4f} grad {n1:.4f} | nce {nce[has].mean().item():.3f} (rows with decoys {has.float().mean().item():.3f}, '
              f'target first {first[has].float().mean().item():.3f}) grad {n2:.4f}')
