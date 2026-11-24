"""Pipeline check of the contrastive step (no training): equivalence of the joint part with the stock
training_step, finite gradients, decoy statistics and time per batch."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, '/workspace/research/ms-pred/src')
sys.path.insert(0, '/workspace/research/allcond')
sys.path.insert(0, '/workspace/research/allcond/pkg')
import torch
from ms_pred.glacier.joint_model import JointModel
from dataset_all import AllConditionDataset
from contrastive import ContrastiveDataset, ContrastiveStep, collate_contrastive
from fastfeat import expand_graphormer

root = Path('/workspace/research/prep_all')
config = json.loads(Path('/workspace/research/allcond/config.json').read_text())
train = AllConditionDataset(root, 'train', config)
data = ContrastiveDataset(train, root, root / 'decoys.json')
model = JointModel(**dict(config, node_feats=train.processor.get_node_feats(), edge_feats=train.processor.get_edge_feats()))
logged = {}
model.log = lambda name, value, **kw: logged.__setitem__(name, float(value))
saved = torch.load(sys.argv[1], map_location='cpu', weights_only=False)
model.load_state_dict(saved['state_dict'])
model.step = saved.get('magma_step', saved.get('global_step', 30000))
device = torch.device('cuda')
model.to(device).train()


def to_device(batch):
    return {k: (v.to(device) if torch.is_tensor(v) else to_device(v) if isinstance(v, dict) else v) for k, v in batch.items()}


generator = torch.Generator().manual_seed(5)
index = torch.randperm(len(data), generator=generator)[:32 * 4].tolist()
for kind in ('sinkhorn', 'softmax'):
    step = ContrastiveStep(model, kind=kind)
    for number in range(4):
        started = time.monotonic()
        batch = to_device(collate_contrastive([data[i] for i in index[number * 32:(number + 1) * 32]]))
        feature_seconds = time.monotonic() - started
        batch['decoy']['graphormer_input'] = expand_graphormer(batch['decoy'].pop('graphormer_compact'))
        before = model.step
        torch.manual_seed(11)
        stock = float(model.training_step(batch['targ'], 0)['loss'])
        model.step = before
        torch.manual_seed(11)
        torch.cuda.synchronize()
        started = time.monotonic()
        loss = step(batch)
        model.zero_grad(set_to_none=True)
        loss.backward()
        torch.cuda.synchronize()
        seconds = time.monotonic() - started
        model.step = before
        finite = all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
        norm = float(sum((p.grad ** 2).sum() for p in model.parameters() if p.grad is not None) ** 0.5)
        print(kind, number, 'stock', round(stock, 6), 'joint', round(logged['train_joint_loss'], 6),
              'contr', round(logged['train_contr_loss'], 4), 'first', round(logged['train_contr_first'], 3),
              'margin', round(logged['train_contr_margin'], 4), 'd_t', round(logged['train_contr_target_distance'], 4),
              'decoys', logged['train_contr_decoys'], 'finite', finite, 'gradnorm', round(norm, 3),
              'feat_s', round(feature_seconds, 2), 'step_s', round(seconds, 3), flush=True)
print('peak GB', torch.cuda.max_memory_allocated() / 2 ** 30)
