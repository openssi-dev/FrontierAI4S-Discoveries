"""Compact, exactly equivalent GLACIER root featurization for inference.

The stock ``TreeProcessor.create_graphormer_input`` materializes the multi-hop
edge tensor ``[N, N, hops, F]`` per molecule with a Python loop, and the stock
collate pads it to ``[B, N, N, hops, F]`` float32 (hundreds of MB per batch),
which then crosses the worker->main process boundary.

Here the worker only produces integer bond indices along the same shortest
paths (same BFS, same parent choice) plus a small per-molecule bond-feature
table. ``expand_graphormer`` rebuilds the identical dense tensors on the GPU.
``check_fastfeat.py`` in the research directory verifies tensor equality with
the stock path.
"""

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdPartialCharges

from ms_pred import common
from ms_pred.glacier.dataset import TreeProcessor


class CompactProcessor(TreeProcessor):
    def create_graphormer_input(self, mol, spatial_pos_max=1024, multi_hop_max_dist=5):
        mol = self._to_heavy_mol(mol)
        if mol is None:
            raise ValueError('RDKit molecule is None after hydrogen removal')
        num_atoms = mol.GetNumAtoms()
        try:
            rdPartialCharges.ComputeGasteigerCharges(mol)
        except Exception:
            pass
        sssr = Chem.GetSymmSSSR(mol)
        atom_ring_counts = [0] * num_atoms
        bond_ring_counts = {}
        for bond in mol.GetBonds():
            key = tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())))
            bond_ring_counts[key] = 0
        for ring in sssr:
            ring_atoms = list(ring)
            r_len = len(ring_atoms)
            for a in ring_atoms:
                atom_ring_counts[a] += 1
            for k in range(r_len):
                key = tuple(sorted((ring_atoms[k], ring_atoms[(k + 1) % r_len])))
                if key in bond_ring_counts:
                    bond_ring_counts[key] += 1

        node_features, degrees = [], []
        for atom_idx in range(num_atoms):
            atom = mol.GetAtomWithIdx(atom_idx)
            feats = []
            atomic_num = atom.GetAtomicNum()
            feats.extend([float(atomic_num == x) for x in common.VALID_ATOM_NUM])
            feats.append(float(atomic_num not in common.VALID_ATOM_NUM))
            degree = atom.GetTotalDegree() - atom.GetTotalNumHs()
            deg_oh = [float(degree == x) for x in range(common.MAX_COMMON_DEGREE + 1)]
            deg_oh.append(float(degree > common.MAX_COMMON_DEGREE))
            feats.extend(deg_oh)
            formal_charge = atom.GetFormalCharge()
            chg_oh = [float(formal_charge == x)
                      for x in range(-common.MAX_ABS_FORMAL_CHARGE, common.MAX_ABS_FORMAL_CHARGE + 1)]
            chg_oh.append(float(abs(formal_charge) > common.MAX_ABS_FORMAL_CHARGE))
            feats.extend(chg_oh)
            hyb = atom.GetHybridization()
            hyb_oh = [float(hyb == x) for x in common.COMMON_HYBRIDIZATION]
            hyb_oh.append(float(hyb not in common.COMMON_HYBRIDIZATION))
            feats.extend(hyb_oh)
            feats.append(float(atom.GetIsAromatic()))
            nH = atom.GetTotalNumHs()
            h_oh = [float(nH == x) for x in range(common.COMMON_MAX_HYDROGEN_COUNTS + 1)]
            h_oh.append(float(nH > common.COMMON_MAX_HYDROGEN_COUNTS))
            feats.extend(h_oh)
            in_ring = atom.IsInRing()
            feats.extend([float(not in_ring), float(in_ring)])
            for rsz in common.COMMON_RING_SIZES:
                feats.append(float(atom.IsInRingSize(rsz)))
                feats.append(float(not atom.IsInRingSize(rsz)))
            fused = atom_ring_counts[atom_idx] >= 2
            feats.extend([float(not fused), float(fused)])
            chi = atom.GetChiralTag()
            feats.extend([float(chi == x) for x in common.COMMON_CHIRALITY])
            if self.embed_elem_group:
                sym = atom.GetSymbol()
                if sym in common.ELEMENT_TO_GROUP:
                    feats.extend(common.element_to_group[sym].tolist())
                else:
                    feats.extend([0.0] * common.ELEMENT_GROUP_DIM)
            try:
                charge = float(atom.GetProp('_GasteigerCharge'))
                if np.isnan(charge) or np.isinf(charge):
                    charge = 0.0
            except Exception:
                charge = 0.0
            feats.append(charge)
            node_features.append(feats)
            degrees.append(degree)
        x = torch.tensor(node_features, dtype=torch.float32)
        if self.pe_embed_k > 0:
            x = torch.cat((x, self.get_pe_for_tensor(mol, x)), -1).float()

        # all-source BFS with the stock parent rule (lowest-index frontier neighbour)
        n = num_atoms
        adj = Chem.rdmolops.GetAdjacencyMatrix(mol, useBO=False).astype(np.bool_)
        adj_u8 = adj.astype(np.uint8)
        index = np.arange(n)
        dist = np.full((n, n), 32767, dtype=np.int16)
        parents = np.full((n, n), -1, dtype=np.int16)
        dist[index, index] = 0
        parents[index, index] = index
        visited = np.eye(n, dtype=bool)
        frontier = np.eye(n, dtype=bool)
        depth = 0
        while True:
            reached = (frontier.astype(np.uint8) @ adj_u8) > 0
            reached &= ~visited
            if not reached.any():
                break
            depth += 1
            dist[reached] = depth
            choice = (frontier[:, :, None] & adj[None, :, :]).argmax(axis=1).astype(np.int16)
            parents[reached] = choice[reached]
            visited |= reached
            frontier = reached
        spatial_pos = np.clip(dist, 0, spatial_pos_max - 1).astype(np.int16)

        bonds = mol.GetBonds()
        bond_dim = self.get_edge_feats()
        table = np.zeros((len(bonds) + 1, bond_dim), dtype=np.float32)
        edge_id = np.zeros((n, n), dtype=np.int32)
        for number, bond in enumerate(bonds, 1):
            i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            feats = []
            bt = bond.GetBondType()
            feats.extend([float(bt == v) for v in common.COMMON_BOND_TYPES])
            feats.append(float(bt not in common.COMMON_BOND_TYPES))
            conj = bond.GetIsConjugated()
            feats.extend([float(not conj), float(conj)])
            in_ring = bond.IsInRing()
            feats.extend([float(not in_ring), float(in_ring)])
            for rsz in common.COMMON_RING_SIZES:
                feats.append(float(bond.IsInRingSize(rsz)))
                feats.append(float(not bond.IsInRingSize(rsz)))
            fused = bond_ring_counts.get(tuple(sorted((i, j))), 0) >= 2
            feats.extend([float(not fused), float(fused)])
            stereo = bond.GetStereo()
            feats.extend([float(stereo == v) for v in common.VALID_BOND_STEREO])
            feats.append(float(stereo not in common.VALID_BOND_STEREO))
            table[number] = feats
            edge_id[i, j] = number
            edge_id[j, i] = number

        # bond index of hop h on the BFS path src -> tgt
        reachable = parents >= 0
        length = np.where(reachable, dist, 0).astype(np.int64)
        longest = int(length.max()) if n else 0
        ancestors = np.empty((longest + 1, n, n), dtype=np.int64)
        ancestors[0] = index[None, :]
        rows = index[:, None]
        for k in range(1, longest + 1):
            previous = np.where(reachable, ancestors[k - 1], 0)
            ancestors[k] = np.where(reachable, parents[rows, previous], 0)
        path_id = np.zeros((n, n, multi_hop_max_dist), dtype=np.int32)
        for hop in range(min(multi_hop_max_dist, longest)):
            valid = reachable & (length > hop)
            upper = np.clip(length - hop, 0, longest)
            lower = np.clip(length - hop - 1, 0, longest)
            a = np.take_along_axis(ancestors, upper[None], 0)[0]
            b = np.take_along_axis(ancestors, lower[None], 0)[0]
            path_id[:, :, hop] = np.where(valid, edge_id[a, b], 0)

        return {
            'x': x, 'spatial_pos': spatial_pos, 'degree': np.asarray(degrees, dtype=np.int16),
            'bond_table': table, 'edge_id': edge_id, 'path_id': path_id, 'num_atoms': num_atoms,
        }


def collate_compact(batch):
    """Collate items made by ``CompactProcessor.featurize_tree`` (no targets)."""
    size = len(batch)
    graphs = [item['graphormer_input'] for item in batch]
    nodes = max(g['num_atoms'] for g in graphs)
    hops = graphs[0]['path_id'].shape[2]
    x = torch.zeros(size, nodes, graphs[0]['x'].shape[1], dtype=torch.float32)
    attn_bias = torch.full((size, nodes + 1, nodes + 1), -99999, dtype=torch.float32)
    spatial_pos = np.zeros((size, nodes, nodes), dtype=np.int16)
    degree = np.zeros((size, nodes), dtype=np.int16)
    edge_id = np.zeros((size, nodes, nodes), dtype=np.int32)
    path_id = np.zeros((size, nodes, nodes, hops), dtype=np.int32)
    adj = torch.zeros(size, nodes, nodes, dtype=torch.float32)
    tables = [np.zeros((1, graphs[0]['bond_table'].shape[1]), dtype=np.float32)]
    offset = 0
    for i, (item, g) in enumerate(zip(batch, graphs)):
        n = g['num_atoms']
        x[i, :n] = g['x']
        attn_bias[i, :n + 1, :n + 1] = 0.0
        spatial_pos[i, :n, :n] = g['spatial_pos']
        degree[i, :n] = g['degree']
        edge_id[i, :n, :n] = np.where(g['edge_id'] > 0, g['edge_id'] + offset, 0)
        path_id[i, :n, :n] = np.where(g['path_id'] > 0, g['path_id'] + offset, 0)
        adj[i, :n, :n] = item['adj_matrix']
        tables.append(g['bond_table'][1:])
        offset += g['bond_table'].shape[0] - 1
    return {
        'graphormer_compact': {
            'x': x, 'attn_bias': attn_bias, 'spatial_pos': torch.from_numpy(spatial_pos),
            'degree': torch.from_numpy(degree), 'edge_id': torch.from_numpy(edge_id),
            'path_id': torch.from_numpy(path_id), 'bond_table': torch.from_numpy(np.concatenate(tables)),
        },
        'num_atoms': torch.tensor([g['num_atoms'] for g in graphs], dtype=torch.long),
        'adducts': torch.FloatTensor([item['adduct'] for item in batch]),
        'collision_engs': torch.FloatTensor([float(item['collision_energy']) for item in batch]),
        'instruments': torch.FloatTensor([item['instrument'] for item in batch]),
        'masses': torch.nn.utils.rnn.pad_sequence([item['masses'] for item in batch], batch_first=True),
        'adduct_mass_shifts': torch.from_numpy(np.stack([item['adduct_mass_shift'] for item in batch])).float(),
        'atom_form_vecs': torch.cat([item['atom_form_vecs'] for item in batch], dim=0),
        'root_form_vecs': torch.stack([item['root_form_vec'] for item in batch], dim=0),
        'atom_hs': torch.nn.utils.rnn.pad_sequence([item['atom_hs'] for item in batch], batch_first=True),
        'total_hs': torch.LongTensor([item['total_hs'] for item in batch]),
        'adj_matrices': adj,
    }


def expand_graphormer(compact):
    """Dense Graphormer inputs (on the tensors' device) identical to the stock collate."""
    table = compact['bond_table']
    return {
        'x': compact['x'],
        'attn_bias': compact['attn_bias'],
        'attn_edge_type': table[compact['edge_id'].long()],
        'spatial_pos': compact['spatial_pos'].long(),
        'degree': compact['degree'].long(),
        'edge_input': table[compact['path_id'].long()],
    }
