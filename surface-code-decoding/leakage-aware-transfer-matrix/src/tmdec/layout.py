"""Detector layout derived from the ideal circuit only (no DEM needed at inference)."""
from __future__ import annotations
import numpy as np
import stim


class Layout:
    def __init__(self, circuit: stim.Circuit, distance: int, rounds: int):
        self.d, self.R = distance, rounds
        S = distance ** 2 - 1
        self.S = S
        coords = circuit.get_detector_coordinates()
        qc = circuit.get_final_qubit_coordinates()
        spatial = None
        for inst in circuit.flattened():
            if inst.name in ('M', 'MZ', 'MR', 'MRZ', 'MX', 'MRX'):
                spatial = sorted(tuple(qc[t.value][:2]) for t in inst.targets_copy())
                break
        if spatial is None or len(spatial) != S:
            raise ValueError('cannot identify ancilla coordinates')
        self.spatial = spatial
        slot = {c: i for i, c in enumerate(spatial)}
        nd = circuit.num_detectors
        if nd != rounds * S:
            raise ValueError('unexpected detector count')
        self.nd = nd
        self.det_t = np.zeros(nd, np.int64)
        self.det_s = np.zeros(nd, np.int64)
        for k, c in coords.items():
            self.det_t[k] = int(c[2])
            self.det_s[k] = slot[(c[0], c[1])]
        on = np.zeros(S, bool)
        on[self.det_s[self.det_t == 0]] = True
        self.on = on

    def events(self, packed: np.ndarray) -> np.ndarray:
        bits = np.unpackbits(packed, axis=1, count=self.nd, bitorder='little')
        out = np.zeros((len(bits), self.R + 1, self.S), np.uint8)
        out[:, self.det_t, self.det_s] = bits
        return out

    def sig(self, packed: np.ndarray, slots) -> np.ndarray:
        ev = self.events(packed)
        w = (1 << np.arange(len(slots))).astype(np.int32)
        return (ev[:, :, list(slots)].astype(np.int32) * w).sum(-1).astype(np.int32)
