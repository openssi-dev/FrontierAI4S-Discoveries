"""Linear closed-loop analysis of the fast loops (vertical loop on P6 + coil-current tracking) on the plant
linearisations, with the deployed flux-map estimator in the loop (dead channels of each plant) and a supply delay.

The vertical controller is a small discrete LTI system  xc' = Ac xc + Bc y,  u6 = Cc xc + Dc y  with
y = [ZI_est (Zcur * Ip estimate, deviation), I6 (P6 current deviation)].

    python lab/vlin.py --plants 'runs/st1/plant_*_91*.npz' --grid
"""
import argparse
import glob
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DT = 5e-4
N_CTRL = 11


class Plant:
    def __init__(self, f, model="models/v2_r48.npz", est_lam=1.0, tau_c=0.015, truth=False):
        import ctl_v2
        d = np.load(f, allow_pickle=False)
        g = lambda k: np.asarray(d[k], float)
        self.meta = json.loads(str(d["meta"]))
        M, B = g("M"), g("B")
        n = self.n = M.shape[0]
        inv = np.linalg.inv(M + DT * np.eye(n))
        self.Ad = inv @ M
        self.Bd = inv @ B * DT
        self.norm = float(d["norm"])
        self.ip = float(g("x0")[-1] * self.norm)
        dead = np.asarray(d["dead"], bool)
        self.cz_true = g("Cx")[74] * self.ip
        if truth:
            with np.load(model) as parameters:
                resistance, inductance = parameters["R"], parameters["L"]
            self.cz_est = None
            self.cz = self.cz_true
        else:
            c = ctl_v2.Ctl(model=model, est_lam=est_lam, f32=0)
            resistance, inductance = c.R, c.L
            x = np.ones(513)
            x[:500][dead] = 0.0
            c._estimator(x)
            wz = c.Vn[ctl_v2.O_Z].astype(float) @ c.P.astype(float)
            cz = wz[:500] @ g("Hx")
            cz[:12] += wz[500:512]
            cz[-1] += wz[512] * self.norm
            self.cz_est = cz
            self.cz = cz
        self.Kc = np.zeros((12, n))
        self.Kc[:N_CTRL, :N_CTRL] = np.diag(resistance[:N_CTRL]) - inductance[:N_CTRL, :N_CTRL] / tau_c
        self.case, self.seed = self.meta["case"], self.meta["seed"]
        self.delay = int(self.meta["supply_delay_steps"])

    def closed(self, ctl, delay):
        """Closed-loop matrix for the vertical controller ctl = (Ac, Bc, Cc, Dc)."""
        Ac, Bc, Cc, Dc = ctl
        n, nc = self.n, Ac.shape[0]
        Cy = np.zeros((2, n)); Cy[0] = self.cz; Cy[1, 11] = 1.0
        N = n + nc + 12 * delay
        A = np.zeros((N, N))
        Ku = self.Kc.copy()                    # u = Ku x + e6 (Cc xc + Dc Cy x)
        Ku[11] = Dc @ Cy
        Kxc = np.zeros((12, nc)); Kxc[11] = Cc
        A[:n, :n] = self.Ad
        if delay == 0:
            A[:n, :n] += self.Bd @ Ku
            A[:n, n:n + nc] = self.Bd @ Kxc
        else:
            o = n + nc
            A[:n, o:o + 12] = self.Bd
            for j in range(delay - 1):
                A[o + 12 * j:o + 12 * (j + 1), o + 12 * (j + 1):o + 12 * (j + 2)] = np.eye(12)
            A[o + 12 * (delay - 1):o + 12 * delay, :n] = Ku
            A[o + 12 * (delay - 1):o + 12 * delay, n:n + nc] = Kxc
        A[n:n + nc, :n] = Bc @ Cy
        A[n:n + nc, n:n + nc] = Ac
        return A

    def growth(self, ctl, delay):
        ev = np.linalg.eigvals(self.closed(ctl, delay))
        i = int(np.argmax(np.abs(ev)))
        return float(np.log(max(abs(ev[i]), 1e-12)) / DT), float(abs(np.angle(ev[i])) / (2 * np.pi * DT))


def pd(kp, kd, ki=0.0, tau_f=0.0, k_i6=0.0, kdd=0.0):
    """u6 = -kp ZI + kd d(ZI_f)/dt + ki int(-ZI) - k_i6 I6 + kdd d2(ZI)/dt2  (kd < 0 as in the controller).

    States: [ZI_prev, int, ZI_f (low-pass, only if tau_f > 0), ZI_prev2]."""
    a = DT / (tau_f + DT) if tau_f > 0 else 1.0
    # filtered signal f_k = f_{k-1} + a (y_k - f_{k-1}); derivative = (f_k - f_{k-1}) / DT = a (y_k - f_{k-1}) / DT
    Ac = np.zeros((4, 4)); Bc = np.zeros((4, 2)); Cc = np.zeros(4); Dc = np.zeros(2)
    # state 0: f_{k-1}
    Ac[0, 0] = 1 - a; Bc[0, 0] = a
    Dc[0] = -kp + kd * a / DT; Cc[0] = -kd * a / DT
    # state 1: integral of -ZI
    Ac[1, 1] = 1.0; Bc[1, 0] = -DT; Cc[1] = ki; Dc[0] += -ki * DT
    # states 2, 3: y_{k-1}, y_{k-2}
    Bc[2, 0] = 1.0; Ac[3, 2] = 1.0
    Dc[0] += kdd / DT ** 2; Cc[2] += -2 * kdd / DT ** 2; Cc[3] += kdd / DT ** 2
    Dc[1] = -k_i6
    return Ac, Bc, Cc, Dc


def load(pattern, workers=32, **kw):
    files = sorted(glob.glob(pattern))
    return [Plant(f, **kw) for f in files]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plants", default="runs/st1/plant_*_91[0-2]*.npz")
    ap.add_argument("--truth", type=int, default=0)
    ap.add_argument("--tau-c", type=float, default=0.015)
    ap.add_argument("--kp", default="0.001,0.002,0.003,0.0045,0.006")
    ap.add_argument("--kd", default="-2e-6,-3.5e-6,-5e-6,-7.5e-6,-1e-5,-1.5e-5")
    ap.add_argument("--delays", default="0,1,2,3")
    ap.add_argument("--tau-f", type=float, default=0.0)
    ap.add_argument("--k-i6", type=float, default=0.0)
    ap.add_argument("--ki", type=float, default=0.05)
    a = ap.parse_args()
    plants = load(a.plants, truth=bool(a.truth), tau_c=a.tau_c)
    kps = [float(v) for v in a.kp.split(",")]; kds = [float(v) for v in a.kd.split(",")]
    print(f"{len(plants)} plants; cells: number of unstable plants (growth > 0) / worst growth [1/s]")
    for delay in [int(v) for v in a.delays.split(",")]:
        print(f"delay {delay}:   cols kd {kds}")
        for kp in kps:
            row = []
            for kd in kds:
                g = np.array([p.growth(pd(kp, kd, a.ki, a.tau_f, a.k_i6), delay)[0] for p in plants])
                row.append(f"{int((g > 0).sum()):4d}/{g.max():6.0f}")
            print(f"   kp {kp:7.4f}: " + "  ".join(row))


if __name__ == "__main__":
    main()
