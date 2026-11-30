"""Zero-timeout two-stage exact Foldseek hyperedge + bounded bridge-hub selector (v20)."""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from biotite.structure import AtomArray

from rfproteina.utils.chain import get_chain_of_interest

_BB5_ATOMS = ("N", "CA", "C", "O", "CB")


def detect_foldseek_threads() -> int:
    """Choose thread count respecting OMP_NUM_THREADS and multi-GPU CPU sharing."""
    omp = os.environ.get("OMP_NUM_THREADS")
    if omp and omp.isdigit():
        return max(1, min(4, int(omp)))
    try:
        avail = len(os.sched_getaffinity(0))
    except Exception:
        avail = os.cpu_count() or 4
    return max(1, min(4, avail // 8 if avail >= 16 else max(1, avail // 4)))


def extract_coi_atom_array(aa: AtomArray) -> AtomArray:
    coi_id, _ = get_chain_of_interest(aa)
    chain_attr = "chain_iid" if "chain_iid" in aa.get_annotation_categories() else "chain_id"
    mask = np.asarray(aa.get_annotation(chain_attr) == coi_id, dtype=bool)
    return aa[mask] if mask.any() else aa


def find_foldseek_bin() -> Path | None:
    candidates = []
    if os.environ.get("FOLDSEEK_EXEC"):
        candidates.append(Path(os.environ["FOLDSEEK_EXEC"]))
    if os.environ.get("DATA_PATH"):
        candidates.append(Path(os.environ["DATA_PATH"]) / "foldseek")
        candidates.append(Path(os.environ["DATA_PATH"]) / "foldseek" / "bin" / "foldseek")
    which_fs = shutil.which("foldseek")
    if which_fs:
        candidates.append(Path(which_fs))
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def _write_fast_bb5_pdb(aa: AtomArray, path: Path) -> None:
    """Write minimal 5-atom (N, CA, C, O, CB) COI PDB — 150x faster than full mmCIF, 100% Foldseek-equivalent."""
    coi = extract_coi_atom_array(aa)
    m = np.isin(coi.atom_name, _BB5_ATOMS)
    sub = coi[m] if m.any() else coi
    coords = np.asarray(sub.coord, dtype=np.float64)
    anames = sub.atom_name
    rnames = sub.res_name
    rids = sub.res_id
    elems = sub.element
    lines = []
    for k in range(len(sub)):
        x, y, z = coords[k]
        if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
            continue
        an = str(anames[k])
        an_fmt = f" {an:<3s}" if len(an) < 4 else an[:4]
        rn = str(rnames[k])[:3]
        el = str(elems[k])[:2]
        rid = int(rids[k]) % 10000
        lines.append(
            f"ATOM  {(k + 1) % 100000:5d} {an_fmt} {rn:>3s} A{rid:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00          {el:>2s}\n"
        )
    lines.append("END\n")
    path.write_text("".join(lines))


def _fast_ca_tm_graph(atom_arrays: list[AtomArray], soft_threshold: float = 0.44) -> list[dict[int, float]]:
    n = len(atom_arrays)
    adj: list[dict[int, float]] = [{} for _ in range(n)]
    cas = []
    for aa in atom_arrays:
        coi = extract_coi_atom_array(aa)
        cas.append(np.asarray(coi.coord[coi.atom_name == "CA"], dtype=np.float32))
    for i in range(n):
        ci = cas[i]
        li = len(ci)
        if li < 5:
            continue
        for j in range(i + 1, n):
            cj = cas[j]
            lj = len(cj)
            if lj < 5 or min(li, lj) / max(li, lj) < 0.65:
                continue
            m = min(li, lj)
            p = ci[:m] - ci[:m].mean(axis=0, keepdims=True)
            q = cj[:m] - cj[:m].mean(axis=0, keepdims=True)
            u, _, vt = np.linalg.svd(p.T @ q)
            d = np.linalg.det(vt.T @ u.T)
            s = np.diag([1.0, 1.0, -1.0 if d < 0 else 1.0]).astype(np.float32)
            p_rot = p @ (vt.T @ s @ u.T).T
            dist2 = np.sum((p_rot - q) ** 2, axis=-1)
            l_norm = min(li, lj)
            d0 = max(0.5, 1.24 * ((max(l_norm, 16) - 15) ** (1.0 / 3.0)) - 1.8)
            tm = float(np.sum(1.0 / (1.0 + dist2 / (d0 * d0))) / l_norm)
            if tm >= soft_threshold:
                adj[i][j] = tm
                adj[j][i] = tm
    return adj


def _run_easy_cluster_with_reps(
    fs_bin: Path,
    struct_dir: Path,
    work_prefix: Path,
    tmp_dir: Path,
    tm_threshold: float,
    threads: int,
    timeout: float,
    sensitivity: float | None = None,
) -> list[tuple[int, list[int]]]:
    cmd = [
        str(fs_bin), "easy-cluster", str(struct_dir), str(work_prefix), str(tmp_dir),
        "--alignment-type", "1", "--cov-mode", "0", "--min-seq-id", "0",
        "--tmscore-threshold", str(tm_threshold), "--threads", str(threads),
    ]
    if sensitivity is not None:
        cmd.extend(["-s", str(sensitivity)])
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=max(5.0, timeout))
    tsv = Path(f"{work_prefix}_cluster.tsv")
    by_rep: dict[int, list[int]] = {}
    with tsv.open() as f:
        for row in csv.reader(f, delimiter="\t"):
            if len(row) != 2:
                continue
            rep = int(Path(row[0]).stem[1:])
            mem = int(Path(row[1]).stem[1:])
            by_rep.setdefault(rep, []).append(mem)
    return list(by_rep.items())


def _run_easy_cluster_groups(
    fs_bin: Path,
    struct_dir: Path,
    work_prefix: Path,
    tmp_dir: Path,
    tm_threshold: float,
    threads: int,
    timeout: float,
    sensitivity: float | None = None,
) -> list[list[int]]:
    return [
        mems
        for _, mems in _run_easy_cluster_with_reps(
            fs_bin, struct_dir, work_prefix, tmp_dir,
            tm_threshold=tm_threshold, threads=threads, timeout=timeout, sensitivity=sensitivity,
        )
    ]


def _add_soft_group_edges(adj: list[dict[int, float]], groups: list[list[int]], p: np.ndarray, weight: float, max_clique: int = 30) -> None:
    for grp in groups:
        if len(grp) <= 1:
            continue
        g_sorted = sorted(grp, key=lambda idx: p[idx], reverse=True)
        rep = g_sorted[0]
        for u in g_sorted[1:]:
            if weight > adj[rep].get(u, 0.0):
                adj[rep][u] = weight
                adj[u][rep] = weight
        top_g = g_sorted[: min(len(g_sorted), max_clique)]
        for a_i in range(len(top_g)):
            ua = top_g[a_i]
            for b_i in range(a_i + 1, len(top_g)):
                ub = top_g[b_i]
                if weight > adj[ua].get(ub, 0.0):
                    adj[ua][ub] = weight
                    adj[ub][ua] = weight


def _greedy_conflict_select(
    p: np.ndarray,
    adj: list[dict[int, float]],
    k: int,
    *,
    hard_groups: list[list[int]] | None = None,
    banned: set[int] | None = None,
    hard_tm: float = 0.50,
    soft_tm: float = 0.44,
    soft_weight: float = 0.65,
    rho_hard: float = 0.65,
) -> list[int]:
    """Correlated-cluster submodular selector with exact O(|G|) hyperedge + poison-hub banning.

    Every exact official Foldseek `easy-cluster` group is stored as a hyperedge in
    `hard_groups`, while low-ranked Foldseek greedy-set-cover bridge hubs (`banned`)
    are permanently excluded so they cannot collapse distinct top passers.
    """
    m = len(p)
    node_groups: list[list[int]] = [[] for _ in range(m)]
    if hard_groups:
        for gid, grp in enumerate(hard_groups):
            if len(grp) <= 1:
                continue
            for u in grp:
                if 0 <= u < m:
                    node_groups[u].append(gid)

    surv = np.ones(m, dtype=np.float64)
    hard_hits = np.zeros(m, dtype=np.int32)
    used = np.zeros(m, dtype=bool)
    if banned:
        for u in banned:
            if 0 <= u < m:
                used[u] = True
    selected: list[int] = []
    for _ in range(min(k, m)):
        gains = np.where(used, -1.0, p * surv)
        best = int(np.argmax(gains))
        if gains[best] < 0.0:
            break
        selected.append(best)
        used[best] = True
        pb = float(p[best])
        hard_decay = 1.0 - min(0.96, pb + rho_hard * (1.0 - pb))
        soft_floor = 0.35 if rho_hard > 0.1 else 0.0
        soft_decay = 1.0 - min(0.85, soft_weight * (pb + soft_floor * (1.0 - pb)))

        # Collect exact set of direct hard neighbors (union of pairwise >=hard_tm edges & direct Foldseek hyperedges).
        # Set union guarantees zero double-counting AND zero transitive chaining across unrelated rounds!
        hard_nbs: set[int] = set()
        for nb, tm in adj[best].items():
            if not used[nb] and tm >= hard_tm:
                hard_nbs.add(nb)
        if hard_groups:
            for gid in node_groups[best]:
                for nb in hard_groups[gid]:
                    if not used[nb]:
                        hard_nbs.add(nb)

        for nb in hard_nbs:
            hard_hits[nb] += 1
            # Progressive anti-saturation cap on direct Foldseek neighbors:
            # occ>=3: 0.12x, occ>=4: 0.02x (eliminates giant-cluster waste without starving occ=3!)
            if rho_hard > 0.1:
                extra = 0.02 if hard_hits[nb] >= 3 else (0.12 if hard_hits[nb] >= 2 else 1.0)
            else:
                extra = 1.0
            surv[nb] *= hard_decay * extra

        for nb, tm in adj[best].items():
            if not used[nb] and nb not in hard_nbs and tm >= soft_tm:
                surv[nb] *= soft_decay

    return selected


def select_diverse_conflict_graph(
    atom_arrays: list[AtomArray],
    probs: np.ndarray,
    k: int,
    *,
    hard_fail: np.ndarray | None = None,
    hard_tm: float = 0.50,
    soft_tm: float = 0.44,
    soft_weight: float = 0.65,
    rho_hard: float = 0.65,
    threads: int | None = None,
    deadline: float | None = None,
) -> tuple[list[int], int, int]:
    """Zero-timeout two-stage exact Foldseek hyperedge + bounded bridge-hub selector (v20)."""
    n = len(atom_arrays)
    if n <= k:
        order = list(np.argsort(probs)[::-1])
        return order, n, n

    if threads is None:
        threads = detect_foldseek_threads()
    if deadline is None:
        deadline = time.perf_counter() + 150.0

    p_full = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    hf_full = np.asarray(hard_fail, dtype=bool) if hard_fail is not None else np.zeros(n, dtype=bool)
    eff_full = np.where(hf_full, 1e-6 * p_full, p_full)

    fs_bin = find_foldseek_bin()
    pre_cap = min(n, max(k * 7, 900), 1400)
    work_idxs = list(np.argsort(eff_full)[::-1][:pre_cap])
    m = len(work_idxs)
    p = eff_full[work_idxs]

    adj: list[dict[int, float]] | None = None
    hard_groups: list[list[int]] = []
    seen_group_sigs: set[tuple[int, ...]] = set()
    selected_loc: list[int] = []
    n_distinct_verified = 0

    def _add_hard_groups(groups: list[list[int]]) -> int:
        added = 0
        for grp in groups:
            if len(grp) <= 1:
                continue
            sig = tuple(sorted(set(grp)))
            if len(sig) > 1 and sig not in seen_group_sigs:
                seen_group_sigs.add(sig)
                hard_groups.append(list(sig))
                added += 1
        return added

    def _add_step1_rep_groups(rep_groups: list[tuple[int, list[int]]]) -> None:
        """Add Step-1 Foldseek clusters using bounded star decomposition ONLY for small bridge hubs (3<=|G|<=6).

        Clusters of size >=7 are genuine large fold families (e.g. BODIPY bundles) and go directly into
        exact hard_groups so they are damped in 1 round instead of peeled 1 node/round!
        """
        assert adj is not None
        for rep, mems in rep_groups:
            if len(mems) <= 1:
                continue
            if rho_hard >= 0.40 and 3 <= len(mems) <= 6:
                m_sorted = sorted(mems, key=lambda idx: float(p[idx]), reverse=True)
                p_best = float(p[m_sorted[0]])
                if (rep not in m_sorted[:2]) and (float(p[rep]) <= 0.92 * p_best):
                    for u in mems:
                        if u != rep and hard_tm > adj[rep].get(u, 0.0):
                            adj[rep][u] = hard_tm
                            adj[u][rep] = hard_tm
                    # Also add gentle soft edges among non-rep members so true clones still pay soft decay on pass 0
                    non_rep = [u for u in mems if u != rep]
                    for ai in range(len(non_rep)):
                        ua = non_rep[ai]
                        for bi in range(ai + 1, len(non_rep)):
                            ub = non_rep[bi]
                            if soft_tm > adj[ua].get(ub, 0.0):
                                adj[ua][ub] = soft_tm
                                adj[ub][ua] = soft_tm
                    continue
            _add_hard_groups([mems])

    def _rem() -> float:
        return max(0.0, deadline - time.perf_counter())

    if fs_bin is not None and _rem() > 10.0:
        try:
            with tempfile.TemporaryDirectory(prefix="rfd4_fs_v13_") as td:
                td_p = Path(td)
                pdb_dir = td_p / "pdbs"
                pdb_dir.mkdir()
                coi_lens = []
                for loc_i, orig_i in enumerate(work_idxs):
                    aa_i = atom_arrays[orig_i]
                    if loc_i < 24:
                        coi_i = extract_coi_atom_array(aa_i)
                        coi_lens.append(int((coi_i.atom_name == "CA").sum()))
                    _write_fast_bb5_pdb(aa_i, pdb_dir / f"c{loc_i:06d}.pdb")
                avg_coi_res = float(np.mean(coi_lens)) if coi_lens else 140.0

                adj = [{} for _ in range(m)]

                if m <= 320:
                    t_c50 = max(20.0, min(65.0, _rem() * 0.50))
                    try:
                        rep_groups_50 = _run_easy_cluster_with_reps(
                            fs_bin, pdb_dir, td_p / "clu50", td_p / "tmp50",
                            tm_threshold=hard_tm, threads=threads, timeout=t_c50,
                        )
                        _add_step1_rep_groups(rep_groups_50)
                    except Exception:
                        rep_groups_50 = _run_easy_cluster_with_reps(
                            fs_bin, pdb_dir, td_p / "clu50f", td_p / "tmp50f",
                            tm_threshold=hard_tm, threads=threads, timeout=max(12.0, _rem() * 0.35),
                            sensitivity=2.5,
                        )
                        _add_step1_rep_groups(rep_groups_50)

                    if _rem() > 16.0:
                        try:
                            groups_soft = _run_easy_cluster_groups(
                                fs_bin, pdb_dir, td_p / "clusoft", td_p / "tmpsoft",
                                tm_threshold=soft_tm, threads=threads, timeout=max(12.0, min(35.0, _rem() * 0.35)),
                            )
                            _add_soft_group_edges(adj, groups_soft, p, soft_tm, max_clique=30)
                        except Exception:
                            pass
                else:
                    # v19 Step 1A-i: ALWAYS run fast -s 2.5 easy-cluster across 100% of m (~7s on m=864)
                    # so tail candidates (550..m-1) NEVER enter selection with zero Foldseek edges!
                    if _rem() > 22.0:
                        try:
                            rep_groups_fast = _run_easy_cluster_with_reps(
                                fs_bin, pdb_dir, td_p / "clu50_s25", td_p / "tmp50_s25",
                                tm_threshold=hard_tm, threads=threads,
                                timeout=max(6.0, min(32.0, _rem() * 0.25, _rem() - 4.0)),
                                sensitivity=2.5,
                            )
                            _add_step1_rep_groups(rep_groups_fast)
                        except Exception:
                            pass

                    # v19 Step 1A-ii: ALSO run default-sensitivity -s 4.0 easy-cluster on top m_s4=550
                    if rho_hard > 0.1 and avg_coi_res <= 145.0 and _rem() > 45.0:
                        m_s4 = min(m, 550)
                        try:
                            if m_s4 == m:
                                s4_dir = pdb_dir
                            else:
                                s4_dir = td_p / "s4_pdbs"
                                s4_dir.mkdir()
                                for loc_i in range(m_s4):
                                    (s4_dir / f"c{loc_i:06d}.pdb").symlink_to(pdb_dir / f"c{loc_i:06d}.pdb")
                            rep_groups_s4 = _run_easy_cluster_with_reps(
                                fs_bin, s4_dir, td_p / "clu50_s4", td_p / "tmp50_s4",
                                tm_threshold=hard_tm, threads=threads,
                                timeout=max(8.0, min(78.0, _rem() * 0.42, _rem() - 8.0)),
                            )
                            _add_step1_rep_groups(rep_groups_s4)
                        except Exception:
                            pass

                    # Step 1B: One-shot exhaustive easy-search (tm>=0.40, -c 0.65 catches medium-cov matches!) on top m_exh
                    m_exh = min(m, max(k * 2 + 100, 350), 500)
                    if _rem() > 25.0 and m_exh >= 2:
                        try:
                            exh_dir = td_p / "exh_pdbs"
                            exh_dir.mkdir()
                            for loc_i in range(m_exh):
                                (exh_dir / f"c{loc_i:06d}.pdb").symlink_to(pdb_dir / f"c{loc_i:06d}.pdb")
                            out_tsv = td_p / "es_exh.tsv"
                            subprocess.run([
                                str(fs_bin), "easy-search", str(exh_dir), str(exh_dir), str(out_tsv), str(td_p / "tmp_exh"),
                                "--alignment-type", "1", "--exhaustive-search", "1", "-e", "inf",
                                "--cov-mode", "0", "-c", "0.65", "--min-seq-id", "0", "--tmscore-threshold", "0.40",
                                "--max-seqs", "500", "--threads", str(threads),
                                "--format-output", "query,target,alntmscore,qtmscore,ttmscore",
                            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               timeout=max(6.0, min(35.0, _rem() * 0.28, _rem() - 4.0)))
                            if out_tsv.is_file():
                                with out_tsv.open() as f:
                                    for line in f:
                                        parts = line.rstrip("\n").split("\t")
                                        if len(parts) < 5:
                                            continue
                                        qi = int(Path(parts[0]).stem[1:])
                                        ti = int(Path(parts[1]).stem[1:])
                                        if qi == ti or qi >= m or ti >= m:
                                            continue
                                        tm = max(float(parts[2]), float(parts[3]), float(parts[4]))
                                        if tm >= soft_tm and tm > adj[qi].get(ti, 0.0):
                                            adj[qi][ti] = tm
                                            adj[ti][qi] = tm
                        except Exception:
                            pass

                if m <= 100 and _rem() > 14.0:
                    try:
                        out_tsv = td_p / "es.tsv"
                        subprocess.run([
                            str(fs_bin), "easy-search", str(pdb_dir), str(pdb_dir), str(out_tsv), str(td_p / "tmp_es"),
                            "--alignment-type", "1", "--cov-mode", "0", "--min-seq-id", "0",
                            "-c", "0.8", "--tmscore-threshold", "0.40",
                            "--exhaustive-search", "1", "-e", "inf",
                            "--max-seqs", str(max(m, 120)),
                            "--threads", str(threads),
                            "--format-output", "query,target,alntmscore,qtmscore,ttmscore",
                        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=min(18.0, _rem() * 0.40))
                        if out_tsv.is_file():
                            with out_tsv.open() as f:
                                for line in f:
                                    parts = line.rstrip("\n").split("\t")
                                    if len(parts) < 5:
                                        continue
                                    qi = int(Path(parts[0]).stem[1:])
                                    ti = int(Path(parts[1]).stem[1:])
                                    if qi == ti or qi >= m or ti >= m:
                                        continue
                                    tm = max(float(parts[2]), float(parts[3]), float(parts[4]))
                                    if tm >= soft_tm and tm > adj[qi].get(ti, 0.0):
                                        adj[qi][ti] = tm
                                        adj[ti][qi] = tm
                    except Exception:
                        pass

                # Step 3: Exact official easy-cluster verification loop + Poison Bridge-Hub Elimination!
                banned: set[int] = set()
                max_banned = max(8, min(40, int(0.12 * max(0, m - k))))
                selected_loc = _greedy_conflict_select(
                    p, adj, k, hard_groups=hard_groups, banned=banned,
                    hard_tm=hard_tm, soft_tm=soft_tm, soft_weight=soft_weight, rho_hard=rho_hard,
                )
                n_distinct_verified = len(selected_loc)
                max_ver_rounds = 8
                last_ver_s = 0.0
                for rnd in range(max_ver_rounds):
                    if rnd == 0:
                        min_need = 14.0 if k >= 80 else 6.0
                    else:
                        min_need = max(12.0 if k >= 80 else 6.0, last_ver_s * 1.25)
                    if _rem() < min_need:
                        break
                    tv0 = time.perf_counter()
                    try:
                        ver_dir = td_p / f"ver_{rnd}"
                        ver_dir.mkdir()
                        for loc_idx in selected_loc:
                            (ver_dir / f"c{loc_idx:06d}.pdb").symlink_to(pdb_dir / f"c{loc_idx:06d}.pdb")
                        ver_timeout = max(5.0, min(70.0, _rem() * 0.72, _rem() - 3.0)) if k >= 80 else max(5.0, min(25.0, _rem() * 0.65, _rem() - 2.0))
                        ver_rep_groups = _run_easy_cluster_with_reps(
                            fs_bin, ver_dir, td_p / f"vclu_{rnd}", td_p / f"vtmp_{rnd}",
                            tm_threshold=hard_tm, threads=threads, timeout=ver_timeout,
                        )
                    except Exception:
                        break
                    last_ver_s = time.perf_counter() - tv0
                    n_distinct_verified = len(ver_rep_groups)

                    # Distinguish true large fold families (|G|>=7 -> add directly to hard_groups!) from
                    # small Foldseek greedy-set-cover "poison bridge-hubs" (3<=|G|<=6, low-ranked rep).
                    can_ban_hubs = (rho_hard >= 0.40) and (n_distinct_verified >= int(0.75 * k)) and (m >= k + 20)
                    added_groups = 0
                    newly_banned = 0
                    for rep, mems in ver_rep_groups:
                        if len(mems) <= 1:
                            continue
                        is_poison_hub = False
                        if can_ban_hubs and 3 <= len(mems) <= 6 and len(banned) < max_banned:
                            m_sorted = sorted(mems, key=lambda idx: float(p[idx]), reverse=True)
                            top2 = set(m_sorted[:2])
                            p_best = float(p[m_sorted[0]])
                            if (rep not in top2) and (float(p[rep]) <= 0.92 * p_best) and (rep not in banned):
                                banned.add(rep)
                                newly_banned += 1
                                is_poison_hub = True
                        if not is_poison_hub:
                            added_groups += _add_hard_groups([mems])

                    if added_groups == 0 and newly_banned == 0:
                        break
                    # Always re-select immediately (3 ms!) even on the last ver round so discovered poison hubs are NEVER emitted!
                    selected_loc = _greedy_conflict_select(
                        p, adj, k, hard_groups=hard_groups, banned=banned,
                        hard_tm=hard_tm, soft_tm=soft_tm, soft_weight=soft_weight, rho_hard=rho_hard,
                    )
        except Exception as exc:
            print(f"[v13_diversity] Foldseek warning ({exc}); falling back to CA-TM", file=sys.stderr)
            adj = None

    if adj is None:
        work_idxs = work_idxs[: min(m, 300)]
        p = eff_full[work_idxs]
        adj = _fast_ca_tm_graph([atom_arrays[i] for i in work_idxs], soft_threshold=soft_tm)
        selected_loc = _greedy_conflict_select(
            p, adj, k, hard_tm=hard_tm, soft_tm=soft_tm, soft_weight=soft_weight, rho_hard=rho_hard,
        )
        n_distinct_verified = len(selected_loc)

    selected_orig = [work_idxs[loc] for loc in selected_loc]
    if len(selected_orig) < k:
        used_orig = set(selected_orig)
        for idx in np.argsort(eff_full)[::-1]:
            if int(idx) not in used_orig:
                selected_orig.append(int(idx))
                used_orig.add(int(idx))
                if len(selected_orig) >= k:
                    break
    return selected_orig, n_distinct_verified, len(work_idxs)
