"""Collect labeled nonlinear trajectories; no privileged quantities reach the policy.

One subprocess per episode, saved in chunks so a stalled solver does not lose data.
Use separate training seeds; official replay remains evaluation/harbor_verify.py.
"""
import argparse
import concurrent.futures
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/workspace')
sys.path[:0] = [str(ROOT), str(ROOT / 'baseline/shape_vc')]


def episode(a):
    import numpy as np
    from tokagym import TokamakMagneticEnv
    import common as lab
    rz = a.randomization
    if rz not in ('visible', 'none'):
        rz = json.loads(Path(rz).read_text())['randomization']
    case, seed = a.cases[0], a.seeds[0]
    out = Path(a.out) / f'{case}_{seed}'
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    env = TokamakMagneticEnv(case, randomization=rz, solver=a.solver)
    # A package may contain helper modules alongside policy.py. Prefer those exact copies,
    # just as infer.sh does, rather than identically named research-source modules.
    sys.path.insert(0,str(Path(a.package).resolve()))
    ctl = lab.PkgAdapter(a.package)
    (out / 'loaded_modules.json').write_text(json.dumps(
        {k:str(getattr(m,'__file__','')) for k,m in sys.modules.items()
         if k in ('flux_runtime','flux_geometry','compact_flux','moment','residual')},indent=2))
    obs, info = env.reset(seed=seed)
    partial_delay_action=None;partial_delay_record=None
    if a.diagnostic_supply:
        # Post-reset causal intervention: preserve the sampled equilibrium,
        # handover, diagnostics, RNG state and all other plant mechanisms.
        intervention=a.diagnostic_supply
        if intervention in ('delay','all'):env._delay=0
        if intervention in ('offset','all'):env._supply_offset.fill(0.)
        if intervention in ('slew','all'):env.randomization['supply_slew_rel_per_step']=0.
        if intervention in ('stiction','all'):env.randomization['supply_stuck_current_rel']=0.
        if intervention in ('delay_p6','delay_nonvertical'):
            from partial_supply_delay import install
            channels=[11] if intervention=='delay_p6' else list(range(11))
            partial_delay_action,partial_delay_record=install(env,channels)
        reference=Path('/workspace/research/r065-wide-suite')/f'{case}_{seed}'/'chunk_0000.npz'
        initial_error=float(np.max(abs(obs-np.load(reference)['obs'][0])))
        assert initial_error<1e-8,initial_error
        info=dict(info,diagnostic_supply_intervention=intervention,initial_reference_max_error=initial_error)
    ctl.reset(env, info)
    diagnostic_radii=a.diagnostic_truth_geometry or a.diagnostic_truth_radii
    diagnostic_xpoints=a.diagnostic_truth_geometry or a.diagnostic_truth_xpoints
    if a.diagnostic_truth_centroid or diagnostic_radii or diagnostic_xpoints or a.diagnostic_clean_magnetics:
        # Causal research ablation only. This is intentionally privileged and
        # cannot be a submitted controller or a benchmark result.
        original_predict=ctl.c.est.predict
        def predict_with_true_centroid(obs, points, xpoints):
            observer_obs=obs
            if a.diagnostic_clean_magnetics:
                observer_obs=obs.copy();observer_obs[:500]=lab.clean_probes(env)
            prediction=original_predict(observer_obs,points,xpoints).copy()
            assert prediction.shape==(37,)
            eq=env.stepping.eq1
            if a.diagnostic_truth_centroid:prediction[36]=float(eq.Zcurrent())
            if diagnostic_radii:
                from tokagym import cases as diagnostic_cases
                contour=diagnostic_cases.boundary_contour(eq)
                angles=np.arctan2(points[:,1],points[:,0]-.95)
                radii=lab.ray_radii(contour,ang=angles)
                valid=np.isfinite(radii);prediction[:32][valid]=radii[valid]
            if diagnostic_xpoints:
                critical=np.asarray(eq.xpt)
                if len(critical):
                    for j,target in enumerate(xpoints):
                        prediction[32+2*j:34+2*j]=critical[np.argmin(np.linalg.norm(critical[:,:2]-target,axis=1)),:2]
            return prediction
        ctl.c.est.predict=predict_with_true_centroid
    (out / 'setup.json').write_text(json.dumps(info, default=lambda x: np.asarray(x).tolist()))
    rows = []
    field_rows = []
    trace = []
    chunk = 0
    profiler=None
    intervention_command=None
    intervention_response=[]
    if a.profile:
        import cProfile
        profiler=cProfile.Profile()
    def save():
        nonlocal chunk, rows, field_rows
        if not rows:
            return
        tmp=out / f'.chunk_{chunk:04d}.npz'
        np.savez_compressed(tmp, **{k: np.array([r[k] for r in rows]) for k in rows[0]})
        os.replace(tmp,out / f'chunk_{chunk:04d}.npz')
        if field_rows:
            tmp=out / f'.fields_{chunk:04d}.npz'
            np.savez_compressed(tmp, **{k: np.array([r[k] for r in field_rows]) for k in field_rows[0]})
            os.replace(tmp,out / f'fields_{chunk:04d}.npz')
        chunk += 1
        rows = []
        field_rows = []
    for step in range(min(a.steps or env.horizon, env.horizon)):
        tr = lab.truth(env)
        clean = lab.clean_probes(env)
        eq = env.stepping.eq1
        action = ctl.act(obs)
        if a.diagnostic_p6_intervention is not None and step>=a.diagnostic_intervention_step:
            if intervention_command is None:
                intervention_command=action.copy()
                intervention_command[11]+=a.diagnostic_p6_intervention
                assert np.all(np.abs(intervention_command)<=env.vmax)
            action=intervention_command.copy()
        if a.linear_models and step % 25 == 0:
            if a.refresh_linear_models and step:
                env.stepping.relinearise(verbose=False)
                eq=env.stepping.eq1
            st=env.stepping;ls=st.linearised_sol;pr=env.tokamak.probes
            key=pr.create_eq_key(eq)
            gm=np.vstack([pr.greens_psi_coils_floops.T,pr.greens_B_coils_oriented.T])
            gp=np.vstack([pr.greens_psi_plasma_floops[key].T,pr.greens_B_plasma_oriented[key].T])
            n=ls.Mmatrix.shape[0];B=np.zeros((n,12));B[:-1]=ls.Pm1Rm1[:,:12]
            Cobs=np.zeros((513,n));Cobs[:500]=gp@st.dIydI
            Cobs[:500,:-1]+=gm@st.evol_metal_curr.P
            Cobs[500:512,:-1]=st.evol_metal_curr.P[:12];Cobs[512,-1]=st.plasma_norm_factor
            lh=st.limiter_handler;one=lh.Iy_from_jtor(np.ones_like(eq.Z));zy=lh.Iy_from_jtor(eq.Z)/one
            ipy=st.Iy.sum();z0=(st.Iy*zy).sum()/ipy;cz=((zy-z0)@st.dIydI)/ipy
            c=ctl.c
            model=dict(M=ls.Mmatrix,B=B,Cobs=Cobs,Cz=cz,
                     A=c.A_all,S=c.S,dz_dI6=c.dz_dI6,ip=env._plasma_current(),
                     Cip=Cobs[512],L=c.L,R=c.R,delay=info['supply_delay_steps'],obs=obs,
                     step=step,truth_z=tr['zcur'],refreshed=a.refresh_linear_models)
            # Physical response supervision only requires the machine matrices
            # and diagnostic derivatives. Preserve legacy controller derivatives
            # where available without inventing them for nonlinear field decoders.
            if hasattr(c,'Wb'):
                Dy=c.Wb.T@(Cobs[c.est.keep]/c.est.sx[c.est.keep,None])
                model.update(Cz_est=Dy[-1],E=-Dy[:36])
            np.savez(out/f'linear_{step:04d}.npz',**model)
        rows.append(dict(obs=obs.copy(), clean=clean, rho=tr['rho'], xlow=tr['xlow'],
                         xup=tr['xup'], zcur=tr['zcur'], rcur=tr['rcur'],
                         gaps=np.asarray(env._gaps(eq, env.gap_height_at(env.t))),
                         xpt=np.asarray(eq.xpt)[:2, :3] if len(eq.xpt) >= 2 else np.full((2,3),np.nan),
                         probe_scale=env.probe_scale.copy(), action=action.copy(), step=step))
        if a.physics and step % 5 == 0:
            from tokagym import cases as cases_module
            poly=cases_module.boundary_contour(eq)
            field_rows.append(dict(step=step,psi=np.asarray(eq.psi(),np.float32),
                                   plasma_psi=np.asarray(eq.plasma_psi,np.float32),
                                   rho128=lab.ray_radii(poly,ang=np.linspace(-np.pi,np.pi,128,endpoint=False)),
                                   currents=env.stepping.vessel_currents_vec.copy(),
                                   true_I=env._coil_currents().copy(),ip=env._plasma_current(),
                                   target_gaps=env.gap_targets_at(env.t)[0],
                                   gap_z=env.gap_height_at(env.t),
                                   psi_axis=float(eq._profiles.psi_axis),psi_bndry=float(eq._profiles.psi_bndry)))
        if profiler is not None:profiler.enable()
        try:
            if partial_delay_action is not None:partial_delay_action(action)
            obs, reward, terminated, truncated, inf = env.step(action)
        finally:
            if profiler is not None:profiler.disable()
        if partial_delay_record is not None:
            rows[-1]['diagnostic_requested']=partial_delay_record['requested'].copy()
            rows[-1]['diagnostic_original_requested']=partial_delay_record['original_requested'].copy()
        trace.append({k: inf.get(k) for k in ('shape_rms','rin_error','rout_error','zx_error','ip_error_rel')})
        if a.diagnostic_p6_intervention is not None and step>=a.diagnostic_intervention_step:
            intervention_response.append(dict(future_step=step-a.diagnostic_intervention_step+1,
                true_z_m=float(env.stepping.eq1.Zcurrent()),ip=float(env._plasma_current()),
                coil_currents=env._coil_currents().tolist()))
        if (step + 1) % 25 == 0:
            save()
            progress = dict(case=case, seed=seed, steps=step+1, wall_s=time.monotonic()-started,
                            last=trace[-1])
            (out / 'progress.json').write_text(json.dumps(progress))
            print(json.dumps(progress), flush=True)
        if terminated or truncated:
            break
    save()
    if profiler is not None:
        import pstats
        profiler.dump_stats(str(out/'step-profile.prof'))
        with (out/'step-profile.txt').open('w') as stream:
            pstats.Stats(profiler,stream=stream).strip_dirs().sort_stats('cumulative').print_stats(60)
    summary = env.episode_summary()
    summary.update(case=case, seed=seed, wall_s=time.monotonic()-started,
                   trace=trace, collection_truncated=(step+1 < env.horizon and not terminated))
    if a.diagnostic_truth_centroid or diagnostic_radii or diagnostic_xpoints or a.diagnostic_clean_magnetics or a.diagnostic_supply or a.refresh_linear_models:
        summary.update(diagnostic_only=True,diagnostic_supply_intervention=a.diagnostic_supply,
                       benchmark_score_eligible=False)
    if a.diagnostic_truth_centroid or diagnostic_radii or diagnostic_xpoints or a.diagnostic_clean_magnetics:
        summary.update(diagnostic_only=True,privileged_ablation=dict(true_centroid=a.diagnostic_truth_centroid,true_radii=diagnostic_radii,true_xpoints=diagnostic_xpoints,clean_magnetics=a.diagnostic_clean_magnetics),
                       benchmark_score_eligible=False)
    if summary['collection_truncated']:
        summary.update(native_outcome=summary['outcome'],outcome='collection_truncated',
                       feasible=None,success=None)
    if a.diagnostic_p6_intervention is not None:
        summary.update(diagnostic_only=True,benchmark_score_eligible=False,
            intervention_voltage_v=a.diagnostic_p6_intervention,intervention_step=a.diagnostic_intervention_step,
            held_requested_voltage=None if intervention_command is None else intervention_command.tolist(),
            intervention_response=intervention_response)
    (out / 'summary.json').write_text(json.dumps(summary, default=float))
    print(json.dumps({k:v for k,v in summary.items() if k != 'trace'}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--package', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--cases', nargs='+')
    p.add_argument('--seeds', nargs='+', type=int, default=[20001])
    p.add_argument('--steps', type=int, default=0)
    p.add_argument('--workers', type=int, default=21)
    p.add_argument('--solver', default='nonlinear')
    p.add_argument('--randomization', default='visible')
    p.add_argument('--timeout', type=float, default=6000)
    p.add_argument('--episode', action='store_true')
    p.add_argument('--physics',action='store_true',help='Save flux grids/fine boundaries every five steps')
    p.add_argument('--linear-models',action='store_true',help='Save physical current-solver linearization every 25 steps')
    p.add_argument('--refresh-linear-models',action='store_true',help='Explicitly relinearize at diagnostic snapshots; analysis trajectories only')
    p.add_argument('--diagnostic-truth-centroid',action='store_true',help='Privileged causal diagnostic only; never a submission or benchmark score')
    p.add_argument('--diagnostic-truth-geometry',action='store_true',help='Privileged true rays/critical points diagnostic only; never a submission or benchmark score')
    p.add_argument('--diagnostic-truth-radii',action='store_true',help='Privileged true radii diagnostic only')
    p.add_argument('--diagnostic-truth-xpoints',action='store_true',help='Privileged true critical-point positions diagnostic only')
    p.add_argument('--diagnostic-clean-magnetics',action='store_true',help='Privileged clean magnetic channels in the observer only; measured coil currents and all control logic remain in use')
    p.add_argument('--profile',action='store_true',help='Training-only cProfile of env.step, with unchanged physics')
    p.add_argument('--diagnostic-supply',choices=['delay','delay_p6','delay_nonvertical','offset','slew','stiction','all'],help='Post-reset removal of one supply mechanism; diagnostic only, never a benchmark score')
    p.add_argument('--diagnostic-p6-intervention',type=float,default=None,help='Hold the command at the intervention step, adding this P6 voltage; matched causal diagnostic only')
    p.add_argument('--diagnostic-intervention-step',type=int,default=50)
    a = p.parse_args()
    if a.episode:
        episode(a)
        return
    from tokagym import CASES
    a.cases = a.cases or list(CASES)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / 'config.json').write_text(json.dumps(vars(a), indent=2))
    def run(job):
        case, seed = job
        cmd = [sys.executable, __file__, '--episode', '--package', a.package, '--out', a.out,
               '--cases', case, '--seeds', str(seed), '--steps', str(a.steps),
               '--solver', a.solver, '--randomization', a.randomization]
        if a.physics:cmd.append('--physics')
        if a.linear_models:cmd.append('--linear-models')
        if a.refresh_linear_models:cmd.append('--refresh-linear-models')
        if a.diagnostic_truth_centroid:cmd.append('--diagnostic-truth-centroid')
        if a.diagnostic_truth_geometry:cmd.append('--diagnostic-truth-geometry')
        if a.diagnostic_truth_radii:cmd.append('--diagnostic-truth-radii')
        if a.diagnostic_truth_xpoints:cmd.append('--diagnostic-truth-xpoints')
        if a.diagnostic_clean_magnetics:cmd.append('--diagnostic-clean-magnetics')
        if a.profile:cmd.append('--profile')
        if a.diagnostic_supply:cmd.extend(['--diagnostic-supply',a.diagnostic_supply])
        with (Path(a.out) / f'{case}_{seed}.log').open('w') as f:
            try:
                r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, timeout=a.timeout)
                result = dict(case=case, seed=seed, returncode=r.returncode)
            except subprocess.TimeoutExpired:
                result = dict(case=case, seed=seed, timeout=True)
        print(json.dumps(result), flush=True)
        return result
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        outcomes = list(pool.map(run, [(c,s) for c in a.cases for s in a.seeds]))
    (Path(a.out) / 'collection.json').write_text(json.dumps(outcomes, indent=2))


if __name__ == '__main__':
    main()
