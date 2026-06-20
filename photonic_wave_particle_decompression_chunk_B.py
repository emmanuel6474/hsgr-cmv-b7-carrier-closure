from __future__ import annotations
import json
import math
import os
import re
import sys
import time
import platform as py_platform
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None
PLATFORM = 'qpu:belenos'
OUT_DIR_BASE = 'hsgr_photonic_wave_particle_outputs_split300'
QUANDELA_TOKEN_INLINE = ""
QUICK_MODE = False
THETA_VALUES_QUICK = [0.0, math.pi / 2, math.pi]
THETA_VALUES_FULL = [0.0, math.pi / 4, math.pi / 2, 3 * math.pi / 4, math.pi]
PAPER_GRADE_CHUNK = 'B'

def selected_theta_values():
    if QUICK_MODE:
        return THETA_VALUES_QUICK
    if PAPER_GRADE_CHUNK == 'A':
        return [0.0, math.pi / 4, math.pi / 2]
    if PAPER_GRADE_CHUNK == 'B':
        return [3 * math.pi / 4, math.pi]
    return THETA_VALUES_FULL
OUT_DIR = Path(f'{OUT_DIR_BASE}_{PAPER_GRADE_CHUNK.lower()}')
PHI_VALUES = [0.0, math.pi / 2, math.pi, 3 * math.pi / 2]
SAMPLES_PER_ITERATION = 300
WRITE_THEORY_TABLE = True
USE_ASYNC_WHEN_AVAILABLE = True
USE_BATCH = True
STRICT_ERRORS = True

def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()

def save_json(path: Path, obj: Dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')

def state_key_to_tuple(state: Any, n_modes: int=3) -> Tuple[int, ...]:
    try:
        vals = list(state)
        if len(vals) >= n_modes and all((isinstance(x, (int, np.integer)) for x in vals[:n_modes])):
            return tuple((int(x) for x in vals[:n_modes]))
    except Exception:
        pass
    s = str(state)
    nums = [int(x) for x in re.findall('-?\\d+', s)]
    if len(nums) < n_modes:
        nums = nums + [0] * (n_modes - len(nums))
    return tuple(nums[:n_modes])

def counts_to_mode_probabilities(counts: Dict[Any, int], n_modes: int=3) -> Dict[str, float]:
    occ = np.zeros(n_modes, dtype=float)
    total_photons = 0.0
    total_events = 0.0
    for state, count in counts.items():
        tup = state_key_to_tuple(state, n_modes)
        c = float(count)
        total_events += c
        n = sum(tup)
        total_photons += c * n
        for i in range(n_modes):
            occ[i] += c * tup[i]
    if total_photons <= 0:
        return {f'p{i}': float('nan') for i in range(n_modes)} | {'events': total_events, 'photons': total_photons}
    probs = occ / total_photons
    out = {f'p{i}': float(probs[i]) for i in range(n_modes)}
    out['events'] = float(total_events)
    out['photons'] = float(total_photons)
    return out

def fit_fringe(phi: np.ndarray, p0: np.ndarray) -> Dict[str, float]:
    phi = np.asarray(phi, dtype=float)
    p0 = np.asarray(p0, dtype=float)
    mask = np.isfinite(phi) & np.isfinite(p0)
    phi = phi[mask]
    p0 = p0[mask]
    if len(phi) < 3:
        return {'offset': float('nan'), 'b_cos': float('nan'), 'c_sin': float('nan'), 'amplitude': float('nan'), 'V_raw': float('nan'), 'phase': float('nan')}
    X = np.vstack([np.ones_like(phi), np.cos(phi), np.sin(phi)]).T
    coef, *_ = np.linalg.lstsq(X, p0, rcond=None)
    a, b, c = coef
    amp = math.sqrt(float(b * b + c * c))
    phase = math.atan2(float(c), float(b))
    pred = X @ coef
    ss_res = float(np.sum((p0 - pred) ** 2))
    ss_tot = float(np.sum((p0 - np.mean(p0)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float('nan')
    return {'offset': float(a), 'b_cos': float(b), 'c_sin': float(c), 'amplitude': float(amp), 'V_raw': float(2 * amp), 'phase': float(phase), 'r2': float(r2)}

def build_design() -> pd.DataFrame:
    thetas = selected_theta_values()
    rows = []
    for theta in thetas:
        theta_label = f'{theta / math.pi:.4f}pi'
        for branch in ['checkpoint', 'coherent']:
            for phi in PHI_VALUES:
                rows.append({'theta': theta, 'theta_label': theta_label, 'branch': branch, 'mix': 'none', 'phi': phi, 'theta_marker': theta, 'theta_inverse': 0.0 if branch == 'checkpoint' else -theta, 'delta_marker': 0.0})
        for delta in [0.0, math.pi]:
            for phi in PHI_VALUES:
                rows.append({'theta': theta, 'theta_label': theta_label, 'branch': 'dephased', 'mix': f'delta_{delta / math.pi:.1f}pi', 'phi': phi, 'theta_marker': theta, 'theta_inverse': -theta, 'delta_marker': delta})
    return pd.DataFrame(rows)

def theory_table() -> pd.DataFrame:
    thetas = selected_theta_values()
    rows = []
    for theta in thetas:
        v_star = math.cos(theta / 2) ** 2 ** 0.5
        v_star = abs(math.cos(theta / 2))
        rows.append({'theta': theta, 'theta_over_pi': theta / math.pi, 'V_star_pred': v_star, 'G_global_pred': 1 - v_star * v_star, 'V_final_coherent_pred': 1.0, 'V_final_dephased_pred': v_star * v_star, 'gap_pred': 1 - v_star * v_star})
    return pd.DataFrame(rows)

def import_perceval():
    try:
        import perceval as pcvl
        import perceval.components as comp
        from perceval.algorithm import Sampler
    except Exception as exc:
        raise SystemExit('Perceval is not installed in this environment.\nIn Quandela Jupyter, try:\n    !pip install -U perceval-quandela\n') from exc
    return (pcvl, comp, Sampler)

def save_quandela_token_if_present(pcvl: Any) -> None:
    token = ""
    if not token and QUANDELA_TOKEN_INLINE and (QUANDELA_TOKEN_INLINE != 'PASTE_TOKEN_HERE'):
        token = ""
    if not token:
        print('[TOKEN] No token found. Set QUANDELA_TOKEN or edit QUANDELA_TOKEN_INLINE.')
        return
    try:
        pcvl.save_token(token)
        print('[TOKEN] Saved token using pcvl.save_token().')
        return
    except Exception:
        pass
    try:
        from perceval import RemoteConfig
        rc = RemoteConfig()
        rc.set_token(token)
        rc.set_url('https://api.cloud.quandela.com')
        rc.save()
        print('[TOKEN] Saved token using RemoteConfig.')
        return
    except Exception as exc:
        print('[TOKEN] Could not save token automatically:', repr(exc))
        print('[TOKEN] Continuing. RemoteProcessor may still use an already saved token.')

def get_bs_ry(comp: Any, theta: Any):
    try:
        return comp.BS.Ry(theta=theta)
    except Exception:
        try:
            return comp.BS(theta=theta)
        except Exception:
            return comp.BS(theta)

def build_parameterized_circuit(pcvl: Any, comp: Any):
    theta_marker = pcvl.P('theta_marker')
    theta_inverse = pcvl.P('theta_inverse')
    delta_marker = pcvl.P('delta_marker')
    phi_scan = pcvl.P('phi_scan')
    c = pcvl.Circuit(3, name='hsgr_wave_particle_decompression')
    c.add((0, 1), get_bs_ry(comp, math.pi / 2))
    c.add((1, 2), get_bs_ry(comp, theta_marker))
    c.add(2, comp.PS(phi=delta_marker))
    c.add((1, 2), get_bs_ry(comp, theta_inverse))
    c.add(1, comp.PS(phi=phi_scan))
    c.add((0, 1), get_bs_ry(comp, math.pi / 2))
    return c

def make_remote_processor(pcvl: Any, platform_name: str, circuit: Any):
    token = ""
    if not token and QUANDELA_TOKEN_INLINE and (QUANDELA_TOKEN_INLINE != 'PASTE_TOKEN_HERE'):
        token = ""
    try:
        p = pcvl.RemoteProcessor(platform_name, token) if token else pcvl.RemoteProcessor(platform_name)
    except TypeError:
        p = pcvl.RemoteProcessor(platform_name)
    p.set_circuit(circuit)
    try:
        p.with_input(pcvl.BasicState([1, 0, 0]))
    except Exception:
        p.with_input(pcvl.BasicState('|1,0,0>'))
    try:
        p.min_detected_photons_filter(1)
    except Exception:
        pass
    return p

def add_batch_iterations(sampler: Any, design: pd.DataFrame, pcvl: Any) -> None:
    try:
        input_state = pcvl.BasicState([1, 0, 0])
    except Exception:
        input_state = pcvl.BasicState('|1,0,0>')
    iterations = []
    for _, r in design.iterrows():
        iterations.append({'circuit_params': {'theta_marker': float(r['theta_marker']), 'theta_inverse': float(r['theta_inverse']), 'delta_marker': float(r['delta_marker']), 'phi_scan': float(r['phi'])}, 'input_state': input_state, 'min_detected_photons': 1, 'max_samples': SAMPLES_PER_ITERATION, 'max_shots': SAMPLES_PER_ITERATION})
    sampler.add_iteration_list(iterations)

def wait_for_job(job: Any, poll_s: float=5.0):
    while True:
        try:
            complete = bool(job.is_complete)
        except Exception:
            complete = False
        if complete:
            break
        try:
            progress = job.status.progress
            print(f'[JOB] progress: {progress}')
        except Exception:
            print('[JOB] waiting...')
        time.sleep(poll_s)
    try:
        print('[JOB] status:', job.status())
    except Exception:
        pass
    return job.get_results()

def execute_sampler(sampler: Any, nsamples: int):
    if USE_ASYNC_WHEN_AVAILABLE:
        try:
            job = sampler.sample_count.execute_async(nsamples)
            try:
                print('[JOB] id:', job.id)
            except Exception:
                pass
            return wait_for_job(job)
        except Exception as exc:
            print('[RUN] async path failed, trying direct call:', repr(exc))
    try:
        return sampler.sample_count(nsamples)
    except TypeError:
        return sampler.sample_count.execute_sync(nsamples)

def unpack_results(results: Dict[str, Any], design: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if 'results_list' in results:
        for item in results['results_list']:
            params = item.get('iteration', {}).get('circuit_params', {})
            counts = item.get('results', {})
            probs = counts_to_mode_probabilities(counts, n_modes=3)
            rows.append({'theta_marker': float(params.get('theta_marker', float('nan'))), 'theta_inverse': float(params.get('theta_inverse', float('nan'))), 'delta_marker': float(params.get('delta_marker', float('nan'))), 'phi': float(params.get('phi_scan', float('nan'))), **probs, 'raw_counts_repr': repr(counts)})
        df = pd.DataFrame(rows)
        for col in ['theta_marker', 'theta_inverse', 'delta_marker', 'phi']:
            df[f'_{col}_key'] = df[col].round(12)
            design[f'_{col}_key'] = design[col if col != 'phi' else 'phi'].round(12) if col == 'phi' else design[col].round(12)
        merged = design.merge(df, on=['_theta_marker_key', '_theta_inverse_key', '_delta_marker_key', '_phi_key'], how='left', suffixes=('', '_meas'))
        drop_cols = [c for c in merged.columns if c.startswith('_')]
        merged = merged.drop(columns=drop_cols)
        return merged
    if 'results' in results:
        counts = results['results']
        probs = counts_to_mode_probabilities(counts, n_modes=3)
        one = design.iloc[0].to_dict()
        return pd.DataFrame([{**one, **probs, 'raw_counts_repr': repr(counts)}])
    raise RuntimeError(f'Unknown result format keys: {list(results.keys())}')

def run_cloud_experiment() -> Tuple[pd.DataFrame, Dict[str, Any]]:
    pcvl, comp, Sampler = import_perceval()
    save_quandela_token_if_present(pcvl)
    design = build_design()
    circuit = build_parameterized_circuit(pcvl, comp)
    print('=' * 80)
    print('H-SGR PHOTONIC WAVE-PARTICLE DECOMPRESSION TEST')
    print('=' * 80)
    print('Platform:', PLATFORM)
    print('Quick mode:', QUICK_MODE)
    print('Iterations:', len(design))
    print('Samples per iteration:', SAMPLES_PER_ITERATION)
    print('=' * 80)
    processor = make_remote_processor(pcvl, PLATFORM, circuit)
    try:
        sampler = Sampler(processor, max_shots_per_call=SAMPLES_PER_ITERATION)
    except TypeError:
        sampler = Sampler(processor)
    try:
        sampler.default_job_name = 'hsgr_wave_particle_decompression'
    except Exception:
        pass
    if USE_BATCH:
        add_batch_iterations(sampler, design, pcvl)
        results = execute_sampler(sampler, SAMPLES_PER_ITERATION)
        measured = unpack_results(results, design.copy())
    else:
        all_rows = []
        for i, row in design.iterrows():
            print(f"[ITER] {i + 1}/{len(design)} theta={row['theta']:.3f}, branch={row['branch']}, phi={row['phi']:.3f}, mix={row['mix']}")
            circ = build_parameterized_circuit(pcvl, comp)
            proc = make_remote_processor(pcvl, PLATFORM, circ)
            try:
                samp = Sampler(proc, max_shots_per_call=SAMPLES_PER_ITERATION)
            except TypeError:
                samp = Sampler(proc)
            try:
                input_state = pcvl.BasicState([1, 0, 0])
            except Exception:
                input_state = pcvl.BasicState('|1,0,0>')
            try:
                samp.add_iteration(circuit_params={'theta_marker': float(row['theta_marker']), 'theta_inverse': float(row['theta_inverse']), 'delta_marker': float(row['delta_marker']), 'phi_scan': float(row['phi'])}, input_state=input_state, min_detected_photons=1, max_samples=SAMPLES_PER_ITERATION, max_shots=SAMPLES_PER_ITERATION)
            except Exception:
                pass
            res = execute_sampler(samp, SAMPLES_PER_ITERATION)
            df = unpack_results(res, pd.DataFrame([row]))
            all_rows.append(df)
        measured = pd.concat(all_rows, ignore_index=True)
    meta = {'platform': PLATFORM, 'quick_mode': QUICK_MODE, 'iterations': int(len(design)), 'samples_per_iteration': SAMPLES_PER_ITERATION, 'created_utc': now_utc(), 'python': sys.version, 'system': py_platform.platform()}
    return (measured, meta)

def analyze(measured: pd.DataFrame, meta: Dict[str, Any]) -> Dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    measured.to_csv(OUT_DIR / 'raw_mode_probabilities.csv', index=False)
    group_cols = ['theta', 'theta_label', 'branch', 'phi']
    agg = measured.groupby(group_cols, dropna=False).agg({'p0': 'mean', 'p1': 'mean', 'p2': 'mean', 'events': 'sum', 'photons': 'sum'}).reset_index()
    agg.to_csv(OUT_DIR / 'aggregated_fringe_points.csv', index=False)
    rows = []
    for (theta, theta_label, branch), sub in agg.groupby(['theta', 'theta_label', 'branch'], dropna=False):
        fit = fit_fringe(sub['phi'].to_numpy(float), sub['p0'].to_numpy(float))
        rows.append({'theta': float(theta), 'theta_over_pi': float(theta / math.pi), 'theta_label': theta_label, 'branch': branch, **fit, 'mean_p2_marker': float(np.nanmean(sub['p2']))})
    fit_df = pd.DataFrame(rows)
    qref = fit_df[(fit_df['branch'] == 'coherent') & np.isclose(fit_df['theta'], 0.0)]
    if len(qref) and np.isfinite(float(qref['V_raw'].iloc[0])) and (abs(float(qref['V_raw'].iloc[0])) > 1e-12):
        ref = float(qref['V_raw'].iloc[0])
        ref_source = 'coherent_theta_0'
    else:
        ref = float(fit_df[fit_df['branch'] == 'coherent']['V_raw'].max())
        ref_source = 'max_coherent'
    fit_df['V_norm'] = fit_df['V_raw'] / ref
    fit_df.to_csv(OUT_DIR / 'visibility_fits.csv', index=False)
    piv = fit_df.pivot_table(index=['theta', 'theta_over_pi'], columns='branch', values='V_norm').reset_index()
    piv.columns.name = None
    for col in ['checkpoint', 'coherent', 'dephased']:
        if col not in piv.columns:
            piv[col] = np.nan
    piv['V_star'] = piv['checkpoint']
    piv['V_star_sq'] = piv['V_star'] ** 2
    piv['gap_coh_deph'] = piv['coherent'] - piv['dephased']
    piv['globality_from_visibility'] = 1 - piv['V_star_sq']
    piv['globality_from_dephased_ratio'] = 1 - piv['dephased'] / piv['coherent']
    piv['theory_dephased'] = piv['V_star_sq']
    piv['theory_coherent'] = 1.0
    piv['theory_gap'] = 1 - piv['V_star_sq']
    piv.to_csv(OUT_DIR / 'wave_particle_decompression_law.csv', index=False)

    def linfit(x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        mask = np.isfinite(x) & np.isfinite(y)
        x = x[mask]
        y = y[mask]
        if len(x) < 2:
            return {'slope': float('nan'), 'intercept': float('nan'), 'r2': float('nan'), 'mae': float('nan'), 'n': int(len(x))}
        X = np.vstack([x, np.ones_like(x)]).T
        slope, intercept = np.linalg.lstsq(X, y, rcond=None)[0]
        pred = slope * x + intercept
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - np.mean(y)) ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float('nan')
        mae = float(np.mean(np.abs(y - pred)))
        return {'slope': float(slope), 'intercept': float(intercept), 'r2': float(r2), 'mae': mae, 'n': int(len(x))}
    deph_fit = linfit(piv['V_star_sq'], piv['dephased'])
    gap_fit = linfit(1 - piv['V_star_sq'], piv['gap_coh_deph'])
    summary = {'experiment': 'H-SGR photonic wave-particle decompression', 'created_utc': now_utc(), 'platform': meta.get('platform'), 'quick_mode': meta.get('quick_mode'), 'samples_per_iteration': meta.get('samples_per_iteration'), 'iterations': meta.get('iterations'), 'visibility_reference': ref, 'visibility_reference_source': ref_source, 'prediction': {'V_final_coherent': 'approximately 1', 'V_final_dephased': 'approximately V_star^2', 'gap': 'approximately 1 - V_star^2'}, 'dephased_vs_Vstar_squared_fit': deph_fit, 'gap_vs_globality_fit': gap_fit, 'mean_coherent_visibility': float(np.nanmean(piv['coherent'])), 'std_coherent_visibility': float(np.nanstd(piv['coherent'])), 'mean_abs_dephased_minus_Vstar_sq': float(np.nanmean(np.abs(piv['dephased'] - piv['V_star_sq']))), 'mean_abs_gap_minus_globality': float(np.nanmean(np.abs(piv['gap_coh_deph'] - (1 - piv['V_star_sq'])))), 'claim_if_confirmed': 'Wave-particle duality is quantitatively described as local visibility plus coherent global-fibre recoverability, not as a switch between two local natures.', 'not_a_claim': 'This is not a Born-rule violation test.'}
    save_json(OUT_DIR / 'summary.json', summary)
    if WRITE_THEORY_TABLE:
        theory_table().to_csv(OUT_DIR / 'theory_predictions.csv', index=False)
    make_plots(agg, fit_df, piv, summary)
    return summary

def make_plots(agg: pd.DataFrame, fit_df: pd.DataFrame, piv: pd.DataFrame, summary: Dict[str, Any]) -> None:
    if plt is None:
        return
    for theta in sorted(agg['theta'].dropna().unique()):
        subtheta = agg[np.isclose(agg['theta'], theta)]
        plt.figure(figsize=(7.5, 5.0))
        for branch in ['checkpoint', 'coherent', 'dephased']:
            s = subtheta[subtheta['branch'] == branch].sort_values('phi')
            if len(s):
                plt.plot(s['phi'], s['p0'], marker='o', label=branch)
        plt.xlabel('final scan phase phi')
        plt.ylabel('P(mode 0)')
        plt.title(f'Fringes at theta={theta / math.pi:.2f}π')
        plt.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(OUT_DIR / f'fringes_theta_{theta / math.pi:.2f}pi.png', dpi=220, bbox_inches='tight')
        plt.close()
    plt.figure(figsize=(7.6, 5.2))
    plt.plot(piv['V_star_sq'], piv['dephased'], marker='o', linestyle='', label='dephased branch')
    xx = np.linspace(0, 1, 200)
    plt.plot(xx, xx, label='prediction $V_f^{deph}=V_\\star^2$')
    plt.xlabel('$V_\\star^2$')
    plt.ylabel('$V_f^{deph}$')
    plt.title('Wave-particle decompression law')
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'law_dephased_vs_Vstar_squared.png', dpi=240, bbox_inches='tight')
    plt.close()
    plt.figure(figsize=(8.0, 5.2))
    x = piv['theta_over_pi']
    plt.plot(x, piv['V_star'], marker='o', label='$V_\\star$ checkpoint')
    plt.plot(x, piv['coherent'], marker='s', label='$V_f$ coherent')
    plt.plot(x, piv['dephased'], marker='^', label='$V_f$ dephased')
    plt.plot(x, piv['V_star_sq'], linestyle='--', label='$V_\\star^2$')
    plt.xlabel('marker strength $\\theta/\\pi$')
    plt.ylabel('normalized visibility')
    plt.title('Local wave visibility, coherent recovery, and dephased shadow')
    plt.ylim(-0.08, 1.15)
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'visibility_vs_theta.png', dpi=240, bbox_inches='tight')
    plt.close()
    plt.figure(figsize=(7.6, 5.2))
    plt.plot(piv['globality_from_visibility'], piv['gap_coh_deph'], marker='o', linestyle='', label='measured')
    xx = np.linspace(0, 1, 200)
    plt.plot(xx, xx, label='prediction $\\Delta V=1-V_\\star^2$')
    plt.xlabel('global fibre coordinate $1-V_\\star^2$')
    plt.ylabel('coherent-dephased gap $\\Delta V$')
    plt.title('Recovered wave equals global-fibre recoverability')
    plt.legend(frameon=True)
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'gap_vs_globality.png', dpi=240, bbox_inches='tight')
    plt.close()

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan = {'created_utc': now_utc(), 'platform': PLATFORM, 'quick_mode': QUICK_MODE, 'theta_values': selected_theta_values(), 'paper_grade_chunk': PAPER_GRADE_CHUNK, 'phi_values': PHI_VALUES, 'samples_per_iteration': SAMPLES_PER_ITERATION, 'prediction': 'V_final_coherent ~= 1, V_final_dephased ~= V_star^2', 'note': "Set PLATFORM='sim:belenos' for simulator, PLATFORM='qpu:belenos' for real QPU if your plan allows it."}
    save_json(OUT_DIR / 'run_plan.json', plan)
    if WRITE_THEORY_TABLE:
        theory_table().to_csv(OUT_DIR / 'theory_predictions.csv', index=False)
    try:
        measured, meta = run_cloud_experiment()
        save_json(OUT_DIR / 'run_metadata.json', meta)
        summary = analyze(measured, meta)
        print('\n=== SUMMARY ===')
        print(json.dumps(summary, indent=2))
        print('\nDONE:', OUT_DIR.resolve())
    except Exception as exc:
        save_json(OUT_DIR / 'ERROR.json', {'error': repr(exc), 'time_utc': now_utc(), 'platform': PLATFORM})
        print('ERROR:', repr(exc))
        if STRICT_ERRORS:
            raise
if __name__ == '__main__':
    main()
