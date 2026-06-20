from __future__ import annotations
import json
import math
import os
import platform
import sys
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None
API_TOKEN = ""
IBM_CHANNEL = 'ibm_quantum_platform'
IBM_INSTANCE = None
FORCE_BACKEND_NAME = ''
OUT_DIR = Path('hsgr_born_lock_CLAIM_GRADE_outputs')
ALPHA = 7.0 * math.pi / 9.0
BETA = 13.0 * math.pi / 24.0
AREA = ALPHA * BETA
SHOTS = 1024
STORIES = ['plus', 'minus', 'zero']
TWIRL_COMPONENTS = ['I', 'X', 'Y', 'Z']
LOCK_SETTINGS_SA = []
LOCK_SETTINGS_GLOBAL = ['XXX', 'XXY', 'XXZ', 'XYX', 'XYY', 'XYZ', 'XZX', 'XZY', 'XZZ', 'YXX', 'YXY', 'YXZ', 'YYX', 'YYY', 'YYZ', 'YZX', 'YZY', 'YZZ', 'ZXX', 'ZXY', 'ZXZ', 'ZYX', 'ZYY', 'ZYZ', 'ZZX', 'ZZY', 'ZZZ']
HOLDOUT_SETTINGS_SA = ['XZ', 'ZX', 'YZ', 'ZY']
HOLDOUT_SETTINGS_GLOBAL = ['XXX', 'XYY', 'YXY', 'YYX']
INCLUDE_READOUT_CALIBRATION = True
APPLY_READOUT_MITIGATION = True
BOOTSTRAP_REPLICATES = 1000
RANDOMIZE_CIRCUIT_ORDER = True
STRICT_ERRORS = True
PASS_LOCK_DISTANCE_MAX = 0.1
PASS_MATCHED_Z_MIN = 5.0
PASS_MATCHED_OVER_LOCK_PLUS_NOISE_MIN = 2.0

def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()

def save_json(path: Path, obj: Dict[str, Any]) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding='utf-8')

def bitstrings(n: int) -> List[str]:
    return [format(i, f'0{n}b') for i in range(2 ** n)]

def outcome_value(outcome: str) -> int:
    v = 1
    for b in str(outcome):
        v *= 1 if b == '0' else -1
    return v

def normalize_bitstring(raw: str, m: int) -> str:
    s = str(raw).replace(' ', '')
    if len(s) < m:
        s = s.zfill(m)
    return s[-m:][::-1]

def hsgr_matched_filter(settings: List[str]) -> np.ndarray:
    template = {'XZ': +1.0, 'ZX': -1.0, 'YZ': +0.7, 'ZY': -0.7, 'XXX': +0.6, 'XYY': -0.6, 'YXY': -0.6, 'YYX': +0.6}
    g = np.array([template.get(s, 0.0) for s in settings], dtype=float)
    n = np.linalg.norm(g)
    return g / n if n > 1e-12 else g

def require_qiskit():
    try:
        import qiskit
        import qiskit_ibm_runtime
        from qiskit import QuantumCircuit
        from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
        from qiskit_ibm_runtime import QiskitRuntimeService
        try:
            from qiskit_ibm_runtime import SamplerV2 as Sampler
            sampler_kind = 'SamplerV2'
        except Exception:
            from qiskit_ibm_runtime import Sampler
            sampler_kind = 'Sampler'
    except Exception as exc:
        raise SystemExit('Install dependencies:\npython -m pip install -U numpy pandas matplotlib qiskit qiskit-ibm-runtime') from exc
    return (qiskit, qiskit_ibm_runtime, QuantumCircuit, generate_preset_pass_manager, QiskitRuntimeService, Sampler, sampler_kind)
_BACKEND_CACHE = {}

def initialize_ibm(min_qubits: int):
    qiskit, qir, QuantumCircuit, generate_pm, QiskitRuntimeService, Sampler, sampler_kind = require_qiskit()
    token = ""
    if not token or token == 'PUT_NEW_IBM_QUANTUM_API_KEY_HERE':
        raise SystemExit('Set IBM_QUANTUM_TOKEN or API_TOKEN.')
    kwargs = {'channel': IBM_CHANNEL, 'token': token}
    if IBM_INSTANCE:
        kwargs['instance'] = IBM_INSTANCE
    service = QiskitRuntimeService(**kwargs)
    cache_key = (min_qubits, FORCE_BACKEND_NAME or 'least_busy', IBM_INSTANCE or 'auto')
    if cache_key in _BACKEND_CACHE:
        backend = _BACKEND_CACHE[cache_key]
    else:
        if FORCE_BACKEND_NAME:
            backend = service.backend(FORCE_BACKEND_NAME)
        else:
            backend = service.least_busy(operational=True, simulator=False, min_num_qubits=min_qubits)
        _BACKEND_CACHE[cache_key] = backend
    meta = {'created_utc': now_utc(), 'python': sys.version, 'platform': platform.platform(), 'qiskit_version': getattr(qiskit, '__version__', 'unknown'), 'qiskit_ibm_runtime_version': getattr(qir, '__version__', 'unknown'), 'sampler_kind': sampler_kind, 'backend_name': getattr(backend, 'name', None), 'backend_repr': repr(backend), 'shots': SHOTS, 'alpha': ALPHA, 'beta': BETA, 'area': AREA, 'ibm_channel': IBM_CHANNEL, 'ibm_instance': IBM_INSTANCE, 'forced_backend_name': FORCE_BACKEND_NAME}
    try:
        st = backend.status()
        meta['status'] = {'pending_jobs': getattr(st, 'pending_jobs', None), 'operational': getattr(st, 'operational', None)}
    except Exception as exc:
        meta['status_error'] = repr(exc)
    return (backend, generate_pm, Sampler, meta)

def instantiate_sampler(Sampler: Any, backend: Any):
    try:
        return Sampler(mode=backend)
    except TypeError:
        try:
            return Sampler(backend=backend)
        except TypeError:
            return Sampler(backend)

def rotate_for_measurement(qc: Any, q: int, axis: str) -> None:
    if axis == 'X':
        qc.h(q)
    elif axis == 'Y':
        qc.sdg(q)
        qc.h(q)
    elif axis == 'Z':
        return
    else:
        raise ValueError(axis)

def make_measurement_circuit(n_qubits: int, builder, measured_qubits: List[int], axes: str, name: str):
    _, _, QuantumCircuit, *_ = require_qiskit()
    qc = QuantumCircuit(n_qubits, len(measured_qubits), name=name)
    builder(qc)
    for ci, (q, axis) in enumerate(zip(measured_qubits, axes)):
        rotate_for_measurement(qc, q, axis)
        qc.measure(q, ci)
    return qc

def qiskit_counts_from_pub(pub: Any) -> Dict[str, int]:
    data = pub.data
    for name in ['c', 'meas', 'creg']:
        try:
            reg = getattr(data, name)
            return reg.get_counts()
        except Exception:
            pass
    try:
        for key in data.keys():
            reg = getattr(data, key)
            if hasattr(reg, 'get_counts'):
                return reg.get_counts()
    except Exception:
        pass
    raise RuntimeError('Could not extract counts from Runtime result.')

def runtime_result_to_counts(result: Any, spec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    try:
        pubs = list(result)
        if len(pubs) == len(spec):
            for (_, meta), pub in zip(spec.iterrows(), pubs):
                m = len(str(meta['measure_qubits']).split(',')) if str(meta['measure_qubits']) else 0
                counts = qiskit_counts_from_pub(pub)
                for raw, c in counts.items():
                    rows.append({**meta.to_dict(), 'outcome': normalize_bitstring(raw, m), 'count': int(c)})
            return pd.DataFrame(rows)
    except Exception as exc:
        print('V2 parsing failed, fallback:', repr(exc))
    if hasattr(result, 'quasi_dists'):
        for (_, meta), qd in zip(spec.iterrows(), result.quasi_dists):
            m = len(str(meta['measure_qubits']).split(',')) if str(meta['measure_qubits']) else 0
            for raw, p in qd.items():
                raw_s = format(raw, f'0{m}b') if isinstance(raw, int) else str(raw)
                rows.append({**meta.to_dict(), 'outcome': normalize_bitstring(raw_s, m), 'count': int(round(float(p) * SHOTS))})
        return pd.DataFrame(rows)
    raise RuntimeError('Unknown Runtime result format.')

def run_ibm_job(circuits: List[Any], spec: pd.DataFrame, stem: str, out_dir: Path, min_qubits: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    spec.to_csv(out_dir / f'{stem}_circuit_spec.csv', index=False)
    backend, generate_pm, Sampler, meta = initialize_ibm(min_qubits)
    save_json(out_dir / f'{stem}_metadata_pre_run.json', meta)
    print(f"\n[IBM] {stem}: backend={meta.get('backend_name')}, circuits={len(circuits)}, shots={SHOTS}")
    try:
        pm = generate_pm(optimization_level=1, target=backend.target)
    except TypeError:
        pm = generate_pm(optimization_level=1, backend=backend)
    transpiled = pm.run(circuits)
    sampler = instantiate_sampler(Sampler, backend)
    try:
        job = sampler.run(transpiled, shots=SHOTS)
    except TypeError:
        try:
            sampler.options.default_shots = SHOTS
        except Exception:
            pass
        job = sampler.run(transpiled)
    try:
        jid = str(job.job_id())
        meta['job_id'] = jid
        (out_dir / f'{stem}_job_id.txt').write_text(jid, encoding='utf-8')
        print(f'[IBM] {stem}: job_id={jid}')
    except Exception:
        pass
    print(f'[IBM] {stem}: waiting for result')
    result = job.result()
    print(f'[IBM] {stem}: result received')
    counts = runtime_result_to_counts(result, spec)
    counts.to_csv(out_dir / f'{stem}_counts.csv', index=False)
    save_json(out_dir / f'{stem}_metadata.json', meta)
    return (counts, meta)

def build_readout_calibration_circuits(unique_measure_sets: List[Tuple[int, ...]], n_qubits: int):
    _, _, QuantumCircuit, *_ = require_qiskit()
    circuits, rows = ([], [])
    for mq in unique_measure_sets:
        m = len(mq)
        for prep in bitstrings(m):
            qc = QuantumCircuit(n_qubits, m, name=f"cal_{'_'.join(map(str, mq))}_{prep}")
            for i, bit in enumerate(prep):
                if bit == '1':
                    qc.x(mq[i])
                qc.measure(mq[i], i)
            circuits.append(qc)
            rows.append({'experiment': 'readout_calibration', 'story': 'calibration', 'twirl': '', 'stage': 'calibration', 'measure_type': 'calibration', 'measure_qubits': ','.join(map(str, mq)), 'setting': 'Z' * m, 'prepared': prep, 'circuit_index': len(circuits) - 1})
    return (circuits, pd.DataFrame(rows))

def readout_matrix(cal_counts: pd.DataFrame, mq_key: str) -> np.ndarray:
    sub = cal_counts[cal_counts['measure_qubits'].astype(str) == mq_key]
    m = len(mq_key.split(',')) if mq_key else 0
    outs = bitstrings(m)
    M = np.zeros((2 ** m, 2 ** m), dtype=float)
    for j, prep in enumerate(outs):
        g = sub[sub['prepared'].astype(str) == prep]
        total = float(g['count'].sum())
        if total <= 0:
            M[:, j] = 1.0 / 2 ** m
        else:
            for i, out in enumerate(outs):
                M[i, j] = float(g[g['outcome'].astype(str) == out]['count'].sum()) / total
    return M

def mitigate_counts(counts: pd.DataFrame, cal_counts: pd.DataFrame) -> pd.DataFrame:
    meta_cols = [c for c in counts.columns if c not in {'outcome', 'count'}]
    pinv = {mq: np.linalg.pinv(readout_matrix(cal_counts, mq)) for mq in counts['measure_qubits'].astype(str).unique()}
    rows = []
    for keys, g in counts.groupby(meta_cols, dropna=False):
        meta = dict(zip(meta_cols, keys if isinstance(keys, tuple) else (keys,)))
        mq = str(meta['measure_qubits'])
        m = len(mq.split(',')) if mq else 0
        outs = bitstrings(m)
        total = float(g['count'].sum())
        obs = np.array([float(g[g['outcome'].astype(str) == o]['count'].sum()) for o in outs])
        probs = obs / total if total > 0 else np.ones(2 ** m) / 2 ** m
        mit = pinv[mq] @ probs
        mit = np.maximum(mit, 0.0)
        mit = mit / mit.sum() if mit.sum() > 0 else np.ones_like(mit) / len(mit)
        for o, p in zip(outs, mit):
            rows.append({**meta, 'outcome': o, 'count': float(p * total)})
    return pd.DataFrame(rows)

def run_calibration_and_mitigate(counts: pd.DataFrame, stem: str, out_dir: Path, n_qubits: int):
    if not INCLUDE_READOUT_CALIBRATION:
        return (counts, None)
    unique = []
    for mq_key in counts['measure_qubits'].astype(str).unique():
        mq = tuple((int(x) for x in mq_key.split(',') if x != ''))
        if mq not in unique:
            unique.append(mq)
    cal_circuits, cal_spec = build_readout_calibration_circuits(unique, n_qubits)
    cal_counts, _ = run_ibm_job(cal_circuits, cal_spec, f'{stem}_readout_calibration', out_dir, n_qubits)
    if APPLY_READOUT_MITIGATION:
        mit = mitigate_counts(counts, cal_counts)
        mit.to_csv(out_dir / f'{stem}_mitigated_counts.csv', index=False)
        return (mit, cal_counts)
    return (counts, cal_counts)

def apply_full_transfer(qc: Any, p: float=1.0, s: int=0, e: int=2) -> None:
    theta = 2.0 * math.asin(math.sqrt(float(np.clip(p, 0.0, 1.0))))
    qc.cry(theta, s, e)
    qc.cx(e, s)

def apply_inverse_transfer(qc: Any, p: float=1.0, s: int=0, e: int=2) -> None:
    theta = 2.0 * math.asin(math.sqrt(float(np.clip(p, 0.0, 1.0))))
    qc.cx(e, s)
    qc.cry(-theta, s, e)

def apply_pauli(qc: Any, q: int, p: str) -> None:
    if p == 'I':
        return
    if p == 'X':
        qc.x(q)
    elif p == 'Y':
        qc.y(q)
    elif p == 'Z':
        qc.z(q)
    else:
        raise ValueError(p)

def apply_story_loop(qc: Any, story: str, e: int=2) -> None:
    if story == 'plus':
        qc.rz(ALPHA, e)
        qc.rx(BETA, e)
        qc.rz(-ALPHA, e)
        qc.rx(-BETA, e)
    elif story == 'minus':
        qc.rx(BETA, e)
        qc.rz(ALPHA, e)
        qc.rx(-BETA, e)
        qc.rz(-ALPHA, e)
    elif story == 'zero':
        qc.rz(ALPHA, e)
        qc.rx(BETA, e)
        qc.rx(-BETA, e)
        qc.rz(-ALPHA, e)
    else:
        raise ValueError(story)

def circuit_builder(story: str, twirl: str, stage: str):

    def build(qc):
        qc.h(0)
        qc.cx(0, 1)
        apply_full_transfer(qc, 1.0, 0, 2)
        apply_story_loop(qc, story, 2)
        apply_pauli(qc, 2, twirl)
        if stage == 'holdout':
            apply_inverse_transfer(qc, 1.0, 0, 2)
        elif stage == 'lock':
            pass
        else:
            raise ValueError(stage)
    return build

def build_circuits():
    n = 3
    circuits, rows = ([], [])
    for story in STORIES:
        for twirl in TWIRL_COMPONENTS:
            for setting in LOCK_SETTINGS_SA:
                meta = {'experiment': 'born_lock_claim_grade', 'story': story, 'twirl': twirl, 'stage': 'lock', 'measure_type': 'lock_SA', 'measure_qubits': '0,1', 'setting': setting}
                circ = make_measurement_circuit(n, circuit_builder(story, twirl, 'lock'), [0, 1], setting, f'max_{story}_{twirl}_lock_{setting}')
                meta['circuit_index'] = len(circuits)
                circuits.append(circ)
                rows.append(meta)
            for setting in LOCK_SETTINGS_GLOBAL:
                meta = {'experiment': 'born_lock_claim_grade', 'story': story, 'twirl': twirl, 'stage': 'lock', 'measure_type': 'lock_global', 'measure_qubits': '0,1,2', 'setting': setting}
                circ = make_measurement_circuit(n, circuit_builder(story, twirl, 'lock'), [0, 1, 2], setting, f'max_{story}_{twirl}_lock_{setting}')
                meta['circuit_index'] = len(circuits)
                circuits.append(circ)
                rows.append(meta)
            for setting in HOLDOUT_SETTINGS_SA:
                meta = {'experiment': 'born_lock_claim_grade', 'story': story, 'twirl': twirl, 'stage': 'holdout', 'measure_type': 'holdout_SA', 'measure_qubits': '0,1', 'setting': setting}
                circ = make_measurement_circuit(n, circuit_builder(story, twirl, 'holdout'), [0, 1], setting, f'max_{story}_{twirl}_hold_{setting}')
                meta['circuit_index'] = len(circuits)
                circuits.append(circ)
                rows.append(meta)
            for setting in HOLDOUT_SETTINGS_GLOBAL:
                meta = {'experiment': 'born_lock_claim_grade', 'story': story, 'twirl': twirl, 'stage': 'holdout', 'measure_type': 'holdout_global', 'measure_qubits': '0,1,2', 'setting': setting}
                circ = make_measurement_circuit(n, circuit_builder(story, twirl, 'holdout'), [0, 1, 2], setting, f'max_{story}_{twirl}_hold_{setting}')
                meta['circuit_index'] = len(circuits)
                circuits.append(circ)
                rows.append(meta)
    spec = pd.DataFrame(rows)
    if RANDOMIZE_CIRCUIT_ORDER:
        rng = np.random.default_rng(20260428)
        order = rng.permutation(len(circuits))
        circuits = [circuits[i] for i in order]
        spec = spec.iloc[order].reset_index(drop=True)
        spec['submitted_index'] = np.arange(len(spec))
    return (circuits, spec, n)

def aggregate_twirl(counts: pd.DataFrame) -> pd.DataFrame:
    group_cols = [c for c in counts.columns if c not in {'count', 'circuit_index', 'submitted_index', 'twirl'}]
    return counts.groupby(group_cols, dropna=False)['count'].sum().reset_index()

def expectation(g: pd.DataFrame) -> float:
    total = float(g['count'].sum())
    if total <= 0:
        return float('nan')
    return float(sum((outcome_value(r['outcome']) * float(r['count']) for _, r in g.iterrows())) / total)

def shot_sigma(g: pd.DataFrame) -> float:
    total = float(g['count'].sum())
    if total <= 0:
        return float('nan')
    mu = expectation(g)
    return float(math.sqrt(max(0.0, 1.0 - mu * mu) / total))

def expectation_table(counts: pd.DataFrame) -> pd.DataFrame:
    agg = aggregate_twirl(counts)
    rows = []
    group_cols = ['story', 'stage', 'setting', 'measure_type']
    for keys, g in agg.groupby(group_cols, dropna=False):
        story, stage, setting, mt = keys
        rows.append({'story': story, 'stage': stage, 'setting': setting, 'measure_type': mt, 'expectation': expectation(g), 'shot_sigma': shot_sigma(g), 'total_counts': float(g['count'].sum())})
    return pd.DataFrame(rows)

def get_vec(df: pd.DataFrame, story: str, stage: str, settings: List[str]):
    vals, sigs = ([], [])
    for s in settings:
        q = df[(df['story'] == story) & (df['stage'] == stage) & (df['setting'] == s)]
        vals.append(float(q['expectation'].iloc[0]) if not q.empty else np.nan)
        sigs.append(float(q['shot_sigma'].iloc[0]) if not q.empty else np.nan)
    return (np.array(vals, dtype=float), np.array(sigs, dtype=float))

def analyze_counts(counts: pd.DataFrame, out_dir: Path, stem: str, quiet: bool=False, write_files: bool=True):
    df = expectation_table(counts)
    if write_files:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / f'{stem}_expectations.csv', index=False)
    lock_settings = LOCK_SETTINGS_SA + LOCK_SETTINGS_GLOBAL
    holdout_settings = HOLDOUT_SETTINGS_SA + HOLDOUT_SETTINGS_GLOBAL
    lp, lsp = get_vec(df, 'plus', 'lock', lock_settings)
    lm, lsm = get_vec(df, 'minus', 'lock', lock_settings)
    hp, hsp = get_vec(df, 'plus', 'holdout', holdout_settings)
    hm, hsm = get_vec(df, 'minus', 'holdout', holdout_settings)
    has_zero = 'zero' in set(df['story'].astype(str))
    if has_zero:
        lz, lsz = get_vec(df, 'zero', 'lock', lock_settings)
        hz, hsz = get_vec(df, 'zero', 'holdout', holdout_settings)
    else:
        lz = np.zeros_like(lp) * np.nan
        hz = np.zeros_like(hp) * np.nan
        hsz = np.zeros_like(hp) * np.nan
    lock_distance = float(np.linalg.norm(lp - lm))
    lock_distance_plus_zero = float(np.linalg.norm(lp - lz)) if has_zero else float('nan')
    lock_distance_minus_zero = float(np.linalg.norm(lm - lz)) if has_zero else float('nan')
    odd = 0.5 * (hp - hm)
    even = 0.5 * (hp + hm) - hz if has_zero else np.zeros_like(odd) * np.nan
    odd_sigma_vec = 0.5 * np.sqrt(hsp * hsp + hsm * hsm)
    G = hsgr_matched_filter(holdout_settings)
    matched_projection = float(np.dot(G, odd))
    matched_sigma = float(math.sqrt(np.nansum((G * odd_sigma_vec) ** 2)))
    matched_z = float(matched_projection / (matched_sigma + 1e-12))
    matched_abs_z = abs(matched_z)
    matched_over_lock_plus_noise = float(abs(matched_projection) / (lock_distance + matched_sigma + 1e-12))
    odd_norm = float(np.linalg.norm(odd))
    even_norm = float(np.linalg.norm(even)) if has_zero else float('nan')
    odd_sigma_norm = float(np.linalg.norm(odd_sigma_vec))
    odd_z = float(odd_norm / (odd_sigma_norm + 1e-12))
    odd_over_lock_plus_noise = float(odd_norm / (lock_distance + odd_sigma_norm + 1e-12))
    odd_even_ratio = float(odd_norm / (even_norm + 1e-12)) if has_zero else float('nan')
    hold_rows = []
    for idx, (s, pp, mm, oo, ss, gg) in enumerate(zip(holdout_settings, hp, hm, odd, odd_sigma_vec, G)):
        hold_rows.append({'setting': s, 'plus': float(pp), 'minus': float(mm), 'zero': float(hz[idx]) if has_zero else float('nan'), 'odd': float(oo), 'even': float(even[idx]) if has_zero else float('nan'), 'odd_sigma': float(ss), 'G_component': float(gg), 'G_weighted_odd': float(gg * oo)})
    if write_files:
        pd.DataFrame(hold_rows).to_csv(out_dir / f'{stem}_holdout_matched.csv', index=False)
    lock_rows = []
    for idx, (s, pp, mm) in enumerate(zip(lock_settings, lp, lm)):
        lock_rows.append({'setting': s, 'plus': float(pp), 'minus': float(mm), 'zero': float(lz[idx]) if has_zero else float('nan'), 'difference_plus_minus': float(pp - mm), 'difference_plus_zero': float(pp - lz[idx]) if has_zero else float('nan'), 'difference_minus_zero': float(mm - lz[idx]) if has_zero else float('nan')})
    if write_files:
        pd.DataFrame(lock_rows).to_csv(out_dir / f'{stem}_lock_differences.csv', index=False)
    summary = {'experiment': 'HSGR MAX-SIGNAL Born-lock holonomy anomaly screen', 'created_utc': now_utc(), 'stem': stem, 'shots': SHOTS, 'alpha': ALPHA, 'beta': BETA, 'area': AREA, 'num_circuits_before_calibration': int(len(STORIES) * len(TWIRL_COMPONENTS) * (len(lock_settings) + len(holdout_settings))), 'lock_settings': lock_settings, 'holdout_settings': holdout_settings, 'lock_distance_plus_minus': lock_distance, 'lock_distance_plus_zero': lock_distance_plus_zero, 'lock_distance_minus_zero': lock_distance_minus_zero, 'zero_echo_control_included': bool(has_zero), 'matched_projection': matched_projection, 'matched_sigma': matched_sigma, 'matched_z': matched_z, 'matched_abs_z': matched_abs_z, 'matched_over_lock_plus_noise': matched_over_lock_plus_noise, 'odd_vector_norm': odd_norm, 'even_vector_norm_vs_zero': even_norm, 'odd_even_ratio': odd_even_ratio, 'odd_sigma_norm': odd_sigma_norm, 'odd_z': odd_z, 'odd_over_lock_plus_noise': odd_over_lock_plus_noise, 'pass_claim_grade_screen': bool(lock_distance < 0.05 and matched_abs_z > PASS_MATCHED_Z_MIN and (matched_over_lock_plus_noise > PASS_MATCHED_OVER_LOCK_PLUS_NOISE_MIN) and (not has_zero or odd_even_ratio > 2.0)), 'standard_QM_null': 'After successful E-twirl Born-lock, plus/minus holdout odd residual should be bounded by lock mismatch, readout/gate systematics, drift, and shot noise.', 'HSGR_forbidden_signature': 'Large matched odd projection in the pre-registered H-SGR direction after small lock distance.', 'matched_filter_direction': 'G ∝ XZ - ZX + 0.7(YZ - ZY) + 0.6(XXX - XYY - YXY + YYX).', 'caveat': 'This is the strongest single-run Born-closure anomaly screen: full checkpoint Pauli-basis lock plus zero echo. A positive result would still require independent replication and process-level controls before claiming Born violation.'}
    if write_files:
        save_json(out_dir / f'{stem}_summary.json', summary)
        if plt is not None:
            fig, ax = plt.subplots(figsize=(8, 5))
            xs = np.arange(len(holdout_settings))
            ax.bar(xs, odd)
            ax.set_xticks(xs)
            ax.set_xticklabels(holdout_settings)
            ax.set_ylabel('odd=(plus-minus)/2')
            ax.set_title(f'Matched projection z={matched_z:.2f}')
            fig.tight_layout()
            fig.savefig(out_dir / f'{stem}_holdout_odd.png', dpi=200)
            plt.close(fig)
    if not quiet:
        print('\n=== CLAIM-GRADE SUMMARY ===')
        print(json.dumps(summary, indent=2))
    return summary

def bootstrap(counts: pd.DataFrame, out_dir: Path, stem: str, nrep: int=BOOTSTRAP_REPLICATES):
    rng = np.random.default_rng(20260428)
    meta_cols = [c for c in counts.columns if c not in {'outcome', 'count'}]
    rows = []
    for b in range(nrep):
        pieces = []
        for keys, g in counts.groupby(meta_cols, dropna=False):
            meta = dict(zip(meta_cols, keys if isinstance(keys, tuple) else (keys,)))
            m = len(str(meta['measure_qubits']).split(',')) if str(meta['measure_qubits']) else 0
            outs = bitstrings(m)
            total = int(round(float(g['count'].sum())))
            if total <= 0:
                continue
            probs = np.array([float(g[g['outcome'].astype(str) == o]['count'].sum()) for o in outs])
            probs = probs / probs.sum() if probs.sum() > 0 else np.ones(len(outs)) / len(outs)
            sample = rng.multinomial(total, probs)
            for o, c in zip(outs, sample):
                pieces.append({**meta, 'outcome': o, 'count': int(c)})
        sample_counts = pd.DataFrame(pieces)
        try:
            s = analyze_counts(sample_counts, out_dir, f'boot_{b}', quiet=True, write_files=False)
            rows.append({'replicate': b, 'lock_distance_plus_minus': s['lock_distance_plus_minus'], 'matched_projection': s['matched_projection'], 'matched_z': s['matched_z'], 'matched_abs_z': s['matched_abs_z'], 'matched_over_lock_plus_noise': s['matched_over_lock_plus_noise'], 'odd_vector_norm': s['odd_vector_norm'], 'odd_z': s['odd_z'], 'even_vector_norm_vs_zero': s.get('even_vector_norm_vs_zero', float('nan')), 'odd_even_ratio': s.get('odd_even_ratio', float('nan')), 'pass_claim_grade_screen': float(s['pass_claim_grade_screen'])})
        except Exception as exc:
            rows.append({'replicate': b, 'error': repr(exc)})
    boot = pd.DataFrame(rows)
    boot.to_csv(out_dir / f'{stem}_bootstrap.csv', index=False)
    ci_rows = []
    for col in boot.columns:
        if col in {'replicate', 'error'}:
            continue
        vals = pd.to_numeric(boot[col], errors='coerce').dropna().to_numpy(float)
        if len(vals):
            ci_rows.append({'metric': col, 'mean': float(np.mean(vals)), 'median': float(np.median(vals)), 'ci_2p5': float(np.quantile(vals, 0.025)), 'ci_97p5': float(np.quantile(vals, 0.975)), 'n': int(len(vals))})
    ci = pd.DataFrame(ci_rows)
    ci.to_csv(out_dir / f'{stem}_bootstrap_CI.csv', index=False)
    print('\n=== BOOTSTRAP CI ===')
    print(ci.to_string(index=False))
    return ci

def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan = {'created_utc': now_utc(), 'name': 'H-SGR CLAIM-GRADE Born-lock holonomy anomaly screen', 'alpha': ALPHA, 'beta': BETA, 'area': AREA, 'shots': SHOTS, 'stories': STORIES, 'twirl_components': TWIRL_COMPONENTS, 'lock_settings': LOCK_SETTINGS_SA + LOCK_SETTINGS_GLOBAL, 'holdout_settings': HOLDOUT_SETTINGS_SA + HOLDOUT_SETTINGS_GLOBAL, 'matched_filter': 'G ∝ XZ - ZX + 0.7(YZ - ZY) + 0.6(XXX - XYY - YXY + YYX)', 'warning': 'Full-lock single-run anomaly screen. Positive result is not standalone Born violation, but it would be much harder to dismiss than compact-lock screens.', 'bugfix_notes': 'Bootstrap is quiet and writes no per-replicate files; summary/CI is always explicit, no generic empty dataframe printer.'}
    save_json(OUT_DIR / 'claim_grade_plan.json', plan)
    print('=' * 80)
    print('H-SGR CLAIM-GRADE BORN-LOCK HOLONOMY IBM')
    print('=' * 80)
    print('Output:', OUT_DIR.resolve())
    print('alpha:', ALPHA, 'beta:', BETA, 'area:', AREA)
    print('shots:', SHOTS)
    print('stories:', STORIES)
    print('twirl:', TWIRL_COMPONENTS)
    print('=' * 80)
    circuits, spec, n_qubits = build_circuits()
    print(f'Prepared {len(circuits)} circuits before calibration.')
    spec.to_csv(OUT_DIR / 'born_lock_claim_grade_circuit_spec.csv', index=False)
    try:
        counts, _ = run_ibm_job(circuits, spec, 'born_lock_claim_grade', OUT_DIR, n_qubits)
        analyze_counts(counts, OUT_DIR, 'born_lock_claim_grade_raw')
        active_counts = counts
        if INCLUDE_READOUT_CALIBRATION:
            active_counts, _ = run_calibration_and_mitigate(counts, 'born_lock_claim_grade', OUT_DIR, n_qubits)
            if APPLY_READOUT_MITIGATION:
                analyze_counts(active_counts, OUT_DIR, 'born_lock_claim_grade_mitigated')
        bootstrap(active_counts, OUT_DIR, 'born_lock_claim_grade_active', BOOTSTRAP_REPLICATES)
        print('\nDONE:', OUT_DIR.resolve())
    except Exception as exc:
        save_json(OUT_DIR / 'born_lock_claim_grade_ERROR.json', {'error': repr(exc), 'time_utc': now_utc()})
        print('ERROR:', repr(exc))
        if STRICT_ERRORS:
            raise
if __name__ == '__main__':
    main()
