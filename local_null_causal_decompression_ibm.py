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
OUT_DIR = Path('hsgr_local_null_causal_decompression_outputs')
SHOTS = 4096
BOOTSTRAP_REPLICATES = 500
CHI = math.pi / 2.0
PHASES = [('minus', -CHI), ('zero', 0.0), ('plus', +CHI)]
LOCAL_A_SETTINGS = ['X', 'Y', 'Z']
FRAME_SETTINGS = ['XX', 'YY', 'XY', 'YX']
DEPHASE_COMPONENTS = ['I', 'Z']
INCLUDE_READOUT_CALIBRATION = True
APPLY_READOUT_MITIGATION = True
RANDOMIZE_CIRCUIT_ORDER = True
STRICT_ERRORS = True
PASS_LOCAL_NULL_MAX = 0.08
PASS_COH_FRAME_MIN = 1.0
PASS_DEPH_FRAME_MAX = 0.25
PASS_TOPDOWN_RATIO_MIN = 8.0
PASS_FIBRE_VETO_RATIO_MIN = 4.0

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

def wrap_angle(x: float) -> float:
    return float((x + math.pi) % (2 * math.pi) - math.pi)

def circular_abs_diff(a: float, b: float) -> float:
    if not np.isfinite(a) or not np.isfinite(b):
        return float('nan')
    return abs(wrap_angle(a - b))

def vector_norm(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.linalg.norm(x))

def safe_ratio(a: float, b: float, eps: float=1e-09) -> float:
    return float(a / (b + eps))

def cv(vals: np.ndarray) -> float:
    vals = np.asarray(vals, dtype=float)
    if len(vals) == 0 or abs(np.nanmean(vals)) < 1e-12:
        return float('nan')
    return float(np.nanstd(vals) / abs(np.nanmean(vals)))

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
    meta = {'created_utc': now_utc(), 'python': sys.version, 'platform': platform.platform(), 'qiskit_version': getattr(qiskit, '__version__', 'unknown'), 'qiskit_ibm_runtime_version': getattr(qir, '__version__', 'unknown'), 'sampler_kind': sampler_kind, 'backend_name': getattr(backend, 'name', None), 'backend_repr': repr(backend), 'shots': SHOTS, 'chi': CHI, 'ibm_channel': IBM_CHANNEL, 'ibm_instance': IBM_INSTANCE, 'forced_backend_name': FORCE_BACKEND_NAME}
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
            rows.append({'experiment': 'readout_calibration', 'phase_label': 'calibration', 'channel': 'calibration', 'mix_component': '', 'stage': 'calibration', 'measure_type': 'calibration', 'measure_qubits': ','.join(map(str, mq)), 'setting': 'Z' * m, 'prepared': prep, 'circuit_index': len(circuits) - 1})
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

def base_checkpoint_builder(phase_angle: float, stage: str, channel: str, mix_component: str):

    def build(qc):
        qc.h(0)
        qc.cx(0, 1)
        apply_full_transfer(qc, 1.0, 0, 2)
        qc.rz(phase_angle, 1)
        if stage == 'final':
            if channel == 'dephased':
                apply_pauli(qc, 2, mix_component)
            elif channel == 'coherent':
                pass
            else:
                raise ValueError(channel)
            apply_inverse_transfer(qc, 1.0, 0, 2)
        elif stage == 'checkpoint':
            pass
        else:
            raise ValueError(stage)
    return build

def build_circuits():
    n = 3
    circuits, rows = ([], [])
    for phase_label, angle in PHASES:
        for setting in LOCAL_A_SETTINGS:
            meta = {'experiment': 'local_null_causal_decompression', 'phase_label': phase_label, 'phase_angle': float(angle), 'channel': 'checkpoint', 'mix_component': '', 'stage': 'checkpoint', 'measure_type': 'local_A', 'measure_qubits': '1', 'setting': setting}
            circ = make_measurement_circuit(n, base_checkpoint_builder(angle, 'checkpoint', 'coherent', ''), [1], setting, f'lncd_{phase_label}_checkpoint_A_{setting}')
            meta['circuit_index'] = len(circuits)
            circuits.append(circ)
            rows.append(meta)
        for setting in FRAME_SETTINGS:
            meta = {'experiment': 'local_null_causal_decompression', 'phase_label': phase_label, 'phase_angle': float(angle), 'channel': 'coherent', 'mix_component': 'I', 'stage': 'final', 'measure_type': 'final_SA_frame', 'measure_qubits': '0,1', 'setting': setting}
            circ = make_measurement_circuit(n, base_checkpoint_builder(angle, 'final', 'coherent', 'I'), [0, 1], setting, f'lncd_{phase_label}_coh_final_{setting}')
            meta['circuit_index'] = len(circuits)
            circuits.append(circ)
            rows.append(meta)
        for mix in DEPHASE_COMPONENTS:
            for setting in FRAME_SETTINGS:
                meta = {'experiment': 'local_null_causal_decompression', 'phase_label': phase_label, 'phase_angle': float(angle), 'channel': 'dephased', 'mix_component': mix, 'stage': 'final', 'measure_type': 'final_SA_frame', 'measure_qubits': '0,1', 'setting': setting}
                circ = make_measurement_circuit(n, base_checkpoint_builder(angle, 'final', 'dephased', mix), [0, 1], setting, f'lncd_{phase_label}_deph_{mix}_final_{setting}')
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

def aggregate_mixtures(counts: pd.DataFrame) -> pd.DataFrame:
    group_cols = [c for c in counts.columns if c not in {'count', 'circuit_index', 'submitted_index', 'mix_component'}]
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
    agg = aggregate_mixtures(counts)
    rows = []
    group_cols = ['phase_label', 'phase_angle', 'channel', 'stage', 'measure_type', 'setting', 'measure_qubits']
    for keys, g in agg.groupby(group_cols, dropna=False):
        phase_label, phase_angle, channel, stage, measure_type, setting, measure_qubits = keys
        rows.append({'phase_label': phase_label, 'phase_angle': float(phase_angle), 'channel': channel, 'stage': stage, 'measure_type': measure_type, 'setting': setting, 'measure_qubits': measure_qubits, 'expectation': expectation(g), 'shot_sigma': shot_sigma(g), 'total_counts': float(g['count'].sum())})
    return pd.DataFrame(rows)

def get_expectation(df: pd.DataFrame, phase_label: str, channel: str, stage: str, setting: str) -> float:
    q = df[(df['phase_label'] == phase_label) & (df['channel'] == channel) & (df['stage'] == stage) & (df['setting'] == setting)]
    if q.empty:
        return float('nan')
    return float(q['expectation'].iloc[0])

def local_A_vector(df: pd.DataFrame, phase_label: str) -> np.ndarray:
    return np.array([get_expectation(df, phase_label, 'checkpoint', 'checkpoint', s) for s in LOCAL_A_SETTINGS], dtype=float)

def frame_kvec(df: pd.DataFrame, phase_label: str, channel: str) -> np.ndarray:
    return np.array([get_expectation(df, phase_label, channel, 'final', s) for s in FRAME_SETTINGS], dtype=float)

def frame_phase(k: np.ndarray) -> float:
    d = dict(zip(FRAME_SETTINGS, np.asarray(k, dtype=float)))
    A = 0.5 * (d.get('XX', 0.0) - d.get('YY', 0.0))
    B = 0.5 * (d.get('XY', 0.0) + d.get('YX', 0.0))
    r = math.sqrt(A * A + B * B)
    if r < 1e-09:
        return float('nan')
    return float(math.atan2(B, A))

def frame_radius(k: np.ndarray) -> float:
    d = dict(zip(FRAME_SETTINGS, np.asarray(k, dtype=float)))
    A = 0.5 * (d.get('XX', 0.0) - d.get('YY', 0.0))
    B = 0.5 * (d.get('XY', 0.0) + d.get('YX', 0.0))
    return float(math.sqrt(A * A + B * B))

def analyze_counts(counts: pd.DataFrame, out_dir: Path, stem: str, quiet: bool=False, write_files: bool=True):
    df = expectation_table(counts)
    if write_files:
        out_dir.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_dir / f'{stem}_expectations.csv', index=False)
    local_plus = local_A_vector(df, 'plus')
    local_minus = local_A_vector(df, 'minus')
    local_zero = local_A_vector(df, 'zero')
    d_local_pm = vector_norm(local_plus - local_minus)
    d_local_pz = vector_norm(local_plus - local_zero)
    d_local_mz = vector_norm(local_minus - local_zero)
    local_norms = {'plus': vector_norm(local_plus), 'minus': vector_norm(local_minus), 'zero': vector_norm(local_zero)}
    k_plus_coh = frame_kvec(df, 'plus', 'coherent')
    k_minus_coh = frame_kvec(df, 'minus', 'coherent')
    k_zero_coh = frame_kvec(df, 'zero', 'coherent')
    k_plus_deph = frame_kvec(df, 'plus', 'dephased')
    k_minus_deph = frame_kvec(df, 'minus', 'dephased')
    k_zero_deph = frame_kvec(df, 'zero', 'dephased')
    d_frame_coh = vector_norm(k_plus_coh - k_minus_coh)
    d_frame_deph = vector_norm(k_plus_deph - k_minus_deph)
    d_frame_coh_zero_avg = 0.5 * (vector_norm(k_plus_coh - k_zero_coh) + vector_norm(k_minus_coh - k_zero_coh))
    d_frame_deph_zero_avg = 0.5 * (vector_norm(k_plus_deph - k_zero_deph) + vector_norm(k_minus_deph - k_zero_deph))
    phase_plus_coh = frame_phase(k_plus_coh)
    phase_minus_coh = frame_phase(k_minus_coh)
    phase_plus_deph = frame_phase(k_plus_deph)
    phase_minus_deph = frame_phase(k_minus_deph)
    phase_sep_coh = circular_abs_diff(phase_plus_coh, phase_minus_coh)
    phase_sep_deph = circular_abs_diff(phase_plus_deph, phase_minus_deph)
    radius_plus_coh = frame_radius(k_plus_coh)
    radius_minus_coh = frame_radius(k_minus_coh)
    radius_plus_deph = frame_radius(k_plus_deph)
    radius_minus_deph = frame_radius(k_minus_deph)
    topdown_ratio = safe_ratio(d_frame_coh, d_local_pm + 1.0 / math.sqrt(SHOTS))
    fibre_veto_ratio = safe_ratio(d_frame_coh, d_frame_deph + 1.0 / math.sqrt(SHOTS))
    pass_local_null = bool(d_local_pm < PASS_LOCAL_NULL_MAX)
    pass_coh_effect = bool(d_frame_coh > PASS_COH_FRAME_MIN)
    pass_deph_veto = bool(d_frame_deph < PASS_DEPH_FRAME_MAX)
    pass_topdown = bool(topdown_ratio > PASS_TOPDOWN_RATIO_MIN)
    pass_fibre_veto = bool(fibre_veto_ratio > PASS_FIBRE_VETO_RATIO_MIN)
    pass_strong = bool(pass_local_null and pass_coh_effect and pass_deph_veto and pass_topdown and pass_fibre_veto)
    frame_rows = []
    for phase_label, channel, k in [('plus', 'coherent', k_plus_coh), ('minus', 'coherent', k_minus_coh), ('zero', 'coherent', k_zero_coh), ('plus', 'dephased', k_plus_deph), ('minus', 'dephased', k_minus_deph), ('zero', 'dephased', k_zero_deph)]:
        row = {'phase_label': phase_label, 'channel': channel}
        row.update({s: float(v) for s, v in zip(FRAME_SETTINGS, k)})
        row['frame_phase'] = frame_phase(k)
        row['frame_radius'] = frame_radius(k)
        row['frame_norm'] = vector_norm(k)
        frame_rows.append(row)
    local_rows = []
    for phase_label, vec in [('plus', local_plus), ('minus', local_minus), ('zero', local_zero)]:
        row = {'phase_label': phase_label}
        row.update({s: float(v) for s, v in zip(LOCAL_A_SETTINGS, vec)})
        row['local_A_norm'] = vector_norm(vec)
        local_rows.append(row)
    if write_files:
        pd.DataFrame(frame_rows).to_csv(out_dir / f'{stem}_frame_vectors.csv', index=False)
        pd.DataFrame(local_rows).to_csv(out_dir / f'{stem}_local_A_vectors.csv', index=False)
    summary = {'experiment': 'H-SGR local-null causal decompression', 'created_utc': now_utc(), 'stem': stem, 'shots': SHOTS, 'chi': CHI, 'expected_coherent_phase_separation': math.pi, 'phase_labels': [p[0] for p in PHASES], 'local_A_settings': LOCAL_A_SETTINGS, 'frame_settings': FRAME_SETTINGS, 'D_local_plus_minus': d_local_pm, 'D_local_plus_zero': d_local_pz, 'D_local_minus_zero': d_local_mz, 'local_A_norms': local_norms, 'D_frame_coherent_plus_minus': d_frame_coh, 'D_frame_dephased_plus_minus': d_frame_deph, 'D_frame_coherent_zero_avg': d_frame_coh_zero_avg, 'D_frame_dephased_zero_avg': d_frame_deph_zero_avg, 'phase_plus_coherent': phase_plus_coh, 'phase_minus_coherent': phase_minus_coh, 'phase_separation_coherent': phase_sep_coh, 'phase_plus_dephased': phase_plus_deph, 'phase_minus_dephased': phase_minus_deph, 'phase_separation_dephased': phase_sep_deph, 'frame_radius_plus_coherent': radius_plus_coh, 'frame_radius_minus_coherent': radius_minus_coh, 'frame_radius_plus_dephased': radius_plus_deph, 'frame_radius_minus_dephased': radius_minus_deph, 'topdown_ratio_frame_over_local': topdown_ratio, 'fibre_veto_ratio_coherent_over_dephased': fibre_veto_ratio, 'pass_local_null': pass_local_null, 'pass_coherent_frame_effect': pass_coh_effect, 'pass_dephased_veto': pass_deph_veto, 'pass_topdown_ratio': pass_topdown, 'pass_fibre_veto_ratio': pass_fibre_veto, 'pass_strong_local_null_causal_decompression': pass_strong, 'claim_if_passed': 'A locally invisible intervention becomes causally readable only through coherent global-fibre decompression.', 'interpretation': 'Born remains local statistical readout; H-SGR identifies the global coherent fibre as the causal carrier of what later appears locally.', 'caveat': 'This is not a Born-violation test. It is a top-down causal decompression test with dephased-fibre veto.'}
    if write_files:
        save_json(out_dir / f'{stem}_summary.json', summary)
        if plt is not None:
            fig, ax = plt.subplots(figsize=(8, 5))
            labels = ['local +/−', 'frame coh +/−', 'frame deph +/−']
            vals = [d_local_pm, d_frame_coh, d_frame_deph]
            ax.bar(np.arange(len(vals)), vals)
            ax.set_xticks(np.arange(len(vals)))
            ax.set_xticklabels(labels)
            ax.set_ylabel('distance')
            ax.set_title('Local-null causal decompression distances')
            fig.tight_layout()
            fig.savefig(out_dir / f'{stem}_distances.png', dpi=200)
            plt.close(fig)
    if not quiet:
        print('\n=== LOCAL-NULL CAUSAL DECOMPRESSION SUMMARY ===')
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
            rows.append({'replicate': b, 'D_local_plus_minus': s['D_local_plus_minus'], 'D_frame_coherent_plus_minus': s['D_frame_coherent_plus_minus'], 'D_frame_dephased_plus_minus': s['D_frame_dephased_plus_minus'], 'phase_separation_coherent': s['phase_separation_coherent'], 'topdown_ratio_frame_over_local': s['topdown_ratio_frame_over_local'], 'fibre_veto_ratio_coherent_over_dephased': s['fibre_veto_ratio_coherent_over_dephased'], 'pass_strong': float(s['pass_strong_local_null_causal_decompression'])})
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
    plan = {'created_utc': now_utc(), 'name': 'H-SGR local-null causal decompression', 'shots': SHOTS, 'chi': CHI, 'phases': PHASES, 'local_A_settings': LOCAL_A_SETTINGS, 'frame_settings': FRAME_SETTINGS, 'dephase_components': DEPHASE_COMPONENTS, 'core_prediction': 'D_local(+,-) ≈ 0, D_frame_coherent(+,-) large, D_frame_dephased(+,-) small.', 'interpretation': 'Statistical locality at the checkpoint, causal global-fibre decompression at final readout.'}
    save_json(OUT_DIR / 'local_null_causal_decompression_plan.json', plan)
    print('=' * 80)
    print('H-SGR LOCAL-NULL CAUSAL DECOMPRESSION')
    print('=' * 80)
    print('Output:', OUT_DIR.resolve())
    print('Shots:', SHOTS)
    print('chi:', CHI)
    print('phases:', PHASES)
    print('=' * 80)
    circuits, spec, n_qubits = build_circuits()
    print(f'Prepared {len(circuits)} circuits before calibration.')
    spec.to_csv(OUT_DIR / 'local_null_causal_decompression_circuit_spec.csv', index=False)
    try:
        counts, _ = run_ibm_job(circuits, spec, 'local_null_causal_decompression', OUT_DIR, n_qubits)
        analyze_counts(counts, OUT_DIR, 'local_null_causal_decompression_raw')
        active_counts = counts
        if INCLUDE_READOUT_CALIBRATION:
            active_counts, _ = run_calibration_and_mitigate(counts, 'local_null_causal_decompression', OUT_DIR, n_qubits)
            if APPLY_READOUT_MITIGATION:
                analyze_counts(active_counts, OUT_DIR, 'local_null_causal_decompression_mitigated')
        bootstrap(active_counts, OUT_DIR, 'local_null_causal_decompression_active', BOOTSTRAP_REPLICATES)
        print('\nDONE:', OUT_DIR.resolve())
    except Exception as exc:
        save_json(OUT_DIR / 'local_null_causal_decompression_ERROR.json', {'error': repr(exc), 'time_utc': now_utc()})
        print('ERROR:', repr(exc))
        if STRICT_ERRORS:
            raise
if __name__ == '__main__':
    main()
