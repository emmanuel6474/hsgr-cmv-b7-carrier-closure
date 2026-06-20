from __future__ import annotations
import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
token = ""
PLATFORM = 'qpu:belenos'
SHOTS_MAIN = 320
SHOTS_CAL = 80
K_HISTORY = 1
OUTDIR = 'hsgr_quandela_HOM_history_distinguishability_results'
ALPHA = 7.0 * math.pi / 9.0
BETA = 13.0 * math.pi / 24.0
AREA = ALPHA * BETA
CONSERVATIVE_COIN_CAP = 0.01
FIVE_SIGMA_ONE_SIDED_P = 2.866515718791933e-07
MIN_VALID_COUNTS = 40
MODE_MAP_MIN_DOMINANCE = 0.7
SAVE_RAW_COUNTS = True
N_MODES = 4
HOM_INPUT_STATE = [0, 1, 1, 0]
EPS = 1e-12

def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat()

def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding='utf-8')

def write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    keys = sorted(set().union(*(r.keys() for r in rows)))
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def stable_hash(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode('utf-8')).hexdigest()

@dataclass
class GateOp:
    kind: str
    modes: Tuple[int, ...]
    theta: float | None = None
    phi: float | None = None
    name: str = ''

@dataclass
class JobSpec:
    name: str
    kind: str
    upper: str = 'zero'
    lower: str = 'zero'
    K: int = K_HISTORY
    input_mode: int = 0
    shots: int = SHOTS_MAIN

def h2() -> np.ndarray:
    return np.array([[1, 1], [1, -1]], dtype=complex) / math.sqrt(2)

def rx(theta: float) -> np.ndarray:
    c = math.cos(theta / 2.0)
    s = math.sin(theta / 2.0)
    return np.array([[c, -1j * s], [-1j * s, c]], dtype=complex)

def phase(phi: float) -> complex:
    return np.exp(1j * phi)

def embed_2mode(u2: np.ndarray, m: int, i: int, j: int) -> np.ndarray:
    u = np.eye(m, dtype=complex)
    u[np.ix_([i, j], [i, j])] = u2
    return u

def op_h(i: int, j: int, name: str='') -> GateOp:
    assert abs(i - j) == 1, f'non-adjacent H requested: {(i, j)}'
    return GateOp('h', (min(i, j), max(i, j)), name=name or 'H')

def op_rx(theta: float, i: int, j: int, name: str='') -> GateOp:
    assert abs(i - j) == 1, f'non-adjacent Rx requested: {(i, j)}'
    return GateOp('rx', (min(i, j), max(i, j)), theta=theta, name=name or f'Rx({theta:.6g})')

def op_ps(phi: float, i: int, name: str='') -> GateOp:
    return GateOp('ps', (i,), phi=phi, name=name or f'PS({phi:.6g})')

def gate_matrix(op: GateOp) -> np.ndarray:
    if op.kind == 'h':
        return h2()
    if op.kind == 'rx':
        return rx(float(op.theta))
    raise ValueError(op.kind)

def assert_all_adjacent(ops: Sequence[GateOp]) -> None:
    for op in ops:
        if len(op.modes) == 2 and abs(op.modes[0] - op.modes[1]) != 1:
            raise RuntimeError(f'Non-adjacent gate found: {op}')

def plus_loop_only(q0: int, q1: int) -> List[GateOp]:
    return [op_ps(+ALPHA, q1, 'plus_P_alpha'), op_rx(+BETA, q0, q1, 'plus_Rx_beta'), op_ps(-ALPHA, q1, 'plus_P_minus_alpha'), op_rx(-BETA, q0, q1, 'plus_Rx_minus_beta')]

def plus_loop_inverse(q0: int, q1: int) -> List[GateOp]:
    return [op_rx(+BETA, q0, q1, 'plus_inv_Rx_beta'), op_ps(+ALPHA, q1, 'plus_inv_P_alpha'), op_rx(-BETA, q0, q1, 'plus_inv_Rx_minus_beta'), op_ps(-ALPHA, q1, 'plus_inv_P_minus_alpha')]

def minus_loop_only(q0: int, q1: int) -> List[GateOp]:
    return [op_rx(+BETA, q0, q1, 'minus_Rx_beta'), op_ps(+ALPHA, q1, 'minus_P_alpha'), op_rx(-BETA, q0, q1, 'minus_Rx_minus_beta'), op_ps(-ALPHA, q1, 'minus_P_minus_alpha')]

def minus_loop_inverse(q0: int, q1: int) -> List[GateOp]:
    return [op_ps(+ALPHA, q1, 'minus_inv_P_alpha'), op_rx(+BETA, q0, q1, 'minus_inv_Rx_beta'), op_ps(-ALPHA, q1, 'minus_inv_P_minus_alpha'), op_rx(-BETA, q0, q1, 'minus_inv_Rx_minus_beta')]

def zero_matched_block(q0: int, q1: int) -> List[GateOp]:
    return [op_ps(+ALPHA, q1, 'zero_P_alpha_1'), op_ps(-ALPHA, q1, 'zero_P_minus_alpha_1'), op_rx(+BETA, q0, q1, 'zero_Rx_beta_1'), op_rx(-BETA, q0, q1, 'zero_Rx_minus_beta_1'), op_ps(+ALPHA, q1, 'zero_P_alpha_2'), op_ps(-ALPHA, q1, 'zero_P_minus_alpha_2'), op_rx(+BETA, q0, q1, 'zero_Rx_beta_2'), op_rx(-BETA, q0, q1, 'zero_Rx_minus_beta_2')]

def closed_history_block(name: str, q0: int, q1: int) -> List[GateOp]:
    if name == 'plus':
        return plus_loop_only(q0, q1) + plus_loop_inverse(q0, q1)
    if name == 'minus':
        return minus_loop_only(q0, q1) + minus_loop_inverse(q0, q1)
    if name == 'zero':
        return zero_matched_block(q0, q1)
    if name == 'route':
        return []
    raise ValueError(name)

def circuit_ops(job: JobSpec) -> List[GateOp]:
    if job.kind == 'identity':
        return []
    ops: List[GateOp] = []
    for _ in range(int(job.K)):
        ops += closed_history_block(job.upper, 0, 1)
        ops += closed_history_block(job.lower, 2, 3)
    ops.append(op_h(1, 2, 'final_HOM_H_12'))
    assert_all_adjacent(ops)
    return ops

def exact_unitary(ops: Sequence[GateOp]) -> np.ndarray:
    u = np.eye(N_MODES, dtype=complex)
    for op in ops:
        if op.kind in ('h', 'rx'):
            i, j = op.modes
            g = embed_2mode(gate_matrix(op), N_MODES, i, j)
        elif op.kind == 'ps':
            g = np.eye(N_MODES, dtype=complex)
            g[op.modes[0], op.modes[0]] = phase(float(op.phi))
        else:
            raise ValueError(op.kind)
        u = g @ u
    return u

def permanent_2x2(a: np.ndarray) -> complex:
    return a[0, 0] * a[1, 1] + a[0, 1] * a[1, 0]

def two_photon_probabilities_from_unitary(u: np.ndarray, input_occ: List[int]) -> Dict[str, float]:
    in_modes: List[int] = []
    for m, occ in enumerate(input_occ):
        in_modes += [m] * int(occ)
    if len(in_modes) != 2:
        raise ValueError('This helper only supports total photon number 2.')
    states = []
    for i in range(N_MODES):
        occ = [0] * N_MODES
        occ[i] = 2
        states.append(tuple(occ))
    for i in range(N_MODES):
        for j in range(i + 1, N_MODES):
            occ = [0] * N_MODES
            occ[i] = 1
            occ[j] = 1
            states.append(tuple(occ))
    in_norm = math.sqrt(math.prod((math.factorial(x) for x in input_occ)))
    out: Dict[str, float] = {}
    for out_occ in states:
        out_modes: List[int] = []
        for m, occ in enumerate(out_occ):
            out_modes += [m] * int(occ)
        sub = np.array([[u[out_modes[r], in_modes[c]] for c in range(2)] for r in range(2)], dtype=complex)
        amp = permanent_2x2(sub)
        out_norm = math.sqrt(math.prod((math.factorial(x) for x in out_occ)))
        p = abs(amp / (in_norm * out_norm)) ** 2
        out['|' + ','.join(map(str, out_occ)) + '>'] = float(p)
    s = sum(out.values())
    return {k: float(v / s) for k, v in out.items()} if s > 0 else out

def qm_two_photon_distribution(job: JobSpec) -> Dict[str, float]:
    if job.kind == 'identity':
        return {}
    u = exact_unitary(circuit_ops(job))
    return two_photon_probabilities_from_unitary(u, HOM_INPUT_STATE)

def qm_hom_coin_probability(job: JobSpec) -> float:
    return float(qm_two_photon_distribution(job).get('|0,1,1,0>', 0.0))

def two_mode_unitary(ops: Sequence[GateOp]) -> np.ndarray:
    u = np.eye(2, dtype=complex)
    for op in ops:
        if op.kind == 'rx':
            g = rx(float(op.theta))
        elif op.kind == 'ps':
            g = np.eye(2, dtype=complex)
            g[1, 1] = phase(float(op.phi))
        else:
            raise ValueError(op.kind)
        u = g @ u
    return u

def F_delta() -> float:
    up = two_mode_unitary(plus_loop_only(0, 1))
    um = two_mode_unitary(minus_loop_only(0, 1))
    return float(0.5 * np.linalg.norm(up - um, ord='fro'))

def parse_perceval_state_key(k: Any) -> Tuple[int, ...]:
    if isinstance(k, tuple):
        return tuple((int(x) for x in k))
    s = str(k).strip()
    if s.startswith('|') and s.endswith('>'):
        inner = s[1:-1]
        return tuple((int(x.strip()) for x in inner.split(','))) if inner else tuple()
    raise ValueError(f'Cannot parse Perceval state key: {s}')

def normalize_remote_counts(raw: Any) -> Dict[Tuple[int, ...], int]:
    if isinstance(raw, dict) and 'results' in raw:
        raw = raw['results']
    return {parse_perceval_state_key(k): int(v) for k, v in raw.items()}

def build_perceval_circuit(job: JobSpec):
    import perceval as pcvl
    from perceval.components import BS, PS
    circuit = pcvl.Circuit(N_MODES, name=f'hsgr_hom_{job.name}')
    for op in circuit_ops(job):
        if op.kind == 'h':
            circuit.add(op.modes[0], BS.H())
        elif op.kind == 'rx':
            circuit.add(op.modes[0], BS.Rx(theta=float(op.theta)))
        elif op.kind == 'ps':
            circuit.add(op.modes[0], PS(phi=float(op.phi)))
        else:
            raise ValueError(op.kind)
    return circuit

def run_quandela_job(job: JobSpec) -> Dict[Tuple[int, ...], int]:
    import perceval as pcvl
    from perceval import RemoteProcessor
    from perceval.algorithm import Sampler
    if not token.strip():
        raise RuntimeError('token vuoto. Metti token = "..." in alto.')
    processor = RemoteProcessor(PLATFORM, token.strip())
    processor.set_circuit(build_perceval_circuit(job))
    if job.kind == 'identity':
        inp = [0] * N_MODES
        inp[int(job.input_mode)] = 1
        processor.with_input(pcvl.BasicState(inp))
        processor.min_detected_photons_filter(1)
    else:
        processor.with_input(pcvl.BasicState(HOM_INPUT_STATE))
        processor.min_detected_photons_filter(2)
    sampler = Sampler(processor, max_shots_per_call=int(job.shots))
    sampler.default_job_name = f'hsgr_hom_{job.name}'
    result = sampler.sample_count(int(job.shots))
    return normalize_remote_counts(result)

def total_photons(state: Tuple[int, ...]) -> int:
    return int(sum(state))

def state_str(state: Tuple[int, ...]) -> str:
    return '|' + ','.join(map(str, state)) + '>'

def apply_mapping_to_state(state: Tuple[int, ...], detector_to_logical: Optional[Dict[int, int]]) -> Optional[Tuple[int, ...]]:
    if detector_to_logical is None:
        return tuple(state)
    if len(state) != N_MODES:
        return None
    out = [0] * N_MODES
    for obs_mode, occ in enumerate(state):
        logical = detector_to_logical.get(obs_mode)
        if logical is None:
            return None
        out[logical] += int(occ)
    return tuple(out)

def counts_by_corrected_state(counts: Dict[Tuple[int, ...], int], detector_to_logical: Optional[Dict[int, int]]) -> Tuple[Dict[Tuple[int, ...], int], int]:
    out: Dict[Tuple[int, ...], int] = {}
    invalid = 0
    for state, c in counts.items():
        mapped = apply_mapping_to_state(state, detector_to_logical)
        if mapped is None:
            invalid += int(c)
        else:
            out[mapped] = out.get(mapped, 0) + int(c)
    return (out, invalid)

def counts_by_observed_mode_single_photon(counts: Dict[Tuple[int, ...], int]) -> Dict[int, int]:
    out = {i: 0 for i in range(N_MODES)}
    invalid = 0
    for state, c in counts.items():
        if len(state) != N_MODES or total_photons(state) != 1:
            invalid += int(c)
            continue
        for i, occ in enumerate(state):
            if occ == 1:
                out[i] += int(c)
                break
    out[-1] = invalid
    return out

def is_hom_coin(state: Tuple[int, ...]) -> bool:
    return len(state) == N_MODES and state == (0, 1, 1, 0)

def is_aux_leak(state: Tuple[int, ...]) -> bool:
    return len(state) == N_MODES and total_photons(state) == 2 and (state[0] + state[3] > 0)

def binomial_tail_ge(n: int, k: int, p: float) -> float:
    if n <= 0:
        return float('nan')
    if k <= 0:
        return 1.0
    p = float(min(max(p, 0.0), 1.0))
    total = 0.0
    for j in range(k, n + 1):
        total += math.comb(n, j) * p ** j * (1.0 - p) ** (n - j)
    return float(min(max(total, 0.0), 1.0))

def clopper_pearson_upper(k: int, n: int, alpha: float=0.05) -> float:
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0

    def cdf_leq(p: float) -> float:
        s = 0.0
        for j in range(k + 1):
            s += math.comb(n, j) * p ** j * (1.0 - p) ** (n - j)
        return s
    lo, hi = (0.0, 1.0)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if cdf_leq(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return float(hi)

def min_k_for_tail(n: int, p: float, alpha: float) -> Optional[int]:
    for k in range(n + 1):
        if binomial_tail_ge(n, k, p) <= alpha:
            return k
    return None

def two_proportion_z(k1: int, n1: int, k2: int, n2: int) -> float:
    if n1 <= 0 or n2 <= 0:
        return float('nan')
    p1 = k1 / n1
    p2 = k2 / n2
    p = (k1 + k2) / (n1 + n2)
    se = math.sqrt(max(EPS, p * (1 - p) * (1 / n1 + 1 / n2)))
    return float((p1 - p2) / se)

def summarize_identity_calibration(job: JobSpec, counts: Dict[Tuple[int, ...], int]) -> Dict[str, Any]:
    mode_counts = counts_by_observed_mode_single_photon(counts)
    valid = sum((mode_counts[i] for i in range(N_MODES)))
    allowed = int(job.input_mode)
    forbidden = valid - int(mode_counts.get(allowed, 0))
    return {'job': job.name, 'kind': job.kind, 'input_mode': int(job.input_mode), 'shots_requested': int(job.shots), 'valid_counts': int(valid), 'invalid_counts': int(mode_counts.get(-1, 0)), 'allowed_mode': allowed, 'allowed_count': int(mode_counts.get(allowed, 0)), 'forbidden_count': int(forbidden), 'forbidden_fraction': forbidden / valid if valid else float('nan'), 'mode_counts': {str(k): int(v) for k, v in mode_counts.items()}, 'ops_count': len(circuit_ops(job)), 'ops_sha256': stable_hash([asdict(op) for op in circuit_ops(job)])}

def summarize_hom_job(job: JobSpec, corrected_counts: Dict[Tuple[int, ...], int], invalid_mapping: int) -> Dict[str, Any]:
    valid = sum((c for s, c in corrected_counts.items() if total_photons(s) == 2))
    malformed = sum((c for s, c in corrected_counts.items() if total_photons(s) != 2)) + invalid_mapping
    coin_count = sum((c for s, c in corrected_counts.items() if is_hom_coin(s)))
    aux_count = sum((c for s, c in corrected_counts.items() if is_aux_leak(s)))
    bunch_11 = int(corrected_counts.get((0, 2, 0, 0), 0))
    bunch_22 = int(corrected_counts.get((0, 0, 2, 0), 0))
    return {'job': job.name, 'kind': job.kind, 'upper': job.upper, 'lower': job.lower, 'K': int(job.K), 'shots_requested': int(job.shots), 'valid_two_photon_counts': int(valid), 'invalid_or_malformed_counts': int(malformed), 'hom_coin_count': int(coin_count), 'hom_coin_fraction': coin_count / valid if valid else float('nan'), 'aux_leak_count': int(aux_count), 'aux_leak_fraction': aux_count / valid if valid else float('nan'), 'bunch_mode1_count': int(bunch_11), 'bunch_mode2_count': int(bunch_22), 'qm_hom_coin_probability': qm_hom_coin_probability(job), 'corrected_state_counts': {state_str(s): int(c) for s, c in sorted(corrected_counts.items())}, 'ops_count': len(circuit_ops(job)), 'ops_sha256': stable_hash([asdict(op) for op in circuit_ops(job)])}

def aggregate_coin(rows: List[Dict[str, Any]]) -> Tuple[int, int]:
    k = sum((int(r['hom_coin_count']) for r in rows))
    n = sum((int(r['valid_two_photon_counts']) for r in rows))
    return (k, n)

def infer_mapping(cal_raw: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    logical_to_detector: Dict[int, int] = {}
    dominance: Dict[int, float] = {}
    issues = []
    ok = True
    for i in range(N_MODES):
        key = f'mode_cal_input{i}'
        s = cal_raw.get(key)
        if s is None:
            ok = False
            issues.append(f'missing {key}')
            continue
        counts = {int(k): int(v) for k, v in s['mode_counts'].items()}
        valid = int(s['valid_counts'])
        if valid <= 0:
            ok = False
            issues.append(f'zero valid counts for input {i}')
            continue
        det = max(range(N_MODES), key=lambda m: counts.get(m, 0))
        frac = counts.get(det, 0) / valid
        logical_to_detector[i] = int(det)
        dominance[i] = float(frac)
        if frac < MODE_MAP_MIN_DOMINANCE:
            ok = False
            issues.append(f'input {i} dominance {frac:.3f} below threshold')
    if len(set(logical_to_detector.values())) != len(logical_to_detector):
        ok = False
        issues.append(f'non-bijective mapping {logical_to_detector}')
    detector_to_logical = {det: logical for logical, det in logical_to_detector.items()}
    return {'mode_mapping_ok': bool(ok), 'issues': issues, 'logical_to_detector': {str(k): int(v) for k, v in logical_to_detector.items()}, 'detector_to_logical': {str(k): int(v) for k, v in detector_to_logical.items()}, 'dominance': {str(k): float(v) for k, v in dominance.items()}}

def lambda_from_small_effect(p_signal: float, p_null: float, K: int, F: float) -> float:
    return math.sqrt(max(0.0, 2.0 * (p_signal - p_null))) / max(EPS, K * F)

def lambda_from_exp_model(p_signal: float, p_null: float, K: int, F: float) -> float:
    delta = min(max(0.0, p_signal - p_null), 0.499999999)
    return math.sqrt(max(0.0, -math.log(1.0 - 2.0 * delta))) / max(EPS, K * F)

def make_calibration_jobs() -> List[JobSpec]:
    return [JobSpec(f'mode_cal_input{i}', 'identity', input_mode=i, shots=SHOTS_CAL) for i in range(N_MODES)]

def make_hom_jobs() -> List[JobSpec]:
    return [JobSpec('route_only_HOM_A', 'hom', upper='route', lower='route', K=0, shots=SHOTS_MAIN), JobSpec('route_only_HOM_B', 'hom', upper='route', lower='route', K=0, shots=SHOTS_MAIN), JobSpec('zero_zero_HOM_A', 'hom', upper='zero', lower='zero', K=K_HISTORY, shots=SHOTS_MAIN), JobSpec('zero_zero_HOM_B', 'hom', upper='zero', lower='zero', K=K_HISTORY, shots=SHOTS_MAIN), JobSpec('same_plus_HOM', 'hom', upper='plus', lower='plus', K=K_HISTORY, shots=SHOTS_MAIN), JobSpec('same_minus_HOM', 'hom', upper='minus', lower='minus', K=K_HISTORY, shots=SHOTS_MAIN), JobSpec('signal_plus_minus_HOM_A', 'hom', upper='plus', lower='minus', K=K_HISTORY, shots=SHOTS_MAIN), JobSpec('signal_plus_minus_HOM_B', 'hom', upper='plus', lower='minus', K=K_HISTORY, shots=SHOTS_MAIN), JobSpec('reverse_minus_plus_HOM', 'hom', upper='minus', lower='plus', K=K_HISTORY, shots=SHOTS_MAIN)]

def analyze_final(all_results: Dict[str, Dict[str, Any]], mapping: Dict[str, Any]) -> Dict[str, Any]:
    route_names = ['route_only_HOM_A', 'route_only_HOM_B']
    null_names = ['zero_zero_HOM_A', 'zero_zero_HOM_B', 'same_plus_HOM', 'same_minus_HOM']
    signal_names = ['signal_plus_minus_HOM_A', 'signal_plus_minus_HOM_B']
    reverse_names = ['reverse_minus_plus_HOM']
    route_rows = [all_results[n]['summary'] for n in route_names]
    null_rows = [all_results[n]['summary'] for n in null_names]
    signal_rows = [all_results[n]['summary'] for n in signal_names]
    reverse_rows = [all_results[n]['summary'] for n in reverse_names]
    k_route, n_route = aggregate_coin(route_rows)
    k_null, n_null = aggregate_coin(null_rows)
    k_signal, n_signal = aggregate_coin(signal_rows)
    k_reverse, n_reverse = aggregate_coin(reverse_rows)
    p_route = k_route / n_route if n_route else float('nan')
    p_null = k_null / n_null if n_null else float('nan')
    p_signal = k_signal / n_signal if n_signal else float('nan')
    p_reverse = k_reverse / n_reverse if n_reverse else float('nan')
    null_upper95 = clopper_pearson_upper(k_null, n_null, 0.05)
    effective_cap = max(CONSERVATIVE_COIN_CAP, null_upper95)
    p_signal_vs_null_upper = binomial_tail_ge(n_signal, k_signal, effective_cap)
    req_signal_null = min_k_for_tail(n_signal, effective_cap, FIVE_SIGMA_ONE_SIDED_P)
    p_signal_vs_1pct = binomial_tail_ge(n_signal, k_signal, CONSERVATIVE_COIN_CAP)
    req_signal_1pct = min_k_for_tail(n_signal, CONSERVATIVE_COIN_CAP, FIVE_SIGMA_ONE_SIDED_P)
    z_signal_vs_null = two_proportion_z(k_signal, n_signal, k_null, n_null)
    z_reverse_vs_null = two_proportion_z(k_reverse, n_reverse, k_null, n_null)
    sigA = all_results['signal_plus_minus_HOM_A']['summary']
    sigB = all_results['signal_plus_minus_HOM_B']['summary']
    replica_z = two_proportion_z(sigA['hom_coin_count'], sigA['valid_two_photon_counts'], sigB['hom_coin_count'], sigB['valid_two_photon_counts'])
    Fd = F_delta()
    lambda_small = lambda_from_small_effect(p_signal, p_null, K_HISTORY, Fd)
    lambda_exp = lambda_from_exp_model(p_signal, p_null, K_HISTORY, Fd)
    lambda_upper = lambda_from_small_effect(p_signal, null_upper95, K_HISTORY, Fd)
    candidate_vs_measured_null = bool(mapping['mode_mapping_ok'] and n_signal >= MIN_VALID_COUNTS and (req_signal_null is not None) and (k_signal >= req_signal_null) and (p_signal_vs_null_upper <= FIVE_SIGMA_ONE_SIDED_P))
    candidate_vs_1pct = bool(mapping['mode_mapping_ok'] and n_signal >= MIN_VALID_COUNTS and (req_signal_1pct is not None) and (k_signal >= req_signal_1pct) and (p_signal_vs_1pct <= FIVE_SIGMA_ONE_SIDED_P))
    return {'kind': 'quandela_HOM_history_distinguishability_test', 'created_utc': now_utc(), 'platform': PLATFORM, 'layout': {'0': 'upper auxiliary/history rail', '1': 'upper photon path / HOM input A', '2': 'lower photon path / HOM input B', '3': 'lower auxiliary/history rail', 'input_state': HOM_INPUT_STATE, 'upper_history': '(0,1)', 'lower_history': '(2,3)', 'final_HOM': 'H(1,2)', 'non_adjacent_gates': False}, 'K_HISTORY': K_HISTORY, 'alpha': ALPHA, 'beta': BETA, 'area': AREA, 'mode_mapping': mapping, 'route_aggregate': {'job_names': route_names, 'coin_count': int(k_route), 'valid_counts': int(n_route), 'coin_fraction': p_route}, 'null_aggregate': {'job_names': null_names, 'coin_count': int(k_null), 'valid_counts': int(n_null), 'coin_fraction': p_null, 'upper95': null_upper95, 'effective_cap_for_5sigma': effective_cap}, 'signal_aggregate': {'job_names': signal_names, 'coin_count': int(k_signal), 'valid_counts': int(n_signal), 'coin_fraction': p_signal, 'excess_over_null': p_signal - p_null if math.isfinite(p_signal) and math.isfinite(p_null) else float('nan'), 'z_two_proportion_vs_null': z_signal_vs_null, 'p_value_vs_null_upper95_or_1pct': p_signal_vs_null_upper, 'required_coin_count_for_5sigma_vs_null_upper95_or_1pct': req_signal_null, 'p_value_vs_1pct': p_signal_vs_1pct, 'required_coin_count_for_5sigma_vs_1pct': req_signal_1pct}, 'reverse_aggregate': {'job_names': reverse_names, 'coin_count': int(k_reverse), 'valid_counts': int(n_reverse), 'coin_fraction': p_reverse, 'excess_over_null': p_reverse - p_null if math.isfinite(p_reverse) and math.isfinite(p_null) else float('nan'), 'z_two_proportion_vs_null': z_reverse_vs_null}, 'replica_check': {'signal_A_coin': int(sigA['hom_coin_count']), 'signal_A_valid': int(sigA['valid_two_photon_counts']), 'signal_B_coin': int(sigB['hom_coin_count']), 'signal_B_valid': int(sigB['valid_two_photon_counts']), 'two_proportion_z': replica_z}, 'hsgr_equation_fit': {'equation': 'P_coin(signal;K)=P_coin(null;K)+0.5*(1-exp[-lambda_H^2*(K*F_delta)^2])', 'small_effect': 'P_coin(signal;K)≈P_coin(null;K)+0.5*lambda_H^2*(K*F_delta)^2', 'F_delta': Fd, 'K': K_HISTORY, 'p_signal': p_signal, 'p_null': p_null, 'p_null_upper95': null_upper95, 'lambda_H_small_effect_using_measured_null': lambda_small, 'lambda_H_exp_model_using_measured_null': lambda_exp, 'lambda_H_small_effect_using_null_upper95': lambda_upper}, 'verdict': {'candidate_vs_1pct': candidate_vs_1pct, 'signal_vs_measured_null_candidate': candidate_vs_measured_null, 'interpretation': 'Primary claim is HOM coincidence excess over matched null. If signal_vs_measured_null_candidate is true, the plus/minus histories produce more HOM distinguishability than measured null controls.'}, 'all_summaries': {name: res['summary'] for name, res in all_results.items()}}

def serialize_counts(counts: Dict[Tuple[int, ...], int]) -> Dict[str, int]:
    return {state_str(state): int(c) for state, c in sorted(counts.items())}

def run_and_store(job: JobSpec, outdir: Path, detector_to_logical: Optional[Dict[int, int]], all_results: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    print(f'Running {job.name} kind={job.kind} upper={job.upper} lower={job.lower} K={job.K} shots={job.shots}')
    try:
        (outdir / 'perceval_circuits').mkdir(exist_ok=True)
        (outdir / 'perceval_circuits' / f'{job.name}.txt').write_text(str(build_perceval_circuit(job)), encoding='utf-8')
    except Exception:
        pass
    counts = run_quandela_job(job)
    if job.kind == 'identity':
        summary = summarize_identity_calibration(job, counts)
        corrected_counts = {}
        invalid_mapping = 0
    else:
        corrected_counts, invalid_mapping = counts_by_corrected_state(counts, detector_to_logical)
        summary = summarize_hom_job(job, corrected_counts, invalid_mapping)
    result = {'job_spec': asdict(job), 'raw_counts': counts, 'corrected_counts': corrected_counts, 'summary': summary}
    all_results[job.name] = result
    if SAVE_RAW_COUNTS:
        write_json(outdir / f'raw_counts_{job.name}.json', serialize_counts(counts))
    if job.kind == 'identity':
        print(json.dumps({'job': job.name, 'valid': summary['valid_counts'], 'invalid': summary['invalid_counts'], 'allowed_mode': summary['allowed_mode'], 'forbidden': summary['forbidden_count'], 'forbidden_fraction': summary['forbidden_fraction'], 'mode_counts': summary['mode_counts']}, indent=2))
    else:
        print(json.dumps({'job': job.name, 'valid_two_photon': summary['valid_two_photon_counts'], 'invalid_or_malformed': summary['invalid_or_malformed_counts'], 'hom_coin': summary['hom_coin_count'], 'hom_coin_fraction': summary['hom_coin_fraction'], 'aux_leak': summary['aux_leak_count'], 'aux_leak_fraction': summary['aux_leak_fraction'], 'bunch_mode1': summary['bunch_mode1_count'], 'bunch_mode2': summary['bunch_mode2_count'], 'qm_hom_coin_probability': summary['qm_hom_coin_probability'], 'top_counts': dict(sorted(summary['corrected_state_counts'].items(), key=lambda kv: kv[1], reverse=True)[:6])}, indent=2))
    return result

def main() -> None:
    outdir = Path(OUTDIR)
    outdir.mkdir(parents=True, exist_ok=True)
    route_job = JobSpec('preflight_route_HOM', 'hom', upper='route', lower='route', K=0, shots=1)
    qm_coin = qm_hom_coin_probability(route_job)
    prereg = {'created_utc': now_utc(), 'purpose': 'H-SGR Quandela HOM history-distinguishability test', 'platform': PLATFORM, 'shots_main': SHOTS_MAIN, 'shots_cal': SHOTS_CAL, 'K_HISTORY': K_HISTORY, 'alpha': ALPHA, 'beta': BETA, 'area': AREA, 'F_delta': F_delta(), 'input_state': HOM_INPUT_STATE, 'route_only_qm_hom_coin_probability': qm_coin, 'layout': {'0': 'upper auxiliary/history rail', '1': 'upper photon path / HOM input A', '2': 'lower photon path / HOM input B', '3': 'lower auxiliary/history rail', 'upper_history': '(0,1)', 'lower_history': '(2,3)', 'final_HOM': 'H(1,2)', 'non_adjacent_gates': False}, 'hsgr_equation': 'P_coin(signal;K)=P_coin(null;K)+0.5*(1-exp[-lambda_H^2*(K*F_delta)^2])', 'claim': 'HOM coincidence excess over matched null, not absolute coincidence count', 'jobs': [{'job': asdict(j), 'ops': [asdict(op) for op in circuit_ops(j)], 'qm_hom_coin_probability': qm_hom_coin_probability(j) if j.kind != 'identity' else None} for j in make_calibration_jobs() + make_hom_jobs()]}
    write_json(outdir / 'metadata_preregistration.json', prereg)
    print('=' * 80)
    print('H-SGR QUANDELA HOM HISTORY-DISTINGUISHABILITY TEST')
    print('=' * 80)
    print('Platform:', PLATFORM)
    print('K_HISTORY:', K_HISTORY)
    print('Shots main:', SHOTS_MAIN)
    print('Shots cal:', SHOTS_CAL)
    print('Alpha, beta:', ALPHA, BETA)
    print('Area:', AREA)
    print('F_delta:', F_delta())
    print('Input state:', HOM_INPUT_STATE)
    print('Route-only exact QM HOM coin probability:', qm_coin)
    print('Output:', outdir.resolve())
    print('=' * 80)
    all_results: Dict[str, Dict[str, Any]] = {}
    try:
        print('\n--- MODE CALIBRATION ---')
        cal_raw: Dict[str, Dict[str, Any]] = {}
        for job in make_calibration_jobs():
            res = run_and_store(job, outdir, None, all_results)
            cal_raw[job.name] = res['summary']
        mapping = infer_mapping(cal_raw)
        write_json(outdir / 'mode_mapping.json', mapping)
        detector_to_logical: Optional[Dict[int, int]] = None
        if mapping['mode_mapping_ok']:
            detector_to_logical = {int(k): int(v) for k, v in mapping['detector_to_logical'].items()}
        print('Mode mapping:')
        print(json.dumps(mapping, indent=2))
        print('\n--- HOM HISTORY JOBS ---')
        for job in make_hom_jobs():
            run_and_store(job, outdir, detector_to_logical, all_results)
        final = analyze_final(all_results, mapping)
        write_json(outdir / 'FINAL_HOM_history_distinguishability_verdict.json', final)
        write_csv(outdir / 'job_summaries.csv', [res['summary'] for res in all_results.values()])
        print()
        print('=' * 80)
        print('FINAL HOM HISTORY-DISTINGUISHABILITY VERDICT')
        print('=' * 80)
        compact = {'candidate_vs_1pct': final['verdict']['candidate_vs_1pct'], 'signal_vs_measured_null_candidate': final['verdict']['signal_vs_measured_null_candidate'], 'mode_mapping_ok': final['mode_mapping']['mode_mapping_ok'], 'route_aggregate': final['route_aggregate'], 'null_aggregate': final['null_aggregate'], 'signal_aggregate': final['signal_aggregate'], 'reverse_aggregate': final['reverse_aggregate'], 'replica_check': final['replica_check'], 'hsgr_equation_fit': final['hsgr_equation_fit']}
        print(json.dumps(compact, indent=2))
        print('=' * 80)
        print('Saved:', outdir / 'FINAL_HOM_history_distinguishability_verdict.json')
        print('Saved:', outdir / 'job_summaries.csv')
    except Exception as exc:
        err = {'error': repr(exc), 'time_utc': now_utc()}
        write_json(outdir / 'ERROR.json', err)
        print('ERROR:', repr(exc))
        raise
if __name__ == '__main__':
    main()
