from __future__ import annotations
OUTPUT_DIR = 'paper_run_one_click'
SEED = 2026
N_TRAIN = 250000
N_VALID = 50000
N_SYNTHETIC_EXTERNAL = 160
N_SYNTHETIC_SAME_DOMAIN_TEST = 50000
N_SYNTHETIC_SHIFTED_TEST = 50000
N_OBSERVABLES = 4
SHOTS_PER_CELL = 2048
N_BOOTSTRAP = 2000
TRAIN_LOGISTIC = True
TRAIN_HIST_GRADIENT_BOOSTING = True
FORCE_REGENERATE_SYNTHETIC = False
FORCE_RETRAIN_MODELS = False
FORCE_REBUILD_REAL_EXTERNAL = False
FORCE_RECOMPUTE_SYNTHETIC_SCORES = False
RUN_TUNA_HARDWARE = True
RUN_QUANDELA_HARDWARE = True
QUANTUM_INSPIRE_TOKEN = ""
TUNA_BACKEND_NAME = 'Tuna-9'
TUNA_JOB_TIMEOUT_SECONDS = None
TUNA_POLL_INTERVAL_SECONDS = 30
TUNA_MAX_EXAMPLES = 160
QUANDELA_TOKEN = ""
QUANDELA_PLATFORM = ''
QUANDELA_MAX_EXAMPLES = 160
QUANDELA_MAX_SHOTS_PER_CALL = 500000
USE_REAL_CSV = True
REAL_CSV_PATH = 'data'
REAL_CSV_MAX_EXAMPLES = 160
ALLOW_REAL_CSV_ANALYTIC_SANITY = False
DRY_RUN_HARDWARE = False
RESUME_HARDWARE = True
import json
import math
import os
import random
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    import joblib
except Exception as exc:
    print('Missing core dependencies. Install with:')
    print('  pip install numpy pandas scikit-learn joblib')
    raise
CELLS = ['AA', 'AB', 'BA', 'BB']
CELL_SIGN = {'AA': -1.0, 'AB': +1.0, 'BA': +1.0, 'BB': -1.0}
CELL_ROW = {'AA': 0, 'AB': 0, 'BA': 1, 'BB': 1}
CELL_COL = {'AA': 0, 'AB': 1, 'BA': 0, 'BB': 1}
FAMILY_NAMES = ['order', 'axis', 'holonomy', 'key']
AA_ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'
SCRIPT_DIR = Path(__file__).resolve().parent

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))

def safe_clip_prob(p: np.ndarray | float, lo: float=0.01, hi: float=0.99):
    return np.clip(p, lo, hi)

def set_global_seed(seed: int) -> np.random.Generator:
    random.seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)

def standardized_pauc01(y_true: np.ndarray, scores: np.ndarray) -> float:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    if len(np.unique(y_true)) < 2:
        return float('nan')
    try:
        return float(roc_auc_score(y_true, scores, max_fpr=0.1))
    except Exception:
        return float('nan')

def metric_dict(y_true: np.ndarray, scores: np.ndarray, peptide: Optional[Sequence[str]]=None) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores).astype(float)
    out: Dict[str, float] = {}
    if len(np.unique(y_true)) < 2:
        out.update({'auroc': float('nan'), 'auprc': float('nan'), 'pauc01': float('nan'), 'brier': float('nan')})
    else:
        out['auroc'] = float(roc_auc_score(y_true, scores))
        out['auprc'] = float(average_precision_score(y_true, scores))
        out['pauc01'] = standardized_pauc01(y_true, scores)
        out['brier'] = float(brier_score_loss(y_true, np.clip(scores, 1e-06, 1 - 1e-06))) if scores.min() >= 0 and scores.max() <= 1 else float('nan')
    if peptide is not None:
        df = pd.DataFrame({'y': y_true, 'score': scores, 'peptide': list(peptide)})
        vals = []
        for _, g in df.groupby('peptide'):
            if g['y'].nunique() == 2:
                vals.append(standardized_pauc01(g['y'].values, g['score'].values))
        out['macro_pauc01_by_peptide'] = float(np.nanmean(vals)) if vals else float('nan')
        out['n_peptides_scored'] = float(len(vals))
    return out

@dataclass
class SyntheticStoryData:
    counts_long: pd.DataFrame
    manifest: pd.DataFrame
    angles: np.ndarray

def latent_from_angles(angles: np.ndarray, n_obs: int=N_OBSERVABLES) -> Tuple[np.ndarray, np.ndarray]:
    a = np.asarray(angles, dtype=float)
    n = a.shape[0]
    if a.shape[1] < 4:
        pad = np.zeros((n, 4 - a.shape[1]))
        a = np.hstack([a, pad])
    k = np.zeros((n, n_obs), dtype=float)
    k[:, 0] = np.tanh(1.1 * np.sin(a[:, 0]) + 0.35 * np.cos(a[:, 1]))
    if n_obs > 1:
        k[:, 1] = np.tanh(0.95 * np.sin(a[:, 1] + 0.5 * a[:, 2]) - 0.25 * np.cos(a[:, 0]))
    if n_obs > 2:
        k[:, 2] = np.tanh(0.8 * np.sin(a[:, 2] - a[:, 3]) + 0.45 * np.sin(a[:, 0] + a[:, 1]))
    if n_obs > 3:
        k[:, 3] = np.tanh(0.75 * np.cos(a[:, 3]) - 0.55 * np.sin(a[:, 1] - a[:, 2]))
    for j in range(4, n_obs):
        k[:, j] = np.tanh(np.sin(a[:, j % a.shape[1]] + 0.17 * j) + 0.3 * np.cos(a[:, (j + 1) % a.shape[1]]))
    score = 1.25 * k[:, 0] - 0.9 * k[:, 1] + 0.75 * k[:, 2] - 0.55 * k[:, 3] if n_obs >= 4 else k.sum(axis=1)
    if n_obs >= 4:
        score += 1.05 * k[:, 0] * k[:, 2] - 0.85 * k[:, 1] * k[:, 3]
        score += 0.55 * np.sign(k[:, 2]) * np.abs(k[:, 0] - k[:, 3])
    return (k, score)

def make_angles(n: int, d: int=4, seed: int=SEED, shifted: bool=False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if shifted:
        raw = rng.normal(loc=0.35, scale=1.2, size=(n, d))
    else:
        raw = rng.normal(loc=0.0, scale=1.0, size=(n, d))
    lo = np.quantile(raw, 0.01, axis=0)
    hi = np.quantile(raw, 0.99, axis=0)
    x = (raw - lo) / (hi - lo + 1e-09)
    return np.clip(x, 0, 1) * math.pi

def target_p_from_angles(angles_row: np.ndarray, obs: int, cell: str, shifted: bool=False) -> float:
    ar = np.asarray(angles_row, dtype=float).reshape(1, -1)
    k, _score = latent_from_angles(ar, max(N_OBSERVABLES, obs + 1))
    kval = float(k[0, obs])
    a = ar[0]
    if len(a) < 4:
        a = np.pad(a, (0, 4 - len(a)))
    base = -0.55 + 0.18 * math.sin(a[0] + 0.31 * obs) + (0.08 if shifted else 0.0)
    row = (0.17 + 0.02 * obs) * (1 if CELL_ROW[cell] else -1) * math.cos(a[(obs + 1) % 4])
    col = (0.15 - 0.015 * obs) * (1 if CELL_COL[cell] else -1) * math.sin(a[(obs + 2) % 4])
    interaction = 0.62 * CELL_SIGN[cell] * kval
    branch = 0.035 * math.sin(a[3] + obs) * (1 if cell in ('AB', 'BB') else -1)
    return float(safe_clip_prob(sigmoid(base + row + col + interaction + branch), 0.015, 0.985))

def make_labels_from_angles(angles: np.ndarray, n_obs: int=N_OBSERVABLES) -> Tuple[np.ndarray, np.ndarray]:
    _k, score = latent_from_angles(angles, n_obs)
    thr = float(np.median(score))
    y = (score > thr).astype(int)
    return (y, score)

def generate_counts_from_angles(angles: np.ndarray, shots: int, seed: int, shifted: bool=False, source: str='synthetic', peptide_prefix: str='PEP') -> SyntheticStoryData:
    rng = np.random.default_rng(seed)
    n = angles.shape[0]
    y, latent_score = make_labels_from_angles(angles, N_OBSERVABLES)
    peptides = [f'{peptide_prefix}{i % max(1, min(20, max(4, n // 20))):02d}' for i in range(n)]
    manifest = pd.DataFrame({'sample_id': [f'S{i:06d}' for i in range(n)], 'label': y.astype(int), 'peptide': peptides, 'latent_score': latent_score, 'source': source})
    rows = []
    for i in range(n):
        for obs in range(N_OBSERVABLES):
            family = FAMILY_NAMES[obs] if obs < len(FAMILY_NAMES) else f'obs{obs}'
            for cell in CELLS:
                p = target_p_from_angles(angles[i], obs, cell, shifted=shifted)
                ones = int(rng.binomial(shots, p))
                rows.append({'sample_id': manifest.loc[i, 'sample_id'], 'label': int(y[i]), 'peptide': peptides[i], 'obs': obs, 'family': family, 'cell': cell, 'shots': int(shots), 'ones': int(ones), 'zeros': int(shots - ones), 'p_hat': float(ones / shots), 'p_target': float(p), 'source': source})
    return SyntheticStoryData(pd.DataFrame(rows), manifest, angles)

def generate_random_story_counts(n: int, shots: int, seed: int, shifted: bool=False, source: str='story_train') -> SyntheticStoryData:
    angles = make_angles(n, d=4, seed=seed, shifted=shifted)
    return generate_counts_from_angles(angles, shots=shots, seed=seed + 31, shifted=shifted, source=source)

def counts_long_to_wide(counts: pd.DataFrame, n_observables: int=N_OBSERVABLES) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray, List[str]]:
    req = {'sample_id', 'label', 'peptide', 'obs', 'cell', 'shots', 'ones'}
    missing = req - set(counts.columns)
    if missing:
        raise ValueError(f'counts CSV missing columns: {sorted(missing)}')
    df = counts.copy()
    df['p_hat'] = df['ones'].astype(float) / df['shots'].astype(float).clip(lower=1)
    meta = df[['sample_id', 'label', 'peptide']].drop_duplicates('sample_id').sort_values('sample_id')
    sample_ids = meta['sample_id'].tolist()
    y = meta['label'].astype(int).values
    peptides = meta['peptide'].astype(str).tolist()
    index = {sid: i for i, sid in enumerate(sample_ids)}
    wide = pd.DataFrame(index=sample_ids)
    for obs in range(n_observables):
        for cell in CELLS:
            col = f'p_o{obs}_{cell}'
            wide[col] = np.nan
    for r in df.itertuples(index=False):
        sid = getattr(r, 'sample_id')
        obs = int(getattr(r, 'obs'))
        cell = str(getattr(r, 'cell'))
        if obs < n_observables and cell in CELLS and (sid in index):
            wide.loc[sid, f'p_o{obs}_{cell}'] = float(getattr(r, 'p_hat'))
    wide = wide.sort_index().reset_index().rename(columns={'index': 'sample_id'})
    return (wide, y, np.asarray(peptides), sample_ids)

def _cell_matrix_for_obs(row: pd.Series, obs: int) -> np.ndarray:
    return np.array([[row[f'p_o{obs}_AA'], row[f'p_o{obs}_AB']], [row[f'p_o{obs}_BA'], row[f'p_o{obs}_BB']]], dtype=float)

def build_feature_frame(wide: pd.DataFrame, n_observables: int=N_OBSERVABLES) -> pd.DataFrame:
    rows = []
    for _, row in wide.iterrows():
        out: Dict[str, float | str] = {'sample_id': row['sample_id']}
        k_list = []
        for obs in range(n_observables):
            M = _cell_matrix_for_obs(row, obs)
            grand = float(np.nanmean(M))
            row_mean = np.nanmean(M, axis=1, keepdims=True)
            col_mean = np.nanmean(M, axis=0, keepdims=True)
            R = M - row_mean - col_mean + grand
            pAA, pAB, pBA, pBB = (float(M[0, 0]), float(M[0, 1]), float(M[1, 0]), float(M[1, 1]))
            K = 0.5 * (pAB + pBA - pAA - pBB)
            k_list.append(K)
            prefix = f'o{obs}'
            for name, val in zip(['AA', 'AB', 'BA', 'BB'], [pAA, pAB, pBA, pBB]):
                out[f'raw_{prefix}_{name}'] = val
                out[f'center_{prefix}_{name}'] = val - grand
            for name, val in zip(['AA', 'AB', 'BA', 'BB'], [R[0, 0], R[0, 1], R[1, 0], R[1, 1]]):
                out[f'anova_{prefix}_{name}'] = float(val)
            out[f'K_{prefix}'] = float(K)
            out[f'mean_{prefix}'] = grand
            out[f'row_delta_{prefix}'] = float(np.nanmean(M[1, :]) - np.nanmean(M[0, :]))
            out[f'col_delta_{prefix}'] = float(np.nanmean(M[:, 1]) - np.nanmean(M[:, 0]))
            out[f'diag_delta_{prefix}'] = float(0.5 * (pAA + pBB - pAB - pBA))
            out[f'ab_ba_skew_{prefix}'] = float(pAB - pBA)
            out[f'aa_bb_skew_{prefix}'] = float(pAA - pBB)
        k = np.asarray(k_list, dtype=float)
        for i in range(len(k)):
            for j in range(i + 1, len(k)):
                out[f'hsgr_Kprod_o{i}_o{j}'] = float(k[i] * k[j])
                out[f'hsgr_Kdiff_abs_o{i}_o{j}'] = float(abs(k[i] - k[j]))
        if len(k) >= 4:
            out['hsgr_order_axis_minus_key'] = float(k[0] + k[1] - k[3])
            out['hsgr_holonomy_signed_gap'] = float(np.sign(k[2]) * (k[0] - k[3]))
            out['hsgr_order_holonomy_product'] = float(k[0] * k[2])
            out['hsgr_axis_key_product'] = float(k[1] * k[3])
            out['hsgr_cross_history_score'] = float(1.25 * k[0] - 0.9 * k[1] + 0.75 * k[2] - 0.55 * k[3] + 1.05 * k[0] * k[2] - 0.85 * k[1] * k[3])
        rows.append(out)
    return pd.DataFrame(rows)

def columns_for_feature_set(features: pd.DataFrame, feature_set: str) -> List[str]:
    cols = list(features.columns)
    if feature_set == 'raw_probs':
        return [c for c in cols if c.startswith('raw_')]
    if feature_set == 'local_centered':
        return [c for c in cols if c.startswith('center_')]
    if feature_set == 'anova':
        return [c for c in cols if c.startswith('anova_')]
    if feature_set == 'k_only':
        return [c for c in cols if c.startswith('K_')]
    if feature_set == 'anova_k':
        return [c for c in cols if c.startswith('anova_') or c.startswith('K_')]
    if feature_set == 'hsgr':
        return [c for c in cols if c.startswith('anova_') or c.startswith('K_') or c.startswith('mean_') or c.startswith('row_delta_') or c.startswith('col_delta_') or c.startswith('diag_delta_') or c.startswith('ab_ba_skew_') or c.startswith('aa_bb_skew_') or c.startswith('hsgr_')]
    raise ValueError(f'Unknown feature set: {feature_set}')

def X_from_feature_set(features: pd.DataFrame, feature_set: str) -> Tuple[np.ndarray, List[str]]:
    cols = columns_for_feature_set(features, feature_set)
    if not cols:
        raise ValueError(f'No columns for feature set {feature_set}')
    return (features[cols].astype(float).values, cols)
FEATURE_SETS = ['hsgr', 'anova_k', 'anova', 'local_centered', 'k_only', 'raw_probs']

def make_model(kind: str):
    if kind == 'logistic':
        return Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler()), ('clf', LogisticRegression(max_iter=3000, C=1.0, solver='lbfgs'))])
    if kind == 'histgb':
        return Pipeline([('imputer', SimpleImputer(strategy='median')), ('clf', HistGradientBoostingClassifier(max_iter=220, learning_rate=0.04, max_leaf_nodes=15, l2_regularization=0.05, random_state=SEED))])
    raise ValueError(kind)

def fit_models(train_counts: pd.DataFrame, valid_counts: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    out_dir = ensure_dir(out_dir)
    model_dir = ensure_dir(out_dir / 'models')
    train_wide, y_train, _pep_train, _ = counts_long_to_wide(train_counts)
    valid_wide, y_valid, pep_valid, _ = counts_long_to_wide(valid_counts)
    train_feat = build_feature_frame(train_wide)
    valid_feat = build_feature_frame(valid_wide)
    kinds = []
    if TRAIN_LOGISTIC:
        kinds.append('logistic')
    if TRAIN_HIST_GRADIENT_BOOSTING:
        kinds.append('histgb')
    rows = []
    manifest = []
    for fs in FEATURE_SETS:
        X_train, cols = X_from_feature_set(train_feat, fs)
        X_valid = valid_feat[cols].astype(float).values
        for kind in kinds:
            name = f'{fs}_{kind}'
            model = make_model(kind)
            model.fit(X_train, y_train)
            scores = model.predict_proba(X_valid)[:, 1]
            m = metric_dict(y_valid, scores, pep_valid)
            m.update({'model': name, 'feature_set': fs, 'classifier': kind, 'n_features': len(cols)})
            rows.append(m)
            joblib.dump({'model': model, 'feature_set': fs, 'columns': cols, 'classifier': kind}, model_dir / f'{name}.joblib')
            manifest.append({'model': name, 'feature_set': fs, 'classifier': kind, 'path': str(model_dir / f'{name}.joblib'), 'n_features': len(cols)})
    pd.DataFrame(manifest).to_csv(model_dir / 'model_manifest.csv', index=False)
    metrics = pd.DataFrame(rows).sort_values(['pauc01', 'auroc'], ascending=False)
    metrics.to_csv(out_dir / 'synthetic_validation_metrics.csv', index=False)
    return metrics

def load_model_bundle(path: Path) -> Dict[str, Any]:
    return joblib.load(path)

def score_models_from_counts(counts: pd.DataFrame, models_dir: Path, out_dir: Path) -> pd.DataFrame:
    out_dir = ensure_dir(out_dir)
    wide, y, peptide, sample_ids = counts_long_to_wide(counts)
    feat = build_feature_frame(wide)
    manifest_path = models_dir / 'model_manifest.csv'
    if not manifest_path.exists():
        raise FileNotFoundError(f'Missing {manifest_path}')
    manifest = pd.read_csv(manifest_path)
    rows = []
    pred = pd.DataFrame({'sample_id': sample_ids, 'label': y, 'peptide': peptide})
    for r in manifest.itertuples(index=False):
        bundle = load_model_bundle(Path(r.path))
        cols = list(bundle['columns'])
        X = feat[cols].astype(float).values
        scores = bundle['model'].predict_proba(X)[:, 1]
        pred[str(r.model)] = scores
        m = metric_dict(y, scores, peptide)
        m.update({'model': str(r.model), 'feature_set': str(r.feature_set), 'classifier': str(r.classifier), 'n_features': int(r.n_features)})
        rows.append(m)
    pred.to_csv(out_dir / 'predictions.csv', index=False)
    metrics = pd.DataFrame(rows).sort_values(['pauc01', 'auroc'], ascending=False)
    metrics.to_csv(out_dir / 'metrics.csv', index=False)
    return metrics

def bootstrap_counts_all_models(counts: pd.DataFrame, models_dir: Path, out_dir: Path, n_boot: int, seed: int) -> pd.DataFrame:
    out_dir = ensure_dir(out_dir)
    rng = np.random.default_rng(seed)
    sample_ids = sorted(counts['sample_id'].unique())
    rows = []
    for b in range(n_boot):
        chosen = rng.choice(sample_ids, size=len(sample_ids), replace=True)
        parts = []
        for idx, sid in enumerate(chosen):
            g = counts[counts['sample_id'] == sid].copy()
            new_sid = f'{sid}__b{b}_{idx}'
            g['sample_id'] = new_sid
            p = g['ones'].values.astype(float) / np.maximum(g['shots'].values.astype(float), 1.0)
            shots = g['shots'].values.astype(int)
            g['ones'] = rng.binomial(shots, np.clip(p, 0, 1))
            g['zeros'] = shots - g['ones'].values
            g['p_hat'] = g['ones'].values / np.maximum(shots, 1)
            parts.append(g)
        boot_counts = pd.concat(parts, ignore_index=True)
        metrics = score_models_from_counts(boot_counts, models_dir, out_dir / '_tmp_boot_score')
        for r in metrics.itertuples(index=False):
            rows.append({'boot': b, 'model': r.model, 'auroc': r.auroc, 'auprc': r.auprc, 'pauc01': r.pauc01, 'macro_pauc01_by_peptide': getattr(r, 'macro_pauc01_by_peptide', np.nan)})
        if (b + 1) % max(1, n_boot // 10) == 0:
            print(f'  bootstrap {b + 1}/{n_boot}')
    boot = pd.DataFrame(rows)
    boot.to_csv(out_dir / 'bootstrap_samples.csv', index=False)
    summary_rows = []
    for model, g in boot.groupby('model'):
        for metric in ['auroc', 'auprc', 'pauc01', 'macro_pauc01_by_peptide']:
            vals = g[metric].dropna().values
            if len(vals):
                summary_rows.append({'model': model, 'metric': metric, 'mean': float(np.mean(vals)), 'ci025': float(np.quantile(vals, 0.025)), 'ci975': float(np.quantile(vals, 0.975))})
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(out_dir / 'bootstrap_summary.csv', index=False)
    return summary
AA_PROPS = {'A': (1.8, 0.0, 89.1), 'C': (2.5, 0.0, 121.2), 'D': (-3.5, -1.0, 133.1), 'E': (-3.5, -1.0, 147.1), 'F': (2.8, 0.0, 165.2), 'G': (-0.4, 0.0, 75.1), 'H': (-3.2, 0.2, 155.2), 'I': (4.5, 0.0, 131.2), 'K': (-3.9, 1.0, 146.2), 'L': (3.8, 0.0, 131.2), 'M': (1.9, 0.0, 149.2), 'N': (-3.5, 0.0, 132.1), 'P': (-1.6, 0.0, 115.1), 'Q': (-3.5, 0.0, 146.2), 'R': (-4.5, 1.0, 174.2), 'S': (-0.8, 0.0, 105.1), 'T': (-0.7, 0.0, 119.1), 'V': (4.2, 0.0, 117.1), 'W': (-0.9, 0.0, 204.2), 'Y': (-1.3, 0.0, 181.2)}

def seq_features(seq: str) -> List[float]:
    s = str(seq).upper()
    vals = [AA_PROPS.get(ch, (0.0, 0.0, 110.0)) for ch in s if ch in AA_ALPHABET]
    if not vals:
        vals = [(0.0, 0.0, 110.0)]
    arr = np.asarray(vals, dtype=float)
    length = len(vals)
    return [float(length), float(arr[:, 0].mean()), float(arr[:, 0].std()), float(arr[:, 1].mean()), float(arr[:, 2].mean())]

def find_col(df: pd.DataFrame, aliases: Sequence[str]) -> Optional[str]:
    low = {str(c).lower().strip(): c for c in df.columns}
    for a in aliases:
        aa = a.lower().strip()
        if aa in low:
            return low[aa]
    for a in aliases:
        aa = a.lower().strip()
        for lc, orig in low.items():
            if aa in lc:
                return orig
    return None

def resolve_user_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    p1 = SCRIPT_DIR / p
    if p1.exists():
        return p1
    return p

def read_csv_flexible(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path)
    except Exception:
        try:
            return pd.read_csv(path, sep='\t')
        except Exception:
            return pd.read_csv(path, sep=None, engine='python')

def normalize_label_series(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        vals = pd.to_numeric(s, errors='coerce')
        uniq = sorted([x for x in vals.dropna().unique().tolist()])
        if set(uniq).issubset({-1, 1}):
            return (vals > 0).astype(int)
        return (vals.astype(float) > 0).astype(int)
    st = s.astype(str).str.strip().str.lower()
    pos = {'1', 'true', 't', 'yes', 'y', 'pos', 'positive', 'binder', 'binding', 'bound', 'hit'}
    neg = {'0', 'false', 'f', 'no', 'n', 'neg', 'negative', 'nonbinder', 'non-binder', 'not_binding', 'unbound', 'decoy'}
    out = []
    for v in st:
        if v in pos:
            out.append(1)
        elif v in neg:
            out.append(0)
        else:
            try:
                out.append(1 if float(v) > 0 else 0)
            except Exception:
                out.append(np.nan)
    return pd.Series(out, index=s.index).astype('float')

def candidate_label_columns(df: pd.DataFrame) -> List[str]:
    aliases = ['label', 'labels', 'binder', 'binding', 'target', 'y', 'answer', 'solution', 'class', 'is_binder', 'is_binding', 'response']
    cols = []
    for c in df.columns:
        lc = str(c).lower()
        if any((a in lc for a in aliases)):
            cols.append(c)
    for c in df.columns:
        if c in cols:
            continue
        try:
            vals = pd.to_numeric(df[c], errors='coerce').dropna().unique()
            if len(vals) and len(vals) <= 3 and set(vals).issubset({0, 1, -1}):
                cols.append(c)
        except Exception:
            pass
    return cols

def find_label_col(df: pd.DataFrame) -> Optional[str]:
    cols = candidate_label_columns(df)
    return cols[0] if cols else None

def combine_tcr_columns(df: pd.DataFrame) -> Tuple[pd.Series, List[str]]:
    beta_aliases = ['cdr3_beta', 'cdr3b', 'trb_cdr3', 'trb', 'beta', 'junction_aa_beta', 'junction_beta', 'cdr3b_aa', 'cdr3_b_aa']
    alpha_aliases = ['cdr3_alpha', 'cdr3a', 'tra_cdr3', 'tra', 'alpha', 'junction_aa_alpha', 'junction_alpha', 'cdr3a_aa', 'cdr3_a_aa']
    generic_aliases = ['cdr3', 'junction_aa', 'tcr', 'tcr_sequence', 'sequence']
    beta = find_col(df, beta_aliases)
    alpha = find_col(df, alpha_aliases)
    if beta is not None and alpha is not None and (beta != alpha):
        return (df[alpha].astype(str) + '|' + df[beta].astype(str), [alpha, beta])
    if beta is not None:
        return (df[beta].astype(str), [beta])
    generic = find_col(df, generic_aliases)
    if generic is not None:
        return (df[generic].astype(str), [generic])
    if alpha is not None:
        return (df[alpha].astype(str), [alpha])
    raise ValueError('Could not find TCR/CDR3 column. Expected e.g. cdr3, CDR3_beta, TRB, junction_aa.')

def find_peptide_col(df: pd.DataFrame) -> str:
    col = find_col(df, ['peptide', 'epitope', 'antigen', 'peptide_seq', 'peptide_sequence', 'pHLA', 'p_hla'])
    if col is None:
        raise ValueError('Could not find peptide/epitope column. Expected e.g. peptide, epitope, antigen.')
    return col

def find_hla_col_optional(df: pd.DataFrame) -> Optional[str]:
    return find_col(df, ['hla', 'mhc', 'allele', 'hla_allele', 'mhc_allele'])

def merge_test_and_solutions(test: pd.DataFrame, sol: pd.DataFrame) -> pd.DataFrame:
    label_col = find_label_col(sol)
    if label_col is None:
        raise ValueError('solutions.csv found but no binary label column was detected.')
    sol = sol.copy()
    sol['__label__'] = normalize_label_series(sol[label_col])
    sol = sol.dropna(subset=['__label__'])
    common = [c for c in test.columns if c in sol.columns and c != label_col]
    id_like = [c for c in common if any((k in str(c).lower() for k in ['id', 'index', 'sample', 'pair', 'row']))]
    key_candidates = id_like or common
    for n_key in [1, 2, 3, 4]:
        if len(key_candidates) >= n_key:
            keys = key_candidates[:n_key]
            try:
                m = test.merge(sol[keys + ['__label__']].drop_duplicates(keys), on=keys, how='left')
                if m['__label__'].notna().sum() >= max(2, int(0.8 * len(test))):
                    m['label'] = m['__label__'].astype(int)
                    return m.drop(columns=['__label__'])
            except Exception:
                pass
    if len(sol) == len(test):
        m = test.copy().reset_index(drop=True)
        m['label'] = sol['__label__'].astype(int).values
        return m
    raise ValueError('Could not merge test.csv with solutions.csv. Put labels directly into one CSV, or ensure both files share an ID/sample column.')

def load_real_biomedical_dataframe(path: str | Path) -> Tuple[pd.DataFrame, str]:
    p = resolve_user_path(path)
    if not p.exists():
        raise FileNotFoundError(f'Real CSV path does not exist: {p}')
    if p.is_dir():
        csvs = sorted(p.glob('*.csv'))
        if not csvs:
            raise FileNotFoundError(f'No .csv files found in data directory: {p}')
        by_name = {c.name.lower(): c for c in csvs}
        if 'test.csv' in by_name and 'solutions.csv' in by_name:
            test = read_csv_flexible(by_name['test.csv'])
            sol = read_csv_flexible(by_name['solutions.csv'])
            merged = merge_test_and_solutions(test, sol)
            return (merged, f"{by_name['test.csv'].name}+{by_name['solutions.csv'].name}")
        errors = []
        for c in csvs:
            try:
                df = read_csv_flexible(c)
                if find_label_col(df) is not None:
                    _ = combine_tcr_columns(df)
                    _ = find_peptide_col(df)
                    return (df, c.name)
            except Exception as exc:
                errors.append(f'{c.name}: {exc}')
        raise ValueError('Could not auto-detect a labeled TCR/peptide CSV in directory. Tried:\n' + '\n'.join(errors))
    if p.suffix.lower() != '.csv':
        raise ValueError(f'REAL_CSV_PATH must be a .csv file or a directory containing CSV files. Got: {p}')
    return (read_csv_flexible(p), p.name)

def angles_from_real_csv(path: str, max_examples: int, seed: int) -> SyntheticStoryData:
    df, source_name = load_real_biomedical_dataframe(path)
    label_col = find_label_col(df)
    if label_col is None:
        raise ValueError('Real CSV must contain a binary label column, or data/test.csv + data/solutions.csv must be present.')
    labels = normalize_label_series(df[label_col])
    df = df.copy()
    df['__label__'] = labels
    df = df.dropna(subset=['__label__']).copy()
    df['__label__'] = df['__label__'].astype(int)
    tcr_series, tcr_cols = combine_tcr_columns(df)
    pep_col = find_peptide_col(df)
    hla_col = find_hla_col_optional(df)
    df['__tcr__'] = tcr_series.astype(str)
    df['__peptide__'] = df[pep_col].astype(str)
    df['__hla__'] = df[hla_col].astype(str) if hla_col else ''
    df = df.dropna(subset=['__tcr__', '__peptide__']).copy()
    rng = np.random.default_rng(seed)
    df['__hash__'] = [abs(hash((str(t), str(p), str(h), int(y), seed))) for t, p, h, y in zip(df['__tcr__'], df['__peptide__'], df['__hla__'], df['__label__'])]
    df = df.sort_values('__hash__').reset_index(drop=True)
    if len(df) > max_examples:
        parts = []
        for (_pep, _lab), g in df.groupby(['__peptide__', '__label__'], sort=False):
            if len(parts) < max_examples:
                parts.append(g.head(1))
        base = pd.concat(parts, ignore_index=True) if parts else df.head(0)
        remaining = df.drop(index=base.index, errors='ignore')
        need = max_examples - len(base)
        if need > 0:
            base = pd.concat([base, remaining.head(need)], ignore_index=True)
        df = base.head(max_examples).reset_index(drop=True)
    feats = []
    for tcr, pep in zip(df['__tcr__'], df['__peptide__']):
        if '|' in str(tcr):
            chains = str(tcr).split('|')
            tf = np.mean([seq_features(ch) for ch in chains], axis=0).tolist()
        else:
            tf = seq_features(tcr)
        f = tf + seq_features(pep)
        feats.append(f)
    X = np.asarray(feats, dtype=float)
    W = np.array([[0.7, -0.2, 0.1, 0.4, 0.0, 0.5, -0.1, 0.3, 0.2, 0.1], [-0.3, 0.6, 0.4, -0.2, 0.1, 0.2, 0.4, -0.1, 0.3, 0.0], [0.2, 0.1, -0.5, 0.6, 0.2, -0.3, 0.2, 0.5, -0.1, 0.3], [0.1, 0.3, 0.2, -0.4, 0.6, 0.2, -0.3, 0.1, 0.4, -0.2]]).T
    Z = X @ W
    lo = np.quantile(Z, 0.01, axis=0)
    hi = np.quantile(Z, 0.99, axis=0)
    angles = np.clip((Z - lo) / (hi - lo + 1e-09), 0, 1) * math.pi
    manifest = pd.DataFrame({'sample_id': [f'R{i:06d}' for i in range(len(df))], 'label': df['__label__'].astype(int).values, 'peptide': df['__peptide__'].astype(str).values, 'tcr': df['__tcr__'].astype(str).values, 'hla': df['__hla__'].astype(str).values, 'source': f'real_csv:{source_name}'})
    empty_counts = pd.DataFrame(columns=['sample_id', 'label', 'peptide', 'obs', 'family', 'cell', 'shots', 'ones', 'zeros', 'p_hat', 'p_target', 'source'])
    return SyntheticStoryData(empty_counts, manifest, angles)

def build_qiskit_cell_circuit(p_target: float, angles_row: np.ndarray, obs: int, cell: str):
    from qiskit import QuantumCircuit
    theta = 2.0 * math.asin(math.sqrt(float(safe_clip_prob(p_target, 1e-06, 1 - 1e-06))))
    qc = QuantumCircuit(2, 2)
    qc.ry(float(theta), 0)
    qc.rz(float(angles_row[obs % len(angles_row)]), 0)
    qc.ry(float(0.13 * (obs + 1)), 1)
    if cell in ('AB', 'BA'):
        qc.cx(0, 1)
        qc.rz(float(0.07 * (obs + 1)), 1)
        qc.cx(0, 1)
    else:
        qc.rz(float(-0.05 * (obs + 1)), 1)
    qc.measure(0, 0)
    qc.measure(1, 1)
    return qc

def qiskit_counts_to_ones(counts: Dict[str, int]) -> Tuple[int, int]:
    total = int(sum(counts.values()))
    ones = 0
    for bitstr, c in counts.items():
        s = str(bitstr).replace(' ', '')
        if len(s) and s[-1] == '1':
            ones += int(c)
    return (ones, total)

def run_tuna_hardware(manifest: pd.DataFrame, angles: np.ndarray, out_csv: Path, raw_json: Path) -> Optional[pd.DataFrame]:
    if not RUN_TUNA_HARDWARE:
        print('[Tuna] RUN_TUNA_HARDWARE=False, skipping hardware submission.')
        return None
    if QUANTUM_INSPIRE_TOKEN:
        os.environ['QUANTUM_INSPIRE_TOKEN'] = QUANTUM_INSPIRE_TOKEN
        os.environ['QI_TOKEN'] = QUANTUM_INSPIRE_TOKEN
    try:
        from qiskit import transpile
        from qiskit_quantuminspire.qi_provider import QIProvider
    except Exception as exc:
        print('[Tuna] Missing or incompatible qiskit-quantuminspire.')
        print('[Tuna] Install in the SAME Python used by this script:')
        print('       python -m pip install --upgrade qiskit qiskit-quantuminspire')
        print('[Tuna] Import error:', repr(exc))
        return None
    provider = QIProvider()
    backends = list(provider.backends())
    names = []
    for b in backends:
        try:
            nm = b.name() if callable(getattr(b, 'name', None)) else getattr(b, 'name', str(b))
            names.append(str(nm))
        except Exception:
            names.append(str(b))
    print('[Tuna] Available backends:', names)
    backend = None
    target = TUNA_BACKEND_NAME.lower()
    for b, name in zip(backends, names):
        if target in name.lower() or name.lower() in target:
            backend = b
            break
    if backend is None:
        raise RuntimeError(f'Could not find backend matching {TUNA_BACKEND_NAME!r}. Available: {names}')
    print(f'[Tuna] Selected backend: {backend}')
    existing = pd.DataFrame()
    done = set()
    if RESUME_HARDWARE and out_csv.exists():
        existing = pd.read_csv(out_csv)
        for r in existing.itertuples(index=False):
            done.add((str(r.sample_id), int(r.obs), str(r.cell)))
        print(f'[Tuna] Resume: {len(done)} cells already done.')
    rows = [] if existing.empty else existing.to_dict('records')
    raw_records = []
    if raw_json.exists() and RESUME_HARDWARE:
        try:
            raw_records = json.loads(raw_json.read_text())
        except Exception:
            raw_records = []
    max_n = min(TUNA_MAX_EXAMPLES, len(manifest))
    for i in range(max_n):
        sid = str(manifest.loc[i, 'sample_id'])
        label = int(manifest.loc[i, 'label'])
        peptide = str(manifest.loc[i, 'peptide'])
        for obs in range(N_OBSERVABLES):
            family = FAMILY_NAMES[obs] if obs < len(FAMILY_NAMES) else f'obs{obs}'
            for cell in CELLS:
                key = (sid, obs, cell)
                if key in done:
                    continue
                p_target = target_p_from_angles(angles[i], obs, cell, shifted=True)
                qc = build_qiskit_cell_circuit(p_target, angles[i], obs, cell)
                if DRY_RUN_HARDWARE:
                    print(f'[Tuna dry-run] {sid} obs={obs} cell={cell} p_target={p_target:.4f}')
                    continue
                try:
                    tqc = transpile(qc, backend=backend)
                except Exception:
                    tqc = qc
                job = backend.run(tqc, shots=SHOTS_PER_CELL)
                print(f'[Tuna] Submitted {sid} obs={obs} cell={cell}; waiting with no timeout...')
                try:
                    result = job.result(timeout=TUNA_JOB_TIMEOUT_SECONDS)
                except TypeError:
                    while True:
                        try:
                            st = job.status()
                            print(f'[Tuna] waiting status={st} for {sid} obs={obs} cell={cell}')
                            name = getattr(st, 'name', str(st)).upper()
                            if any((x in name for x in ['DONE', 'CANCELLED', 'ERROR'])):
                                break
                        except Exception as poll_exc:
                            print(f'[Tuna] polling warning: {poll_exc!r}')
                        time.sleep(TUNA_POLL_INTERVAL_SECONDS)
                    result = job.result()
                counts = result.get_counts()
                ones, total = qiskit_counts_to_ones(counts)
                rows.append({'sample_id': sid, 'label': label, 'peptide': peptide, 'obs': obs, 'family': family, 'cell': cell, 'shots': int(total), 'ones': int(ones), 'zeros': int(total - ones), 'p_hat': float(ones / max(total, 1)), 'p_target': float(p_target), 'source': 'tuna_hardware'})
                raw_records.append({'sample_id': sid, 'obs': obs, 'cell': cell, 'counts': counts})
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                raw_json.write_text(json.dumps(raw_records, indent=2))
                print(f'[Tuna] {sid} obs={obs} cell={cell} ones={ones}/{total}')
    if DRY_RUN_HARDWARE:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    raw_json.write_text(json.dumps(raw_records, indent=2))
    return df

def run_quandela_hardware(manifest: pd.DataFrame, angles: np.ndarray, out_csv: Path, raw_json: Path) -> Optional[pd.DataFrame]:
    if not RUN_QUANDELA_HARDWARE:
        print('[Quandela] RUN_QUANDELA_HARDWARE=False, skipping hardware submission.')
        return None
    try:
        import perceval as pcvl
        from perceval import RemoteProcessor, RemoteConfig, BasicState
        from perceval.algorithm import Sampler
    except Exception as exc:
        print('[Quandela] Missing Perceval. Install in the SAME Python used by this script:')
        print('       python -m pip install --upgrade perceval-quandela')
        print(f'[Quandela] Import error: {exc}')
        return None
    token = ""
    if token:
        try:
            rc = RemoteConfig()
            rc.set_token(token)
            rc.set_url('https://api.cloud.quandela.com')
            rc.save()
            os.environ[RemoteConfig.get_token_env_var()] = token
            print('[Quandela] Token stored in Perceval RemoteConfig and current environment.')
        except Exception as exc:
            print(f'[Quandela] Could not persist token via RemoteConfig, will pass token directly: {exc}')
    else:
        print('[Quandela] No token string found in QUANDELA_TOKEN/env. RemoteProcessor may return 401.')
    try:
        processor = RemoteProcessor(QUANDELA_PLATFORM, token) if token else RemoteProcessor(QUANDELA_PLATFORM)
        try:
            print('[Quandela] Connected platform specs keys:', list(getattr(processor, 'specs', {}).keys()))
        except Exception:
            pass
    except Exception as exc:
        print(f'[Quandela] Could not create RemoteProcessor({QUANDELA_PLATFORM!r}): {exc}')
        print("[Quandela] If token is valid, try QUANDELA_PLATFORM='sim:slos' first to validate auth, then use a QPU enabled in your Cloud account, e.g. 'qpu:belenos' or the exact name shown on Cloud.")
        return None
    existing = pd.DataFrame()
    done = set()
    if RESUME_HARDWARE and out_csv.exists():
        existing = pd.read_csv(out_csv)
        for r in existing.itertuples(index=False):
            done.add((str(r.sample_id), int(r.obs), str(r.cell)))
        print(f'[Quandela] Resume: {len(done)} cells already done.')
    rows = [] if existing.empty else existing.to_dict('records')
    raw_records = []
    if raw_json.exists() and RESUME_HARDWARE:
        try:
            raw_records = json.loads(raw_json.read_text())
        except Exception:
            raw_records = []

    def make_photonic_processor(p_target: float):
        theta = 2.0 * math.asin(math.sqrt(float(safe_clip_prob(p_target, 1e-06, 1 - 1e-06))))
        c = pcvl.Circuit(2)
        BS = pcvl.BS
        try:
            c.add((0, 1), BS(theta=theta))
        except Exception:
            try:
                c.add((0, 1), BS.Rx(theta=theta))
            except Exception:
                c.add((0, 1), BS.H())
        return c
    max_n = min(QUANDELA_MAX_EXAMPLES, len(manifest))
    for i in range(max_n):
        sid = str(manifest.loc[i, 'sample_id'])
        label = int(manifest.loc[i, 'label'])
        peptide = str(manifest.loc[i, 'peptide'])
        for obs in range(N_OBSERVABLES):
            family = FAMILY_NAMES[obs] if obs < len(FAMILY_NAMES) else f'obs{obs}'
            for cell in CELLS:
                key = (sid, obs, cell)
                if key in done:
                    continue
                p_target = target_p_from_angles(angles[i], obs, cell, shifted=True)
                if DRY_RUN_HARDWARE:
                    print(f'[Quandela dry-run] {sid} obs={obs} cell={cell} p_target={p_target:.4f}')
                    continue
                try:
                    circuit = make_photonic_processor(p_target)
                    try:
                        processor.set_circuit(circuit)
                    except Exception:
                        processor.add(0, circuit)
                    try:
                        processor.with_input(pcvl.BasicState([1, 0]))
                    except Exception:
                        pass
                    sampler = Sampler(processor, max_shots_per_call=QUANDELA_MAX_SHOTS_PER_CALL)
                    res = sampler.sample_count(SHOTS_PER_CELL)
                    counts_obj = None
                    if isinstance(res, dict):
                        counts_obj = res.get('results') or res.get('counts') or res
                    else:
                        counts_obj = getattr(res, 'results', None) or getattr(res, 'counts', None)
                    if counts_obj is None:
                        raise RuntimeError(f'Unrecognized sample_count result: {type(res)}')
                    total = 0
                    ones = 0
                    raw_counts = {}
                    for state, ccount in dict(counts_obj).items():
                        ccount = int(ccount)
                        total += ccount
                        s = str(state)
                        raw_counts[s] = ccount
                        if '0,1' in s or '|0,1' in s or s.endswith('1>'):
                            ones += ccount
                    if total == 0:
                        raise RuntimeError('Quandela returned zero samples.')
                except Exception as exc:
                    print(f'[Quandela] Cell failed {sid} obs={obs} cell={cell}: {exc}')
                    traceback.print_exc()
                    continue
                rows.append({'sample_id': sid, 'label': label, 'peptide': peptide, 'obs': obs, 'family': family, 'cell': cell, 'shots': int(total), 'ones': int(ones), 'zeros': int(total - ones), 'p_hat': float(ones / max(total, 1)), 'p_target': float(p_target), 'source': 'quandela_hardware'})
                raw_records.append({'sample_id': sid, 'obs': obs, 'cell': cell, 'counts': raw_counts})
                pd.DataFrame(rows).to_csv(out_csv, index=False)
                raw_json.write_text(json.dumps(raw_records, indent=2))
                print(f'[Quandela] {sid} obs={obs} cell={cell} ones={ones}/{total}')
    if DRY_RUN_HARDWARE:
        return None
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    raw_json.write_text(json.dumps(raw_records, indent=2))
    return df

def write_markdown_report(out_dir: Path, sections: Dict[str, str]) -> None:
    lines = ['# HSGR-QK One-Click Run Report', '']
    for title, body in sections.items():
        lines.append(f'## {title}')
        lines.append('')
        lines.append(body.strip())
        lines.append('')
    (out_dir / 'RUN_REPORT.md').write_text('\n'.join(lines))

def df_preview(df: pd.DataFrame, n: int=12) -> str:
    if df is None or len(df) == 0:
        return 'No data.'
    return df.head(n).to_string(index=False)

def _load_counts_if_exists(path: Path) -> Optional[pd.DataFrame]:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None

def _load_metrics_if_exists(path: Path) -> Optional[pd.DataFrame]:
    if path.exists():
        try:
            return pd.read_csv(path)
        except Exception:
            return None
    return None

def _load_synthetic_story_data_from_dir(dir_path: Path, counts_name: str, manifest_name: str, angles_name: str) -> Optional[SyntheticStoryData]:
    c = dir_path / counts_name
    m = dir_path / manifest_name
    a = dir_path / angles_name
    if c.exists() and m.exists() and a.exists():
        return SyntheticStoryData(pd.read_csv(c), pd.read_csv(m), np.load(a))
    return None

def main() -> None:
    t0 = time.time()
    _rng = set_global_seed(SEED)
    out = ensure_dir(SCRIPT_DIR / OUTPUT_DIR if not Path(OUTPUT_DIR).is_absolute() else OUTPUT_DIR)
    print('=' * 80)
    print('HSGR-QK ONE-CLICK REAL EXPERIMENT RUN')
    print('Output:', out.resolve())
    print('=' * 80)
    config = {k: v for k, v in globals().items() if k.isupper() and isinstance(v, (str, int, float, bool))}
    (out / 'config.json').write_text(json.dumps(config, indent=2, default=str))
    train_dir = ensure_dir(out / 'synthetic_training')
    print('\n[1/7] H-SGR synthetic story training data / model cache...')
    train_data = _load_synthetic_story_data_from_dir(train_dir, 'train_counts.csv', 'train_manifest.csv', 'train_angles.npy')
    valid_data = _load_synthetic_story_data_from_dir(train_dir, 'valid_counts.csv', 'valid_manifest.csv', 'valid_angles.npy')
    if FORCE_REGENERATE_SYNTHETIC or train_data is None or valid_data is None:
        print('Generating synthetic H-SGR story train/valid data...')
        train_data = generate_random_story_counts(N_TRAIN, SHOTS_PER_CELL, SEED + 1, shifted=False, source='synthetic_train')
        valid_data = generate_random_story_counts(N_VALID, SHOTS_PER_CELL, SEED + 2, shifted=False, source='synthetic_valid')
        train_data.counts_long.to_csv(train_dir / 'train_counts.csv', index=False)
        valid_data.counts_long.to_csv(train_dir / 'valid_counts.csv', index=False)
        train_data.manifest.to_csv(train_dir / 'train_manifest.csv', index=False)
        valid_data.manifest.to_csv(train_dir / 'valid_manifest.csv', index=False)
        np.save(train_dir / 'train_angles.npy', train_data.angles)
        np.save(train_dir / 'valid_angles.npy', valid_data.angles)
    else:
        print('Reusing cached synthetic train/valid data.')
    print('\n[2/7] Training/reusing HSGR-QK and matched controls...')
    model_manifest = train_dir / 'models' / 'model_manifest.csv'
    val_metrics_path = train_dir / 'synthetic_validation_metrics.csv'
    if FORCE_RETRAIN_MODELS or not model_manifest.exists() or (not val_metrics_path.exists()):
        val_metrics = fit_models(train_data.counts_long, valid_data.counts_long, train_dir)
    else:
        print('Reusing cached trained models and validation metrics.')
        val_metrics = pd.read_csv(val_metrics_path)
    print(df_preview(val_metrics, 12))
    print('\n[3/7] Synthetic same-domain held-out test / cache...')
    same_dir = ensure_dir(out / 'synthetic_same_domain_test')
    same_data = _load_synthetic_story_data_from_dir(same_dir, 'counts.csv', 'manifest.csv', 'angles.npy')
    if FORCE_REGENERATE_SYNTHETIC or same_data is None:
        print('Generating same-domain synthetic held-out test...')
        same_data = generate_random_story_counts(N_SYNTHETIC_SAME_DOMAIN_TEST, SHOTS_PER_CELL, SEED + 3, shifted=False, source='synthetic_same_domain_test')
        same_data.counts_long.to_csv(same_dir / 'counts.csv', index=False)
        same_data.manifest.to_csv(same_dir / 'manifest.csv', index=False)
        np.save(same_dir / 'angles.npy', same_data.angles)
    else:
        print('Reusing cached same-domain synthetic test.')
    same_metrics_path = same_dir / 'scores' / 'metrics.csv'
    if FORCE_RECOMPUTE_SYNTHETIC_SCORES or not same_metrics_path.exists():
        same_metrics = score_models_from_counts(same_data.counts_long, train_dir / 'models', same_dir / 'scores')
    else:
        same_metrics = pd.read_csv(same_metrics_path)
    print(df_preview(same_metrics, 12))
    print('\n[4/7] Synthetic shifted external test / cache...')
    shift_dir = ensure_dir(out / 'synthetic_shifted_external_test')
    shifted_data = _load_synthetic_story_data_from_dir(shift_dir, 'counts.csv', 'manifest.csv', 'angles.npy')
    if FORCE_REGENERATE_SYNTHETIC or shifted_data is None:
        print('Generating shifted synthetic external test...')
        shifted_data = generate_random_story_counts(N_SYNTHETIC_SHIFTED_TEST, SHOTS_PER_CELL, SEED + 4, shifted=True, source='synthetic_shifted_external_test')
        shifted_data.counts_long.to_csv(shift_dir / 'counts.csv', index=False)
        shifted_data.manifest.to_csv(shift_dir / 'manifest.csv', index=False)
        np.save(shift_dir / 'angles.npy', shifted_data.angles)
    else:
        print('Reusing cached shifted synthetic test.')
    shifted_metrics_path = shift_dir / 'scores' / 'metrics.csv'
    if FORCE_RECOMPUTE_SYNTHETIC_SCORES or not shifted_metrics_path.exists():
        shifted_metrics = score_models_from_counts(shifted_data.counts_long, train_dir / 'models', shift_dir / 'scores')
    else:
        shifted_metrics = pd.read_csv(shifted_metrics_path)
    print(df_preview(shifted_metrics, 12))
    print('\n[5/7] Preparing REAL external hardware benchmark manifest...')
    ext_name = 'real_csv_external' if USE_REAL_CSV else 'synthetic_external_small'
    ext_dir = ensure_dir(out / ext_name)
    manifest_path = ext_dir / 'external_manifest.csv'
    angles_path = ext_dir / 'external_angles.npy'
    external_data: SyntheticStoryData
    if USE_REAL_CSV:
        if not FORCE_REBUILD_REAL_EXTERNAL and manifest_path.exists() and angles_path.exists():
            print('Reusing cached real external manifest and angles.')
            external_data = SyntheticStoryData(pd.DataFrame(), pd.read_csv(manifest_path), np.load(angles_path))
        else:
            print(f'Loading real CSV data from: {resolve_user_path(REAL_CSV_PATH)}')
            external_data = angles_from_real_csv(REAL_CSV_PATH, REAL_CSV_MAX_EXAMPLES, SEED + 5)
            external_data.manifest.to_csv(manifest_path, index=False)
            np.save(angles_path, external_data.angles)
        print(f'Real external examples: {len(external_data.manifest)}')
        print(f"Labels: {external_data.manifest['label'].value_counts(dropna=False).to_dict()}")
        print(f"Peptides: {external_data.manifest['peptide'].nunique()}")
        analytic_metrics = None
        if ALLOW_REAL_CSV_ANALYTIC_SANITY:
            print('ALLOW_REAL_CSV_ANALYTIC_SANITY=True: generating fake analytic counts for debugging only.')
            fake_counts_path = ext_dir / 'FAKE_real_csv_analytic_counts_debug_only.csv'
            if fake_counts_path.exists() and (not FORCE_REBUILD_REAL_EXTERNAL):
                fake_counts = pd.read_csv(fake_counts_path)
            else:
                tmp = generate_counts_from_angles(external_data.angles, SHOTS_PER_CELL, SEED + 6, shifted=True, source='FAKE_real_csv_debug_only')
                tmp.manifest['label'] = external_data.manifest['label'].values
                tmp.manifest['peptide'] = external_data.manifest['peptide'].values
                fake_counts = tmp.counts_long.copy()
                for sid, lab, pep in zip(tmp.manifest['sample_id'], external_data.manifest['label'], external_data.manifest['peptide']):
                    fake_counts.loc[fake_counts['sample_id'] == sid, 'label'] = int(lab)
                    fake_counts.loc[fake_counts['sample_id'] == sid, 'peptide'] = str(pep)
                fake_counts_path.parent.mkdir(parents=True, exist_ok=True)
                fake_counts.to_csv(fake_counts_path, index=False)
            analytic_metrics = score_models_from_counts(fake_counts, train_dir / 'models', ext_dir / 'FAKE_analytic_scores_debug_only')
            print(df_preview(analytic_metrics, 12))
        else:
            print('No fake real-CSV counts generated. Real external performance will be computed only from hardware counts.')
    else:
        print('USE_REAL_CSV=False: preparing synthetic external benchmark.')
        if not FORCE_REGENERATE_SYNTHETIC and manifest_path.exists() and angles_path.exists() and (ext_dir / 'analytic_counts.csv').exists():
            external_data = SyntheticStoryData(pd.read_csv(ext_dir / 'analytic_counts.csv'), pd.read_csv(manifest_path), np.load(angles_path))
        else:
            angles = make_angles(N_SYNTHETIC_EXTERNAL, d=4, seed=SEED + 5, shifted=True)
            external_data = generate_counts_from_angles(angles, SHOTS_PER_CELL, SEED + 6, shifted=True, source='prepared_synthetic_external')
            external_data.manifest.to_csv(manifest_path, index=False)
            external_data.counts_long.to_csv(ext_dir / 'analytic_counts.csv', index=False)
            np.save(angles_path, external_data.angles)
        analytic_metrics = score_models_from_counts(external_data.counts_long, train_dir / 'models', ext_dir / 'analytic_scores')
        print(df_preview(analytic_metrics, 12))
    print('\n[6/7] Tuna-9 hardware external test...')
    tuna_dir = ensure_dir(out / 'tuna_hardware')
    tuna_counts = run_tuna_hardware(external_data.manifest, external_data.angles, tuna_dir / 'tuna_counts.csv', tuna_dir / 'tuna_raw.json')
    if tuna_counts is None and (tuna_dir / 'tuna_counts.csv').exists():
        tuna_counts = pd.read_csv(tuna_dir / 'tuna_counts.csv')
    tuna_metrics = None
    tuna_boot = None
    if tuna_counts is not None and len(tuna_counts):
        tuna_metrics = score_models_from_counts(tuna_counts, train_dir / 'models', tuna_dir / 'scores')
        print(df_preview(tuna_metrics, 12))
        tuna_boot_path = tuna_dir / 'bootstrap' / 'bootstrap_summary.csv'
        if tuna_boot_path.exists() and (not FORCE_RECOMPUTE_SYNTHETIC_SCORES):
            tuna_boot = pd.read_csv(tuna_boot_path)
        else:
            tuna_boot = bootstrap_counts_all_models(tuna_counts, train_dir / 'models', tuna_dir / 'bootstrap', N_BOOTSTRAP, SEED + 7)
        print(df_preview(tuna_boot, 20))
    else:
        print('No Tuna hardware counts yet. This is not a performance result.')
    print('\n[7/7] Quandela hardware external test...')
    quandela_dir = ensure_dir(out / 'quandela_hardware')
    quandela_counts = run_quandela_hardware(external_data.manifest, external_data.angles, quandela_dir / 'quandela_counts.csv', quandela_dir / 'quandela_raw.json')
    if quandela_counts is None and (quandela_dir / 'quandela_counts.csv').exists():
        quandela_counts = pd.read_csv(quandela_dir / 'quandela_counts.csv')
    quandela_metrics = None
    quandela_boot = None
    if quandela_counts is not None and len(quandela_counts):
        quandela_metrics = score_models_from_counts(quandela_counts, train_dir / 'models', quandela_dir / 'scores')
        print(df_preview(quandela_metrics, 12))
        quandela_boot_path = quandela_dir / 'bootstrap' / 'bootstrap_summary.csv'
        if quandela_boot_path.exists() and (not FORCE_RECOMPUTE_SYNTHETIC_SCORES):
            quandela_boot = pd.read_csv(quandela_boot_path)
        else:
            quandela_boot = bootstrap_counts_all_models(quandela_counts, train_dir / 'models', quandela_dir / 'bootstrap', N_BOOTSTRAP, SEED + 8)
        print(df_preview(quandela_boot, 20))
    else:
        print('No Quandela hardware counts yet. This is not a performance result.')
    elapsed = time.time() - t0
    sections = {'Synthetic validation, training-only': df_preview(val_metrics, 20), 'Synthetic same-domain test, sanity only': df_preview(same_metrics, 20), 'Synthetic shifted test, sanity only': df_preview(shifted_metrics, 20), 'Real external manifest': df_preview(external_data.manifest, 20), 'Tuna hardware external result': df_preview(tuna_metrics, 20) if tuna_metrics is not None else 'No hardware result yet. Configure/login and rerun. Cached train/model will be reused.', 'Quandela hardware external result': df_preview(quandela_metrics, 20) if quandela_metrics is not None else 'No hardware result yet. Configure token/platform and rerun. Cached train/model will be reused.', 'Elapsed': f'{elapsed:.1f} seconds', 'Files': f'All outputs saved under `{out.resolve()}`.', 'Publication guard': 'Real CSV external performance is reported only from Tuna/Quandela hardware counts. Fake analytic real-CSV counts are disabled unless ALLOW_REAL_CSV_ANALYTIC_SANITY=True.'}
    write_markdown_report(out, sections)
    print('\nDONE')
    print(f"Report: {out / 'RUN_REPORT.md'}")
    print(f'Elapsed: {elapsed:.1f} sec')
if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('Interrupted by user.')
        raise
    except Exception as exc:
        print('\nFATAL ERROR')
        print(exc)
        traceback.print_exc()
        sys.exit(1)
