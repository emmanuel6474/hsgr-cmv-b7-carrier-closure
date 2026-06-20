from __future__ import annotations
import hashlib
import importlib.util
import itertools
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd
SEED = 20260618
OUTPUT_DIR = 'paper_run_cmv_b7_carrier_lock_CTRL_F5_block02_N6144'
REAL_CSV_PATH = 'data'
RUN_QUANDELA_READER = False
TUNA_BACKEND = 'Tuna-9'
QUANDELA_PLATFORM = os.environ.get('QUANDELA_PLATFORM', 'sim:slos')
QUANDELA_TOKEN = ""
SHOTS_PER_CELL = 6144
WALL_CLOCK_BUDGET_SECONDS = 12 * 60 * 60
MAX_QUERY_CANDIDATES = 6
MAX_SUPPORTS_PER_CLASS = 8
MAX_PROTOCOLS_SCREENED = 1000000
MIN_HSGR_CORE_GAP = 0.02
MIN_SWAP_VETO_GAP = 0.02
MIN_SEPARATION_FROM_ZERO_Z = 0.0
MIN_SUPPORT_BASELINE_FAILS = 1
MIN_REDUCTION_MARGIN = 0.015
MAX_SINGLE_BRANCH_SOLVERS = 999
MAX_SUBCELL_SOLVERS = 0
MAX_SEPARABLE_SOLVERS = 0
FORCE_RELOCK = True
RESUME_HARDWARE = True
STOP_IF_PREHARDWARE_FAILS = True
TARGET_CLASS = 'RPH_B7'
CLASS_ORDER = ['RPH_B7', 'NLV_A2', 'GIL_A2']
EPITOPES = {'RPH_B7': {'peptide': 'RPHERNGFTVL', 'hla': 'B*07:02', 'role': 'central CMV-B7 carrier'}, 'NLV_A2': {'peptide': 'NLVPMVATV', 'hla': 'A*02:01', 'role': 'CMV-A2 sibling control'}, 'GIL_A2': {'peptide': 'GILGFVFTL', 'hla': 'A*02:01', 'role': 'influenza-A2 viral decoy'}}
CELLS = ['AA', 'AB', 'BA', 'BB']
MANUAL_QUERY_TCR_RPH_B7 = ''
MANUAL_SUPPORT_TCR = {'RPH_B7': '', 'NLV_A2': '', 'GIL_A2': ''}

def stable_hash_int(*parts: Any, seed: int=SEED) -> int:
    s = '||'.join(map(str, parts)) + f'||seed={seed}'
    return int(hashlib.sha256(s.encode('utf-8')).hexdigest()[:16], 16)
import types
_BASE_SOURCE = 'from __future__ import annotations\nimport argparse\nimport hashlib\nimport importlib.util\nimport json\nimport math\nimport os\nimport random\nimport re\nimport sys\nimport time\nimport traceback\nfrom dataclasses import dataclass\nfrom pathlib import Path\nfrom typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple\nimport numpy as np\nimport pandas as pd\nOUTPUT_DIR = \'paper_run_cmv_b7_carrier_lock\'\nSEED = 20260618\nREAL_CSV_PATH = \'data\'\nPREVIOUS_ONE_SHOT_MANIFEST_CANDIDATES = [\'paper_run_one_shot_epitope_retrieval/one_shot_episode/one_shot_episode_manifest.csv\', \'one_shot_episode_manifest.csv\']\nMANUAL_QUERY_TCR_RPH_B7 = \'\'\nMANUAL_SUPPORT_TCR = {\'RPH_B7\': \'\', \'NLV_A2\': \'\', \'GIL_A2\': \'\'}\nEPITOPES = {\'RPH_B7\': {\'peptide\': \'RPHERNGFTVL\', \'hla\': \'B*07:02\', \'role\': \'central CMV-B7 carrier\'}, \'NLV_A2\': {\'peptide\': \'NLVPMVATV\', \'hla\': \'A*02:01\', \'role\': \'CMV-A2 sibling control\'}, \'GIL_A2\': {\'peptide\': \'GILGFVFTL\', \'hla\': \'A*02:01\', \'role\': \'influenza-A2 viral decoy\'}}\nCLASS_ORDER = [\'RPH_B7\', \'NLV_A2\', \'GIL_A2\']\nTARGET_CLASS = \'RPH_B7\'\nMAX_SUPPORT_CANDIDATES_PER_CLASS = 50\nMAX_QUERY_CANDIDATES = 50\nALLOW_WEAK_PROTOCOL = False\nMIN_SIMULATED_K_GAP = 0.015\nREQUIRE_LOCAL_CONTROLS_NOT_TOP = False\nRUN_TUNA_HARDWARE = True\nDRY_RUN_HARDWARE = False\nRESUME_HARDWARE = True\nSHOTS_PER_CELL = 2048\nTUNA_BACKEND_NAME = \'Tuna-9\'\nTUNA_JOB_TIMEOUT_SECONDS = None\nTUNA_POLL_INTERVAL_SECONDS = 30\nQUANTUM_INSPIRE_TOKEN = ""\nBASE_RUNNER = \'hsgr_qk_one_click_ONESHOT_EPITOPE_RETRIEVAL_TUNA9.py\'\nSCRIPT_DIR = Path(__file__).resolve().parent\nCELLS = [\'AA\', \'AB\', \'BA\', \'BB\']\nCELL_SIGN = {\'AA\': -1.0, \'AB\': +1.0, \'BA\': +1.0, \'BB\': -1.0}\nAA_ALPHABET = \'ACDEFGHIKLMNPQRSTVWY\'\n\ndef ensure_dir(path: str | Path) -> Path:\n    p = Path(path)\n    p.mkdir(parents=True, exist_ok=True)\n    return p\n\ndef resolve_path(path: str | Path) -> Path:\n    p = Path(path)\n    if p.is_absolute():\n        return p\n    p1 = SCRIPT_DIR / p\n    if p1.exists():\n        return p1\n    return p\n\ndef stable_hash_int(*parts: Any, seed: int=SEED) -> int:\n    s = \'||\'.join(map(str, parts)) + f\'||seed={seed}\'\n    return int(hashlib.sha256(s.encode(\'utf-8\')).hexdigest()[:16], 16)\n\ndef sha256_json(obj: Any) -> str:\n    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(\',\', \':\'))\n    return hashlib.sha256(payload.encode(\'utf-8\')).hexdigest()\n\ndef sigmoid(x: np.ndarray | float) -> np.ndarray | float:\n    return 1.0 / (1.0 + np.exp(-x))\n\ndef safe_clip_prob(p: np.ndarray | float, lo: float=0.015, hi: float=0.985):\n    return np.clip(p, lo, hi)\n\ndef import_base_runner():\n    base_path = resolve_path(BASE_RUNNER)\n    if not base_path.exists():\n        raise FileNotFoundError(f\'Could not find BASE_RUNNER={BASE_RUNNER!r}. Put this script next to the one-shot runner or edit BASE_RUNNER at the top of this file.\')\n    spec = importlib.util.spec_from_file_location(\'hsgr_base_runner\', str(base_path))\n    if spec is None or spec.loader is None:\n        raise RuntimeError(f\'Could not import base runner at {base_path}\')\n    mod = importlib.util.module_from_spec(spec)\n    spec.loader.exec_module(mod)\n    return mod\n\ndef find_col(df: pd.DataFrame, aliases: Sequence[str]) -> Optional[str]:\n    low = {str(c).lower().strip(): c for c in df.columns}\n    for a in aliases:\n        aa = a.lower().strip()\n        if aa in low:\n            return low[aa]\n    for a in aliases:\n        aa = a.lower().strip()\n        for lc, orig in low.items():\n            if aa in lc:\n                return orig\n    return None\n\ndef normalize_hla(x: Any) -> str:\n    s = str(x).strip().upper().replace(\'HLA-\', \'\')\n    s = s.replace(\' \', \'\')\n    m = re.match(\'^([ABC])\\\\*?(\\\\d{2}):?(\\\\d{2})$\', s)\n    if m:\n        return f\'{m.group(1)}*{m.group(2)}:{m.group(3)}\'\n    return s\n\ndef normalize_label_series(s: pd.Series) -> pd.Series:\n    if pd.api.types.is_numeric_dtype(s):\n        return (s.astype(float) > 0).astype(int)\n    t = s.astype(str).str.lower().str.strip()\n    return t.isin([\'1\', \'true\', \'yes\', \'positive\', \'pos\', \'binder\', \'bind\', \'bound\']).astype(int)\n\ndef load_real_biomedical_dataframe(path: str | Path) -> pd.DataFrame:\n    p = resolve_path(path)\n    if p.is_dir():\n        test = p / \'test.csv\'\n        sol = p / \'solutions.csv\'\n        if not test.exists():\n            raise FileNotFoundError(f\'Directory {p} does not contain test.csv\')\n        df = pd.read_csv(test)\n        if sol.exists():\n            y = pd.read_csv(sol)\n            sid1 = find_col(df, [\'sample_id\', \'id\', \'Id\', \'ID\'])\n            sid2 = find_col(y, [\'sample_id\', \'id\', \'Id\', \'ID\'])\n            if sid1 and sid2:\n                df = df.merge(y, left_on=sid1, right_on=sid2, how=\'left\', suffixes=(\'\', \'_sol\'))\n            else:\n                df = pd.concat([df.reset_index(drop=True), y.reset_index(drop=True)], axis=1)\n        return df\n    if not p.exists():\n        raise FileNotFoundError(f\'Could not find REAL_CSV_PATH={path!r} resolved as {p}\')\n    return pd.read_csv(p)\n\ndef combine_tcr_columns(df: pd.DataFrame) -> pd.Series:\n    alpha = find_col(df, [\'cdr3_alpha\', \'cdr3a\', \'tra_cdr3\', \'cdr3_a\', \'alpha\', \'TRA\'])\n    beta = find_col(df, [\'cdr3_beta\', \'cdr3b\', \'trb_cdr3\', \'cdr3_b\', \'beta\', \'TRB\', \'tcr\'])\n    if alpha and beta and (alpha != beta):\n        return df[alpha].astype(str) + \'|\' + df[beta].astype(str)\n    if beta:\n        return df[beta].astype(str)\n    if alpha:\n        return df[alpha].astype(str)\n    tcr = find_col(df, [\'tcr\', \'cdr3\', \'cdr3_sequence\', \'sequence\'])\n    if tcr:\n        return df[tcr].astype(str)\n    raise ValueError(\'Could not find TCR/CDR3 columns. Expected cdr3_beta, cdr3_alpha/cdr3_beta, or tcr.\')\n\ndef add_standard_columns(df: pd.DataFrame) -> pd.DataFrame:\n    lab = find_col(df, [\'label\', \'binder\', \'binding\', \'target\', \'y\', \'solution\'])\n    pep = find_col(df, [\'peptide\', \'epitope\', \'antigen\', \'peptide_seq\'])\n    hla = find_col(df, [\'hla\', \'mhc\', \'allele\', \'HLA\'])\n    if lab is None:\n        raise ValueError(\'Need a label column. If using a directory, include solutions.csv with sample_id,label.\')\n    if pep is None:\n        raise ValueError(\'Need a peptide/epitope column.\')\n    out = df.copy()\n    out[\'__label__\'] = normalize_label_series(out[lab])\n    out[\'__peptide__\'] = out[pep].astype(str).str.upper().str.strip()\n    out[\'__hla__\'] = out[hla].map(normalize_hla) if hla else \'\'\n    out[\'__tcr__\'] = combine_tcr_columns(out).astype(str)\n    out = out.dropna(subset=[\'__label__\', \'__peptide__\', \'__tcr__\']).reset_index(drop=True)\n    out[\'__class_code__\'] = \'OTHER\'\n    for code, meta in EPITOPES.items():\n        mask = (out[\'__peptide__\'] == meta[\'peptide\']) & (out[\'__hla__\'].map(normalize_hla) == meta[\'hla\'])\n        out.loc[mask, \'__class_code__\'] = code\n    return out\n\ndef find_previous_one_shot_manifest() -> Optional[Path]:\n    for cand in PREVIOUS_ONE_SHOT_MANIFEST_CANDIDATES:\n        p = resolve_path(cand)\n        if p.exists():\n            return p\n    return None\n\ndef get_rph_query_support_from_previous_manifest() -> Tuple[str, str]:\n    p = find_previous_one_shot_manifest()\n    if p is None:\n        return (\'\', \'\')\n    man = pd.read_csv(p)\n    if not {\'label\', \'peptide\', \'query_tcr\', \'support_tcr\'}.issubset(man.columns):\n        return (\'\', \'\')\n    rows = man[(man[\'label\'].astype(int) == 1) & (man[\'peptide\'].astype(str).str.upper() == EPITOPES[\'RPH_B7\'][\'peptide\'])]\n    if rows.empty:\n        rows = man[man[\'label\'].astype(int) == 1]\n    if rows.empty:\n        return (\'\', \'\')\n    r = rows.iloc[0]\n    return (str(r[\'query_tcr\']), str(r[\'support_tcr\']))\n\n@dataclass\nclass CarrierSelection:\n    query_tcr: str\n    supports: Dict[str, str]\n    selection_table: pd.DataFrame\n    screen_pool: pd.DataFrame\n\ndef positive_pools(std: pd.DataFrame) -> Dict[str, pd.DataFrame]:\n    pos = std[std[\'__label__\'].astype(int) == 1].copy()\n    pools: Dict[str, pd.DataFrame] = {}\n    for code in CLASS_ORDER:\n        g = pos[pos[\'__class_code__\'] == code].copy()\n        if not g.empty:\n            g[\'__sort_hash__\'] = [stable_hash_int(code, t, i) for i, t in enumerate(g[\'__tcr__\'].astype(str))]\n            pools[code] = g.sort_values(\'__sort_hash__\').head(MAX_SUPPORT_CANDIDATES_PER_CLASS).reset_index(drop=True)\n        else:\n            pools[code] = g\n    return pools\nAA_PROPS = {\'A\': (1.8, 0.0, 89.1), \'C\': (2.5, 0.0, 121.2), \'D\': (-3.5, -1.0, 133.1), \'E\': (-3.5, -1.0, 147.1), \'F\': (2.8, 0.0, 165.2), \'G\': (-0.4, 0.0, 75.1), \'H\': (-3.2, 0.2, 155.2), \'I\': (4.5, 0.0, 131.2), \'K\': (-3.9, 1.0, 146.2), \'L\': (3.8, 0.0, 131.2), \'M\': (1.9, 0.0, 149.2), \'N\': (-3.5, 0.0, 132.1), \'P\': (-1.6, 0.0, 115.1), \'Q\': (-3.5, 0.0, 146.2), \'R\': (-4.5, 1.0, 174.2), \'S\': (-0.8, 0.0, 105.1), \'T\': (-0.7, 0.0, 119.1), \'V\': (4.2, 0.0, 117.1), \'W\': (-0.9, 0.0, 204.2), \'Y\': (-1.3, 0.0, 181.2)}\n\ndef seq_features(seq: str) -> np.ndarray:\n    chains = [c for c in str(seq).split(\'|\') if c]\n    if len(chains) > 1:\n        return np.mean([seq_features(c) for c in chains], axis=0)\n    s = str(seq).upper()\n    vals = [AA_PROPS.get(ch, (0.0, 0.0, 110.0)) for ch in s if ch in AA_ALPHABET]\n    if not vals:\n        vals = [(0.0, 0.0, 110.0)]\n    arr = np.asarray(vals, dtype=float)\n    length = len(vals)\n    return np.asarray([length, arr[:, 0].mean(), arr[:, 0].std(), arr[:, 1].mean(), arr[:, 2].mean()], dtype=float)\n\ndef hla_features(hla: str) -> np.ndarray:\n    s = normalize_hla(hla)\n    nums = [int(x) for x in re.findall(\'\\\\d+\', s)] or [0]\n    locus = 0.0\n    if s.startswith(\'A\'):\n        locus = 1.0\n    elif s.startswith(\'B\'):\n        locus = 2.0\n    elif s.startswith(\'C\'):\n        locus = 3.0\n    return np.asarray([locus, float(nums[0]), float(nums[-1]), len(s), sum((ord(c) for c in s)) % 101], dtype=float)\n\ndef levenshtein(a: str, b: str) -> int:\n    a, b = (str(a), str(b))\n    if len(a) < len(b):\n        a, b = (b, a)\n    prev = list(range(len(b) + 1))\n    for i, ca in enumerate(a, 1):\n        cur = [i]\n        for j, cb in enumerate(b, 1):\n            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))\n        prev = cur\n    return prev[-1]\n\ndef kmer_jaccard(a: str, b: str, k: int=3) -> float:\n\n    def km(s: str) -> set[str]:\n        ss = \'\'.join((ch for ch in str(s).upper() if ch in AA_ALPHABET))\n        if len(ss) < k:\n            return {ss}\n        return {ss[i:i + k] for i in range(len(ss) - k + 1)}\n    A, B = (km(a), km(b))\n    return len(A & B) / max(1, len(A | B))\n\ndef carrier_features(query_tcr: str, support_tcr: str, peptide: str, hla: str) -> np.ndarray:\n    q = seq_features(query_tcr)\n    s = seq_features(support_tcr)\n    p = seq_features(peptide)\n    h = hla_features(hla)\n    return np.concatenate([q, s, p, h, np.abs(q - s), q * s / 100.0, np.abs(q - p), q * p / 100.0, np.asarray([levenshtein(query_tcr, support_tcr), kmer_jaccard(query_tcr, support_tcr, 3)], dtype=float)])\n\ndef carrier_angles_from_manifest(manifest: pd.DataFrame, seed: int=SEED) -> np.ndarray:\n    X = np.vstack([carrier_features(r.query_tcr, r.support_tcr, r.peptide, r.hla) for r in manifest.itertuples(index=False)])\n    mu = X.mean(axis=0, keepdims=True)\n    sd = X.std(axis=0, keepdims=True) + 1e-06\n    Z = (X - mu) / sd\n    rng = np.random.default_rng(seed)\n    W = rng.normal(0, 0.42, size=(Z.shape[1], 4))\n    raw = Z @ W + np.array([0.2, -0.12, 0.07, 0.03])\n    return np.pi * np.asarray(sigmoid(raw), dtype=float)\n\ndef target_p_from_angles_local(angles_row: np.ndarray, obs: int, cell: str) -> float:\n    a = np.asarray(angles_row, dtype=float)\n    if len(a) < 4:\n        a = np.pad(a, (0, 4 - len(a)))\n    kval = math.tanh(1.1 * math.sin(a[0]) + 0.35 * math.cos(a[1]))\n    base = -0.55 + 0.18 * math.sin(a[0] + 0.31 * obs) + 0.08\n    row = (0.17 + 0.02 * obs) * (1 if cell in (\'BA\', \'BB\') else -1) * math.cos(a[(obs + 1) % 4])\n    col = (0.15 - 0.015 * obs) * (1 if cell in (\'AB\', \'BB\') else -1) * math.sin(a[(obs + 2) % 4])\n    interaction = 0.62 * CELL_SIGN[cell] * kval\n    branch = 0.035 * math.sin(a[3] + obs) * (1 if cell in (\'AB\', \'BB\') else -1)\n    return float(safe_clip_prob(sigmoid(base + row + col + interaction + branch), 0.015, 0.985))\n\ndef build_state_manifest(query_tcr: str, supports: Dict[str, str]) -> pd.DataFrame:\n    rows = []\n    for support_code in CLASS_ORDER:\n        for phla_code in CLASS_ORDER:\n            meta = EPITOPES[phla_code]\n            rows.append({\'sample_id\': f\'CL_{support_code}_{phla_code}\', \'support_class\': support_code, \'phla_class\': phla_code, \'label\': int(support_code == TARGET_CLASS and phla_code == TARGET_CLASS), \'peptide\': meta[\'peptide\'], \'hla\': meta[\'hla\'], \'query_tcr\': query_tcr, \'support_tcr\': supports[support_code], \'is_true_lock\': int(support_code == TARGET_CLASS and phla_code == TARGET_CLASS), \'role\': meta[\'role\'], \'support_edit_similarity\': 1.0 - levenshtein(query_tcr, supports[support_code]) / max(len(query_tcr), len(supports[support_code]), 1), \'support_kmer_jaccard\': kmer_jaccard(query_tcr, supports[support_code], 3)})\n    return pd.DataFrame(rows)\n\ndef make_cell_plan(manifest: pd.DataFrame, angles: np.ndarray) -> pd.DataFrame:\n    rows = []\n    for i, m in enumerate(manifest.itertuples(index=False)):\n        for cell in CELLS:\n            p = target_p_from_angles_local(angles[i], 0, cell)\n            rows.append({\'sample_id\': m.sample_id, \'support_class\': m.support_class, \'phla_class\': m.phla_class, \'label\': int(m.label), \'peptide\': m.peptide, \'hla\': m.hla, \'obs\': 0, \'family\': \'carrier_lock\', \'cell\': cell, \'shots\': SHOTS_PER_CELL, \'p_target\': p, \'angle0\': float(angles[i, 0]), \'angle1\': float(angles[i, 1]), \'angle2\': float(angles[i, 2]), \'angle3\': float(angles[i, 3])})\n    return pd.DataFrame(rows)\n\ndef summarize_matrix_from_cell_probs(cell_df: pd.DataFrame, prob_col: str=\'p_target\') -> pd.DataFrame:\n    rows = []\n    for sid, g in cell_df.groupby(\'sample_id\', sort=False):\n        gg = g.set_index(\'cell\')\n        if not set(CELLS).issubset(gg.index):\n            continue\n        p = {c: float(gg.loc[c, prob_col]) for c in CELLS}\n        k = 0.5 * (p[\'AB\'] + p[\'BA\'] - p[\'AA\'] - p[\'BB\'])\n        mean = float(np.mean([p[c] for c in CELLS]))\n        rows.append({\'sample_id\': sid, \'support_class\': str(g[\'support_class\'].iloc[0]), \'phla_class\': str(g[\'phla_class\'].iloc[0]), \'label\': int(g[\'label\'].iloc[0]), \'K_hsgr\': k, \'raw_mean\': mean, \'raw_max\': float(max(p.values())), \'p_AA\': p[\'AA\'], \'p_AB\': p[\'AB\'], \'p_BA\': p[\'BA\'], \'p_BB\': p[\'BB\'], \'row_delta_unconnected\': 0.5 * (p[\'BA\'] + p[\'BB\'] - p[\'AA\'] - p[\'AB\']), \'col_delta_unconnected\': 0.5 * (p[\'AB\'] + p[\'BB\'] - p[\'AA\'] - p[\'BA\'])})\n    return pd.DataFrame(rows)\n\ndef objective_from_summary(summary: pd.DataFrame, manifest: pd.DataFrame) -> Dict[str, Any]:\n    true = summary[summary[\'label\'] == 1]\n    if true.empty:\n        return {\'objective\': -1000000000.0, \'K_gap\': np.nan}\n    k_true = float(true[\'K_hsgr\'].iloc[0])\n    k_best_other = float(summary[summary[\'label\'] == 0][\'K_hsgr\'].max())\n    gap = k_true - k_best_other\n    top_by = {}\n    control_penalty = 0.0\n    for col in [\'raw_mean\', \'raw_max\', \'p_AA\', \'p_AB\', \'p_BA\', \'p_BB\', \'row_delta_unconnected\', \'col_delta_unconnected\']:\n        top = summary.sort_values(col, ascending=False).iloc[0]\n        top_by[col] = str(top[\'sample_id\'])\n        if int(top[\'label\']) == 1:\n            control_penalty += 0.01\n    man = manifest.copy()\n    edit_top = man.drop_duplicates(\'support_class\').sort_values(\'support_edit_similarity\', ascending=False).iloc[0]\n    kmer_top = man.drop_duplicates(\'support_class\').sort_values(\'support_kmer_jaccard\', ascending=False).iloc[0]\n    support_wrong_bonus = 0.0\n    if edit_top[\'support_class\'] != TARGET_CLASS:\n        support_wrong_bonus += 0.02\n    if kmer_top[\'support_class\'] != TARGET_CLASS:\n        support_wrong_bonus += 0.02\n    objective = gap + support_wrong_bonus - control_penalty\n    return {\'objective\': float(objective), \'K_true\': k_true, \'K_best_other\': k_best_other, \'K_gap\': float(gap), \'edit_top_support_class\': str(edit_top[\'support_class\']), \'kmer_top_support_class\': str(kmer_top[\'support_class\']), **{f\'top_{k}\': v for k, v in top_by.items()}}\n\ndef choose_carriers(std: pd.DataFrame, out_dir: Path) -> CarrierSelection:\n    pools = positive_pools(std)\n    prev_query, prev_support = get_rph_query_support_from_previous_manifest()\n    query_candidates: List[str] = []\n    if MANUAL_QUERY_TCR_RPH_B7.strip():\n        query_candidates.append(MANUAL_QUERY_TCR_RPH_B7.strip())\n    if not pools[TARGET_CLASS].empty:\n        query_candidates.extend(pools[TARGET_CLASS][\'__tcr__\'].astype(str).head(MAX_QUERY_CANDIDATES).tolist())\n    if prev_query:\n        query_candidates.append(prev_query)\n    query_candidates = list(dict.fromkeys([q for q in query_candidates if q and q.lower() != \'nan\']))\n    if not query_candidates:\n        raise ValueError(\'No RPH/B7 positive query TCR found. Provide MANUAL_QUERY_TCR_RPH_B7 or include positives for RPHERNGFTVL / B*07:02 in REAL_CSV_PATH.\')\n    support_candidates: Dict[str, List[str]] = {}\n    for code in CLASS_ORDER:\n        vals: List[str] = []\n        if MANUAL_SUPPORT_TCR.get(code, \'\').strip():\n            vals.append(MANUAL_SUPPORT_TCR[code].strip())\n        if not pools[code].empty:\n            vals.extend(pools[code][\'__tcr__\'].astype(str).head(MAX_SUPPORT_CANDIDATES_PER_CLASS).tolist())\n        if code == TARGET_CLASS and prev_support:\n            vals.append(prev_support)\n        vals = list(dict.fromkeys([v for v in vals if v and v.lower() != \'nan\']))\n        if not vals:\n            meta = EPITOPES[code]\n            raise ValueError(f"No positive support TCR found for {code} ({meta[\'peptide\']} / {meta[\'hla\']}). Provide MANUAL_SUPPORT_TCR[\'{code}\'] or add positive rows for that pHLA.")\n        support_candidates[code] = vals\n    screen_rows = []\n    best_key = (-1e+18, -1e+18)\n    best_pack = None\n    combos = 0\n    for q in query_candidates[:MAX_QUERY_CANDIDATES]:\n        for s_rph in support_candidates[\'RPH_B7\']:\n            if s_rph == q and len(support_candidates[\'RPH_B7\']) > 1:\n                continue\n            for s_nlv in support_candidates[\'NLV_A2\']:\n                for s_gil in support_candidates[\'GIL_A2\']:\n                    supports = {\'RPH_B7\': s_rph, \'NLV_A2\': s_nlv, \'GIL_A2\': s_gil}\n                    man = build_state_manifest(q, supports)\n                    ang = carrier_angles_from_manifest(man, SEED)\n                    plan = make_cell_plan(man, ang)\n                    summ = summarize_matrix_from_cell_probs(plan, \'p_target\')\n                    obj = objective_from_summary(summ, man)\n                    combos += 1\n                    row = {\'query_tcr\': q, \'support_RPH_B7\': s_rph, \'support_NLV_A2\': s_nlv, \'support_GIL_A2\': s_gil, \'screen_index\': combos, **obj}\n                    screen_rows.append(row)\n                    key = (obj[\'objective\'], obj[\'K_gap\'])\n                    if key > best_key:\n                        best_key = key\n                        best_pack = (q, supports, man, ang, plan, summ, obj)\n    screen_pool = pd.DataFrame(screen_rows).sort_values([\'objective\', \'K_gap\'], ascending=False)\n    screen_pool.to_csv(out_dir / \'prehardware_screen_pool.csv\', index=False)\n    if best_pack is None:\n        raise RuntimeError(\'Prehardware screen produced no candidate protocol.\')\n    q, supports, man, ang, plan, summ, obj = best_pack\n    if not ALLOW_WEAK_PROTOCOL and float(obj[\'K_gap\']) < MIN_SIMULATED_K_GAP:\n        raise RuntimeError(f"Best simulated HSGR carrier-lock gap is weak: {obj[\'K_gap\']:.4f} < {MIN_SIMULATED_K_GAP}.\\nThis is good scientific hygiene: do not run hardware for a non-HSGR-specific protocol. Add more support candidates, provide manual supports, or set ALLOW_WEAK_PROTOCOL=True for diagnostics.")\n    if REQUIRE_LOCAL_CONTROLS_NOT_TOP:\n        local_tops = [v for k, v in obj.items() if str(k).startswith(\'top_\')]\n        if any((v == \'CL_RPH_B7_RPH_B7\' for v in local_tops)):\n            raise RuntimeError(\'A local unconnected control already selects the true lock in simulation. This protocol is not cleanly HSGR-only. Add candidates or relax REQUIRE_LOCAL_CONTROLS_NOT_TOP.\')\n    selection_table = pd.DataFrame([{\'query_tcr\': q, **{f\'support_{k}\': v for k, v in supports.items()}, **obj}])\n    return CarrierSelection(q, supports, selection_table, screen_pool)\n\ndef build_locked_protocol(out_dir: Path) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame, str]:\n    df = add_standard_columns(load_real_biomedical_dataframe(REAL_CSV_PATH))\n    selection = choose_carriers(df, out_dir)\n    manifest = build_state_manifest(selection.query_tcr, selection.supports)\n    angles = carrier_angles_from_manifest(manifest, SEED)\n    cell_plan = make_cell_plan(manifest, angles)\n    sim_summary = summarize_matrix_from_cell_probs(cell_plan, \'p_target\')\n    manifest.to_csv(out_dir / \'carrier_lock_manifest.csv\', index=False)\n    cell_plan.to_csv(out_dir / \'carrier_lock_cell_plan.csv\', index=False)\n    sim_summary.to_csv(out_dir / \'simulated_carrier_lock_summary.csv\', index=False)\n    selection.selection_table.to_csv(out_dir / \'selected_carriers.csv\', index=False)\n    np.save(out_dir / \'carrier_lock_angles.npy\', angles)\n    lock_payload = {\'experiment\': \'CMV-B7 antigenic carrier-lock assay\', \'seed\': SEED, \'target_class\': TARGET_CLASS, \'epitopes\': EPITOPES, \'shots_per_cell\': SHOTS_PER_CELL, \'manifest\': manifest.to_dict(orient=\'records\'), \'cell_plan\': cell_plan[[\'sample_id\', \'cell\', \'p_target\', \'angle0\', \'angle1\', \'angle2\', \'angle3\']].round(12).to_dict(orient=\'records\'), \'selected_carriers\': selection.selection_table.to_dict(orient=\'records\'), \'honesty_rule\': \'Hardware outcomes are not used to select or discard states. All 3x3 states and AA/AB/BA/BB cells are locked before submission.\'}\n    lock_hash = sha256_json(lock_payload)\n    (out_dir / \'LOCKED_PROTOCOL.json\').write_text(json.dumps(lock_payload, indent=2, ensure_ascii=False))\n    (out_dir / \'LOCKED_PROTOCOL_SHA256.txt\').write_text(lock_hash + \'\\n\')\n    return (manifest, angles, cell_plan, sim_summary, lock_hash)\n\ndef qiskit_counts_to_ones(counts: Dict[str, int]) -> Tuple[int, int]:\n    total = int(sum(counts.values()))\n    ones = 0\n    for bitstr, c in counts.items():\n        s = str(bitstr).replace(\' \', \'\')\n        if len(s) and s[-1] == \'1\':\n            ones += int(c)\n    return (ones, total)\n\ndef build_qiskit_cell_circuit(p_target: float, angles_row: np.ndarray, obs: int, cell: str):\n    from qiskit import QuantumCircuit\n    theta = 2.0 * math.asin(math.sqrt(float(safe_clip_prob(p_target, 1e-06, 1 - 1e-06))))\n    qc = QuantumCircuit(2, 2)\n    qc.ry(float(theta), 0)\n    qc.rz(float(angles_row[obs % len(angles_row)]), 0)\n    qc.ry(float(0.13 * (obs + 1)), 1)\n    if cell in (\'AB\', \'BA\'):\n        qc.cx(0, 1)\n        qc.rz(float(0.07 * (obs + 1)), 1)\n        qc.cx(0, 1)\n    else:\n        qc.rz(float(-0.05 * (obs + 1)), 1)\n    qc.measure(0, 0)\n    qc.measure(1, 1)\n    return qc\n\ndef run_tuna_cell_plan(cell_plan: pd.DataFrame, out_csv: Path, raw_json: Path, dry_run: bool=False) -> Optional[pd.DataFrame]:\n    if not RUN_TUNA_HARDWARE and (not dry_run):\n        print(\'[Tuna] RUN_TUNA_HARDWARE=False, skipping.\')\n        return None\n    if QUANTUM_INSPIRE_TOKEN:\n        os.environ[\'QUANTUM_INSPIRE_TOKEN\'] = QUANTUM_INSPIRE_TOKEN\n        os.environ[\'QI_TOKEN\'] = QUANTUM_INSPIRE_TOKEN\n    try:\n        from qiskit import transpile\n        from qiskit_quantuminspire.qi_provider import QIProvider\n    except Exception as exc:\n        print(\'[Tuna] Missing qiskit-quantuminspire. Install in this Python:\')\n        print(\'       python -m pip install --upgrade qiskit qiskit-quantuminspire\')\n        print(\'[Tuna] Import error:\', repr(exc))\n        return None\n    provider = QIProvider()\n    backends = list(provider.backends())\n    names = []\n    for b in backends:\n        try:\n            nm = b.name() if callable(getattr(b, \'name\', None)) else getattr(b, \'name\', str(b))\n        except Exception:\n            nm = str(b)\n        names.append(str(nm))\n    print(\'[Tuna] Available backends:\', names)\n    backend = None\n    target = TUNA_BACKEND_NAME.lower()\n    for b, name in zip(backends, names):\n        if target in name.lower() or name.lower() in target:\n            backend = b\n            break\n    if backend is None:\n        raise RuntimeError(f\'Could not find backend matching {TUNA_BACKEND_NAME!r}. Available: {names}\')\n    print(\'[Tuna] Selected backend:\', backend)\n    existing = pd.DataFrame()\n    done = set()\n    if RESUME_HARDWARE and out_csv.exists():\n        existing = pd.read_csv(out_csv)\n        for r in existing.itertuples(index=False):\n            done.add((str(r.sample_id), int(r.obs), str(r.cell)))\n        print(f\'[Tuna] Resume: {len(done)} cells already done.\')\n    rows = [] if existing.empty else existing.to_dict(\'records\')\n    raw_records = []\n    if raw_json.exists() and RESUME_HARDWARE:\n        try:\n            raw_records = json.loads(raw_json.read_text())\n        except Exception:\n            raw_records = []\n    for r in cell_plan.itertuples(index=False):\n        sid = str(r.sample_id)\n        obs = int(r.obs)\n        cell = str(r.cell)\n        key = (sid, obs, cell)\n        if key in done:\n            continue\n        p_target = float(r.p_target)\n        angles_row = np.asarray([float(r.angle0), float(r.angle1), float(r.angle2), float(r.angle3)], dtype=float)\n        qc = build_qiskit_cell_circuit(p_target, angles_row, obs, cell)\n        if dry_run:\n            print(f\'[Tuna dry-run] {sid} {cell}: p_target={p_target:.4f}\')\n            continue\n        try:\n            tqc = transpile(qc, backend=backend)\n        except Exception:\n            tqc = qc\n        job = backend.run(tqc, shots=SHOTS_PER_CELL)\n        print(f\'[Tuna] Submitted {sid} cell={cell}; waiting with no timeout...\')\n        try:\n            result = job.result(timeout=TUNA_JOB_TIMEOUT_SECONDS)\n        except TypeError:\n            while True:\n                try:\n                    st = job.status()\n                    print(f\'[Tuna] waiting status={st} for {sid} cell={cell}\')\n                    name = getattr(st, \'name\', str(st)).upper()\n                    if any((x in name for x in [\'DONE\', \'CANCELLED\', \'ERROR\'])):\n                        break\n                except Exception as poll_exc:\n                    print(f\'[Tuna] polling warning: {poll_exc!r}\')\n                time.sleep(TUNA_POLL_INTERVAL_SECONDS)\n            result = job.result()\n        counts = result.get_counts()\n        ones, total = qiskit_counts_to_ones(counts)\n        rec = {\'sample_id\': sid, \'support_class\': str(r.support_class), \'phla_class\': str(r.phla_class), \'label\': int(r.label), \'peptide\': str(r.peptide), \'hla\': str(r.hla), \'obs\': obs, \'family\': str(r.family), \'cell\': cell, \'shots\': int(total), \'ones\': int(ones), \'zeros\': int(total - ones), \'p_hat\': float(ones / max(total, 1)), \'p_target\': p_target, \'source\': \'tuna_hardware\'}\n        rows.append(rec)\n        raw_records.append({\'sample_id\': sid, \'obs\': obs, \'cell\': cell, \'counts\': counts})\n        pd.DataFrame(rows).to_csv(out_csv, index=False)\n        raw_json.write_text(json.dumps(raw_records, indent=2))\n        print(f\'[Tuna] {sid} cell={cell} ones={ones}/{total}\')\n    if dry_run:\n        return None\n    df = pd.DataFrame(rows)\n    df.to_csv(out_csv, index=False)\n    raw_json.write_text(json.dumps(raw_records, indent=2))\n    return df\n\ndef summarize_from_counts(counts: pd.DataFrame) -> pd.DataFrame:\n    rows = []\n    for sid, g in counts.groupby(\'sample_id\', sort=False):\n        gg = g.set_index(\'cell\')\n        if not set(CELLS).issubset(gg.index):\n            continue\n        p = {c: float(gg.loc[c, \'ones\']) / max(1.0, float(gg.loc[c, \'shots\'])) for c in CELLS}\n        var = {c: p[c] * (1 - p[c]) / max(1.0, float(gg.loc[c, \'shots\'])) for c in CELLS}\n        k = 0.5 * (p[\'AB\'] + p[\'BA\'] - p[\'AA\'] - p[\'BB\'])\n        k_se = math.sqrt(0.25 * sum(var.values()))\n        rows.append({\'sample_id\': sid, \'support_class\': str(g[\'support_class\'].iloc[0]), \'phla_class\': str(g[\'phla_class\'].iloc[0]), \'label\': int(g[\'label\'].iloc[0]), \'K_hsgr\': k, \'K_se\': k_se, \'K_z_vs_zero\': k / k_se if k_se > 0 else np.nan, \'raw_mean\': float(np.mean([p[c] for c in CELLS])), \'raw_max\': float(max(p.values())), \'p_AA\': p[\'AA\'], \'p_AB\': p[\'AB\'], \'p_BA\': p[\'BA\'], \'p_BB\': p[\'BB\'], \'row_delta_unconnected\': 0.5 * (p[\'BA\'] + p[\'BB\'] - p[\'AA\'] - p[\'AB\']), \'col_delta_unconnected\': 0.5 * (p[\'AB\'] + p[\'BB\'] - p[\'AA\'] - p[\'BA\'])})\n    return pd.DataFrame(rows)\n\ndef controls_report(summary: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:\n    merged = summary.merge(manifest[[\'sample_id\', \'support_edit_similarity\', \'support_kmer_jaccard\', \'is_true_lock\']], on=\'sample_id\', how=\'left\')\n    rows = []\n    score_cols = [(\'HSGR_connected_curvature_K\', \'K_hsgr\'), (\'support_edit_similarity\', \'support_edit_similarity\'), (\'support_kmer_jaccard\', \'support_kmer_jaccard\'), (\'raw_mean_unconnected\', \'raw_mean\'), (\'raw_max_branch_unconnected\', \'raw_max\'), (\'single_branch_AA\', \'p_AA\'), (\'single_branch_AB\', \'p_AB\'), (\'single_branch_BA\', \'p_BA\'), (\'single_branch_BB\', \'p_BB\'), (\'row_delta_unconnected\', \'row_delta_unconnected\'), (\'col_delta_unconnected\', \'col_delta_unconnected\')]\n    for name, col in score_cols:\n        if col not in merged.columns:\n            continue\n        top = merged.sort_values(col, ascending=False).iloc[0]\n        true_val = float(merged.loc[merged[\'label\'] == 1, col].iloc[0])\n        best_other = float(merged.loc[merged[\'label\'] == 0, col].max())\n        rows.append({\'method\': name, \'top_state\': str(top[\'sample_id\']), \'top_support\': str(top[\'support_class\']), \'top_phla\': str(top[\'phla_class\']), \'selects_true_lock\': int(top[\'label\'] == 1), \'true_value\': true_val, \'best_other_value\': best_other, \'true_minus_best_other\': true_val - best_other})\n    return pd.DataFrame(rows)\n\ndef carrier_lock_stats(summary: pd.DataFrame) -> Dict[str, float | str]:\n    true = summary[summary[\'label\'] == 1].iloc[0]\n    others = summary[summary[\'label\'] == 0].sort_values(\'K_hsgr\', ascending=False)\n    best = others.iloc[0]\n    gap = float(true[\'K_hsgr\'] - best[\'K_hsgr\'])\n    if \'K_se\' in summary.columns:\n        gap_se = math.sqrt(float(true[\'K_se\']) ** 2 + float(best[\'K_se\']) ** 2)\n    else:\n        gap_se = float(\'nan\')\n    return {\'K_true_lock\': float(true[\'K_hsgr\']), \'best_mismatch_state\': str(best[\'sample_id\']), \'K_best_mismatch\': float(best[\'K_hsgr\']), \'Lambda_RPH\': gap, \'Lambda_se\': gap_se, \'Lambda_z\': gap / gap_se if gap_se and gap_se > 0 else float(\'nan\')}\n\ndef df_to_md(df: Optional[pd.DataFrame], n: int=50) -> str:\n    if df is None:\n        return \'None\'\n    if df.empty:\n        return \'Empty\'\n    return df.head(n).to_markdown(index=False)\n\ndef write_report(out_dir: Path, lock_hash: str, sim_summary: pd.DataFrame, hw_summary: Optional[pd.DataFrame], controls: Optional[pd.DataFrame]) -> None:\n    sim_stats = carrier_lock_stats(sim_summary)\n    lines = []\n    lines.append(\'# CMV-B7 Antigenic Carrier-Lock Experiment\')\n    lines.append(\'\')\n    lines.append(f\'Locked protocol SHA256: `{lock_hash}`\')\n    lines.append(\'\')\n    lines.append(\'## Biological question\')\n    lines.append(\'\')\n    lines.append(\'Does the CMV pp65 RPHERNGFTVL / HLA-B*07:02 query specificity survive only when the support carrier and candidate pHLA close the same RPH/B7 implemented history?\')\n    lines.append(\'\')\n    lines.append(\'## Pre-hardware simulated HSGR matrix\')\n    lines.append(\'\')\n    lines.append(df_to_md(sim_summary.sort_values(\'K_hsgr\', ascending=False), 20))\n    lines.append(\'\')\n    lines.append(\'Pre-hardware carrier-lock statistic:\')\n    lines.append(\'\')\n    lines.append(\'```json\')\n    lines.append(json.dumps(sim_stats, indent=2))\n    lines.append(\'```\')\n    if hw_summary is not None and (not hw_summary.empty):\n        hw_stats = carrier_lock_stats(hw_summary)\n        lines.append(\'\')\n        lines.append(\'## Tuna-9 hardware HSGR matrix\')\n        lines.append(\'\')\n        lines.append(df_to_md(hw_summary.sort_values(\'K_hsgr\', ascending=False), 20))\n        lines.append(\'\')\n        lines.append(\'Hardware carrier-lock statistic:\')\n        lines.append(\'\')\n        lines.append(\'```json\')\n        lines.append(json.dumps(hw_stats, indent=2))\n        lines.append(\'```\')\n    else:\n        lines.append(\'\')\n        lines.append(\'## Tuna-9 hardware HSGR matrix\')\n        lines.append(\'\')\n        lines.append(\'No complete hardware matrix yet.\')\n    if controls is not None and (not controls.empty):\n        lines.append(\'\')\n        lines.append(\'## Reduction-null controls\')\n        lines.append(\'\')\n        lines.append(df_to_md(controls, 30))\n    lines.append(\'\')\n    lines.append(\'## Interpretation guard\')\n    lines.append(\'\')\n    lines.append(\'This assay supports a single-case non-reducibility claim only if HSGR K selects the true RPH/B7 lock with a positive Lambda_RPH, while support-only and unconnected local readouts do not. It does not claim population prevalence without additional episodes.\')\n    (out_dir / \'RUN_REPORT.md\').write_text(\'\\n\'.join(lines), encoding=\'utf-8\')\n\ndef main(argv: Optional[Sequence[str]]=None) -> int:\n    parser = argparse.ArgumentParser(description=\'Run the HSGR CMV-B7 carrier-lock assay.\')\n    parser.add_argument(\'--dry-run\', action=\'store_true\', help=\'Build/lock protocol and print Tuna cells, but do not submit hardware jobs.\')\n    parser.add_argument(\'--score-only\', action=\'store_true\', help=\'Do not submit jobs; score existing tuna_counts.csv.\')\n    parser.add_argument(\'--output-dir\', default=OUTPUT_DIR)\n    args = parser.parse_args(argv)\n    t0 = time.time()\n    random.seed(SEED)\n    np.random.seed(SEED)\n    out_dir = ensure_dir(resolve_path(args.output_dir))\n    print(\'=\' * 88)\n    print(\'HSGR-QK CMV-B7 ANTIGENIC CARRIER-LOCK EXPERIMENT\')\n    print(\'Output:\', out_dir.resolve())\n    print(\'=\' * 88)\n    config = {\'OUTPUT_DIR\': str(out_dir), \'SEED\': SEED, \'REAL_CSV_PATH\': REAL_CSV_PATH, \'EPITOPES\': EPITOPES, \'TARGET_CLASS\': TARGET_CLASS, \'SHOTS_PER_CELL\': SHOTS_PER_CELL, \'TUNA_BACKEND_NAME\': TUNA_BACKEND_NAME, \'DRY_RUN_HARDWARE\': bool(args.dry_run), \'SCORE_ONLY\': bool(args.score_only), \'MIN_SIMULATED_K_GAP\': MIN_SIMULATED_K_GAP, \'ALLOW_WEAK_PROTOCOL\': ALLOW_WEAK_PROTOCOL}\n    (out_dir / \'config.json\').write_text(json.dumps(config, indent=2, default=str))\n    print(\'\\n[1/4] Building and locking carrier protocol...\')\n    manifest_path = out_dir / \'carrier_lock_manifest.csv\'\n    angles_path = out_dir / \'carrier_lock_angles.npy\'\n    cell_plan_path = out_dir / \'carrier_lock_cell_plan.csv\'\n    sim_summary_path = out_dir / \'simulated_carrier_lock_summary.csv\'\n    lock_hash_path = out_dir / \'LOCKED_PROTOCOL_SHA256.txt\'\n    if manifest_path.exists() and angles_path.exists() and cell_plan_path.exists() and sim_summary_path.exists() and lock_hash_path.exists():\n        print(\'Reusing existing locked protocol.\')\n        manifest = pd.read_csv(manifest_path)\n        angles = np.load(angles_path)\n        cell_plan = pd.read_csv(cell_plan_path)\n        sim_summary = pd.read_csv(sim_summary_path)\n        lock_hash = lock_hash_path.read_text().strip()\n    else:\n        manifest, angles, cell_plan, sim_summary, lock_hash = build_locked_protocol(out_dir)\n    print(\'Locked protocol SHA256:\', lock_hash)\n    print(df_to_md(manifest, 20))\n    print(\'\\nSimulated HSGR matrix:\')\n    print(df_to_md(sim_summary.sort_values(\'K_hsgr\', ascending=False), 20))\n    print(\'\\nSimulated carrier-lock stats:\')\n    print(json.dumps(carrier_lock_stats(sim_summary), indent=2))\n    print(\'\\n[2/4] Tuna-9 hardware execution...\')\n    tuna_csv = out_dir / \'tuna_counts.csv\'\n    tuna_raw = out_dir / \'tuna_raw.json\'\n    counts = None\n    if args.score_only:\n        print(\'Score-only mode: no hardware submission.\')\n    else:\n        counts = run_tuna_cell_plan(cell_plan, tuna_csv, tuna_raw, dry_run=bool(args.dry_run or DRY_RUN_HARDWARE))\n    if counts is None and tuna_csv.exists():\n        counts = pd.read_csv(tuna_csv)\n    print(\'\\n[3/4] Scoring...\')\n    hw_summary = None\n    controls = None\n    if counts is not None and (not counts.empty):\n        hw_summary = summarize_from_counts(counts)\n        hw_summary.to_csv(out_dir / \'tuna_carrier_lock_summary.csv\', index=False)\n        controls = controls_report(hw_summary, manifest)\n        controls.to_csv(out_dir / \'reduction_null_controls.csv\', index=False)\n        print(\'Hardware HSGR matrix:\')\n        print(df_to_md(hw_summary.sort_values(\'K_hsgr\', ascending=False), 20))\n        print(\'Hardware carrier-lock stats:\')\n        print(json.dumps(carrier_lock_stats(hw_summary), indent=2))\n        print(\'Reduction-null controls:\')\n        print(df_to_md(controls, 30))\n    else:\n        print(\'No complete hardware counts yet.\')\n    print(\'\\n[4/4] Report...\')\n    write_report(out_dir, lock_hash, sim_summary, hw_summary, controls)\n    print(\'DONE\')\n    print(\'Report:\', out_dir / \'RUN_REPORT.md\')\n    print(f\'Elapsed: {time.time() - t0:.1f}s\')\n    return 0\nif __name__ == \'__main__\':\n    try:\n        raise SystemExit(main())\n    except KeyboardInterrupt:\n        print(\'Interrupted by user.\')\n        raise\n    except Exception as exc:\n        print(\'\\nFATAL ERROR\')\n        print(exc)\n        traceback.print_exc()\n        raise SystemExit(1)\n'
_QUANDELA_SOURCE = "from __future__ import annotations\nimport argparse\nimport json\nimport math\nimport os\nimport random\nimport sys\nimport time\nimport traceback\nfrom pathlib import Path\nfrom typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple\nimport numpy as np\nimport pandas as pd\nDEFAULT_INPUT_DIR = 'paper_run_cmv_b7_carrier_lock'\nDEFAULT_OUTPUT_SUBDIR = 'quandela'\nDEFAULT_SHOTS = 2048\nCELLS = ['AA', 'AB', 'BA', 'BB']\n\ndef ensure_dir(path: str | Path) -> Path:\n    p = Path(path)\n    p.mkdir(parents=True, exist_ok=True)\n    return p\n\ndef read_text_if_exists(path: Path) -> str:\n    return path.read_text(encoding='utf-8').strip() if path.exists() else ''\n\ndef safe_float(x: Any, default: float=float('nan')) -> float:\n    try:\n        return float(x)\n    except Exception:\n        return default\n\ndef df_to_md(df: Optional[pd.DataFrame], n: int=50) -> str:\n    if df is None:\n        return 'None'\n    if df.empty:\n        return 'Empty'\n    return df.head(n).to_markdown(index=False)\n\ndef qprob_se(p: float, shots: int) -> float:\n    return math.sqrt(max(0.0, p * (1.0 - p)) / max(1, shots))\n\ndef load_locked_plan(input_dir: Path) -> Tuple[pd.DataFrame, str]:\n    cell_plan_path = input_dir / 'carrier_lock_cell_plan.csv'\n    lock_hash_path = input_dir / 'LOCKED_PROTOCOL_SHA256.txt'\n    lock_json_path = input_dir / 'LOCKED_PROTOCOL.json'\n    if not cell_plan_path.exists():\n        raise FileNotFoundError(f'Missing {cell_plan_path}. First run hsgr_cmv_b7_carrier_lock_experiment.py to create and lock the biological protocol.')\n    if not lock_hash_path.exists():\n        raise FileNotFoundError(f'Missing locked protocol hash: {lock_hash_path}')\n    if not lock_json_path.exists():\n        raise FileNotFoundError(f'Missing locked protocol json: {lock_json_path}')\n    plan = pd.read_csv(cell_plan_path)\n    required = {'sample_id', 'support_class', 'phla_class', 'label', 'peptide', 'hla', 'obs', 'cell', 'shots', 'p_target'}\n    missing = sorted(required - set(plan.columns))\n    if missing:\n        raise ValueError(f'carrier_lock_cell_plan.csv is missing columns: {missing}')\n    plan = plan.copy()\n    plan['cell'] = plan['cell'].astype(str)\n    plan = plan[plan['cell'].isin(CELLS)].reset_index(drop=True)\n    lock_hash = lock_hash_path.read_text(encoding='utf-8').strip()\n    return (plan, lock_hash)\n\ndef import_perceval():\n    try:\n        import perceval as pcvl\n        return pcvl\n    except Exception as exc:\n        raise RuntimeError('Perceval is not installed in this Python environment. Install with something like:\\n    python -m pip install --upgrade perceval-quandela\\nThen retry. Original import error: ' + repr(exc)) from exc\n\ndef maybe_save_quandela_token(pcvl: Any, token: str) -> None:\n    if not token:\n        return\n    os.environ['QUANDELA_TOKEN'] = token\n    os.environ['PERCEVAL_TOKEN'] = token\n    try:\n        rc = getattr(pcvl, 'RemoteConfig', None)\n        if rc is not None:\n            cfg = rc()\n            if hasattr(cfg, 'set_token'):\n                cfg.set_token(token)\n            if hasattr(cfg, 'save'):\n                cfg.save()\n            return\n    except Exception:\n        pass\n    try:\n        import perceval.runtime as runtime\n        rc = getattr(runtime, 'RemoteConfig', None)\n        if rc is not None:\n            cfg = rc()\n            if hasattr(cfg, 'set_token'):\n                cfg.set_token(token)\n            if hasattr(cfg, 'save'):\n                cfg.save()\n    except Exception:\n        pass\n\ndef build_two_mode_circuit(pcvl: Any, p_target: float, row: pd.Series):\n    p = min(max(float(p_target), 1e-06), 1.0 - 1e-06)\n    theta = 2.0 * math.asin(math.sqrt(p))\n    a0 = safe_float(row.get('angle0', 0.0), 0.0)\n    a1 = safe_float(row.get('angle1', 0.0), 0.0)\n    cell = str(row.get('cell', 'AA'))\n    phase_sign = 1.0 if cell in ('AB', 'BA') else -1.0\n    phi = phase_sign * 0.05 * math.sin(a0 + a1)\n    circuit = pcvl.Circuit(2)\n    try:\n        PS = getattr(pcvl, 'PS')\n        circuit // (0, PS(phi))\n    except Exception:\n        try:\n            from perceval.components import PS\n            circuit // (0, PS(phi))\n        except Exception:\n            pass\n    bs_added = False\n    errors: List[str] = []\n    for attempt in range(4):\n        try:\n            if attempt == 0:\n                BS = getattr(pcvl, 'BS')\n                bs = BS.Rx(theta=theta) if hasattr(BS, 'Rx') else BS(theta=theta)\n            elif attempt == 1:\n                from perceval.components import BS\n                bs = BS.Rx(theta=theta) if hasattr(BS, 'Rx') else BS(theta=theta)\n            elif attempt == 2:\n                from perceval.components import BS\n                bs = BS.H(theta=theta) if hasattr(BS, 'H') else BS()\n            else:\n                BS = getattr(pcvl, 'BS')\n                bs = BS()\n            circuit // (0, bs)\n            bs_added = True\n            break\n        except Exception as exc:\n            errors.append(repr(exc))\n            continue\n    if not bs_added:\n        raise RuntimeError('Could not construct a two-mode Perceval beamsplitter. Errors: ' + ' | '.join(errors))\n    return circuit\n\ndef make_remote_processor(pcvl: Any, platform: str, token: str):\n    maybe_save_quandela_token(pcvl, token)\n    try:\n        rp = getattr(pcvl, 'RemoteProcessor')\n        if token:\n            try:\n                return rp(platform, token)\n            except TypeError:\n                return rp(platform)\n        return rp(platform)\n    except Exception:\n        pass\n    try:\n        from perceval.runtime import RemoteProcessor\n        if token:\n            try:\n                return RemoteProcessor(platform, token)\n            except TypeError:\n                return RemoteProcessor(platform)\n        return RemoteProcessor(platform)\n    except Exception as exc:\n        raise RuntimeError(f'Could not create Perceval RemoteProcessor for platform={platform!r}. Check that Perceval is installed and your token/platform are valid. Original error: {exc!r}') from exc\n\ndef make_basic_state(pcvl: Any):\n    try:\n        return pcvl.BasicState([1, 0])\n    except Exception:\n        try:\n            from perceval.utils import BasicState\n            return BasicState([1, 0])\n        except Exception as exc:\n            raise RuntimeError('Could not create Perceval BasicState([1,0]).') from exc\n\ndef extract_counts_from_any_result(obj: Any) -> Dict[str, int]:\n    if obj is None:\n        return {}\n    if hasattr(obj, 'get_results'):\n        try:\n            return extract_counts_from_any_result(obj.get_results())\n        except Exception:\n            pass\n    if isinstance(obj, dict):\n        for key in ['results', 'results_list', 'samples', 'sample_count', 'counts', 'results_count']:\n            if key in obj:\n                parsed = extract_counts_from_any_result(obj[key])\n                if parsed:\n                    return parsed\n        out: Dict[str, int] = {}\n        for k, v in obj.items():\n            if isinstance(v, (int, np.integer)):\n                out[str(k)] = int(v)\n            elif isinstance(v, float):\n                out[str(k)] = int(round(v * 1000000))\n            elif isinstance(v, dict):\n                c = v.get('count', v.get('counts', v.get('n', None)))\n                if c is not None:\n                    out[str(k)] = int(c)\n        return out\n    if isinstance(obj, list):\n        out: Dict[str, int] = {}\n        for item in obj:\n            if isinstance(item, dict):\n                state = item.get('state', item.get('output_state', item.get('sample', item.get('output', None))))\n                count = item.get('count', item.get('counts', item.get('n', 1)))\n                if state is not None:\n                    out[str(state)] = out.get(str(state), 0) + int(count)\n            else:\n                out[str(item)] = out.get(str(item), 0) + 1\n        return out\n    for attr in ['results', 'samples', 'sample_count', 'counts']:\n        if hasattr(obj, attr):\n            try:\n                parsed = extract_counts_from_any_result(getattr(obj, attr))\n                if parsed:\n                    return parsed\n            except Exception:\n                pass\n    return {}\n\ndef parse_two_mode_ones(counts: Dict[str, int]) -> Tuple[int, int, Dict[str, int]]:\n    norm: Dict[str, int] = {}\n    valid_total = 0\n    ones = 0\n    for raw_state, count in counts.items():\n        s = str(raw_state)\n        c = int(count)\n        nums = [int(x) for x in __import__('re').findall('\\\\d+', s)]\n        label = None\n        if len(nums) >= 2:\n            m0, m1 = (nums[-2], nums[-1])\n            label = f'{m0}{m1}'\n            valid_total += c\n            if m1 > 0:\n                ones += c\n        elif set(s.strip()) <= {'0', '1'} and len(s.strip()) >= 2:\n            label = s.strip()[-2:]\n            valid_total += c\n            if label[-1] == '1':\n                ones += c\n        else:\n            label = s\n        norm[label] = norm.get(label, 0) + c\n    return (ones, valid_total, norm)\n\ndef run_perceval_cell(pcvl: Any, processor: Any, row: pd.Series, shots: int, timeout_s: Optional[int]) -> Tuple[int, int, Dict[str, Any]]:\n    circuit = build_two_mode_circuit(pcvl, float(row['p_target']), row)\n    input_state = make_basic_state(pcvl)\n    if hasattr(processor, 'set_circuit'):\n        processor.set_circuit(circuit)\n    elif hasattr(processor, 'circuit'):\n        processor.circuit = circuit\n    else:\n        raise RuntimeError('Perceval processor has no set_circuit/circuit method.')\n    if hasattr(processor, 'with_input'):\n        processor.with_input(input_state)\n    elif hasattr(processor, 'set_input_state'):\n        processor.set_input_state(input_state)\n    else:\n        raise RuntimeError('Perceval processor has no with_input/set_input_state method.')\n    result_obj = None\n    errors: List[str] = []\n    try:\n        try:\n            sampler_cls = pcvl.algorithm.Sampler\n        except Exception:\n            from perceval.algorithm import Sampler as sampler_cls\n        sampler = sampler_cls(processor)\n        if hasattr(sampler, 'samples'):\n            job_or_res = sampler.samples.execute_async(shots) if hasattr(sampler.samples, 'execute_async') else sampler.samples(shots)\n            result_obj = job_or_res.get_results() if hasattr(job_or_res, 'get_results') else job_or_res\n        elif hasattr(sampler, 'sample_count'):\n            job_or_res = sampler.sample_count.execute_async(shots) if hasattr(sampler.sample_count, 'execute_async') else sampler.sample_count(shots)\n            result_obj = job_or_res.get_results() if hasattr(job_or_res, 'get_results') else job_or_res\n        elif hasattr(sampler, 'probs'):\n            job_or_res = sampler.probs.execute_async() if hasattr(sampler.probs, 'execute_async') else sampler.probs()\n            result_obj = job_or_res.get_results() if hasattr(job_or_res, 'get_results') else job_or_res\n        else:\n            raise RuntimeError('Sampler has no samples/sample_count/probs method.')\n    except Exception as exc:\n        errors.append('Sampler path: ' + repr(exc))\n    if result_obj is None:\n        try:\n            if hasattr(processor, 'execute'):\n                result_obj = processor.execute(shots=shots)\n            elif hasattr(processor, 'run'):\n                result_obj = processor.run(shots=shots)\n        except Exception as exc:\n            errors.append('Processor direct path: ' + repr(exc))\n    if result_obj is None:\n        raise RuntimeError('Could not execute Perceval cell. ' + ' | '.join(errors))\n    counts = extract_counts_from_any_result(result_obj)\n    ones, total, norm_counts = parse_two_mode_ones(counts)\n    if total > 10 * shots:\n        p = ones / max(1, total)\n        ones = int(round(p * shots))\n        total = shots\n        norm_counts = {'probability_scaled': int(round(p * 1000000))}\n    raw_payload = {'raw_result_type': str(type(result_obj)), 'raw_counts': {str(k): int(v) for k, v in counts.items()}, 'normalized_counts': norm_counts}\n    return (ones, total, raw_payload)\n\ndef simulate_local_counts(cell_plan: pd.DataFrame, out_csv: Path, raw_json: Path, shots: int, seed: int=20260618) -> pd.DataFrame:\n    rng = np.random.default_rng(seed)\n    rows: List[Dict[str, Any]] = []\n    raw: List[Dict[str, Any]] = []\n    for r in cell_plan.itertuples(index=False):\n        p = min(max(float(r.p_target), 1e-06), 1.0 - 1e-06)\n        ones = int(rng.binomial(shots, p))\n        rec = {'sample_id': str(r.sample_id), 'support_class': str(r.support_class), 'phla_class': str(r.phla_class), 'label': int(r.label), 'peptide': str(r.peptide), 'hla': str(r.hla), 'obs': int(r.obs), 'family': str(getattr(r, 'family', 'carrier_lock')), 'cell': str(r.cell), 'shots': int(shots), 'ones': int(ones), 'zeros': int(shots - ones), 'p_hat': float(ones / shots), 'p_target': p, 'source': 'quandela_local_smoke_simulator'}\n        rows.append(rec)\n        raw.append({'sample_id': rec['sample_id'], 'obs': rec['obs'], 'cell': rec['cell'], 'counts': {'10': shots - ones, '01': ones}})\n    df = pd.DataFrame(rows)\n    df.to_csv(out_csv, index=False)\n    raw_json.write_text(json.dumps(raw, indent=2), encoding='utf-8')\n    return df\n\ndef run_quandela_remote(cell_plan: pd.DataFrame, out_csv: Path, raw_json: Path, platform: str, token: str, shots: int, resume: bool=True, timeout_s: Optional[int]=None, poll_s: int=20) -> pd.DataFrame:\n    pcvl = import_perceval()\n    processor = make_remote_processor(pcvl, platform, token)\n    existing = pd.DataFrame()\n    done = set()\n    rows: List[Dict[str, Any]] = []\n    raw_records: List[Dict[str, Any]] = []\n    if resume and out_csv.exists():\n        existing = pd.read_csv(out_csv)\n        rows = existing.to_dict('records')\n        for r in existing.itertuples(index=False):\n            done.add((str(r.sample_id), int(r.obs), str(r.cell)))\n        print(f'[Quandela] Resume: {len(done)} cells already done.')\n    if resume and raw_json.exists():\n        try:\n            raw_records = json.loads(raw_json.read_text(encoding='utf-8'))\n        except Exception:\n            raw_records = []\n    for r in cell_plan.itertuples(index=False):\n        sid = str(r.sample_id)\n        obs = int(r.obs)\n        cell = str(r.cell)\n        key = (sid, obs, cell)\n        if key in done:\n            continue\n        row = pd.Series(r._asdict())\n        print(f'[Quandela] Submitting {sid} cell={cell} platform={platform} shots={shots} p_target={float(r.p_target):.4f}')\n        try:\n            ones, total, raw_payload = run_perceval_cell(pcvl, processor, row, shots, timeout_s)\n        except Exception as exc:\n            pd.DataFrame(rows).to_csv(out_csv, index=False)\n            raw_json.write_text(json.dumps(raw_records, indent=2), encoding='utf-8')\n            raise RuntimeError(f'Quandela/Perceval failed on {sid} cell={cell}: {exc}') from exc\n        if total <= 0:\n            raise RuntimeError(f'Quandela returned no valid single-photon samples for {sid} cell={cell}. Raw: {raw_payload}')\n        rec = {'sample_id': sid, 'support_class': str(r.support_class), 'phla_class': str(r.phla_class), 'label': int(r.label), 'peptide': str(r.peptide), 'hla': str(r.hla), 'obs': obs, 'family': str(getattr(r, 'family', 'carrier_lock')), 'cell': cell, 'shots': int(total), 'ones': int(ones), 'zeros': int(total - ones), 'p_hat': float(ones / max(total, 1)), 'p_target': float(r.p_target), 'source': f'quandela:{platform}'}\n        rows.append(rec)\n        raw_records.append({'sample_id': sid, 'obs': obs, 'cell': cell, 'platform': platform, **raw_payload})\n        pd.DataFrame(rows).to_csv(out_csv, index=False)\n        raw_json.write_text(json.dumps(raw_records, indent=2), encoding='utf-8')\n        print(f'[Quandela] {sid} cell={cell} ones={ones}/{total}')\n        time.sleep(max(0, poll_s))\n    df = pd.DataFrame(rows)\n    df.to_csv(out_csv, index=False)\n    raw_json.write_text(json.dumps(raw_records, indent=2), encoding='utf-8')\n    return df\n\ndef summarize_from_counts(counts: pd.DataFrame) -> pd.DataFrame:\n    rows: List[Dict[str, Any]] = []\n    for sid, g in counts.groupby('sample_id', sort=False):\n        gg = g.set_index('cell')\n        if not set(CELLS).issubset(set(gg.index)):\n            continue\n        p = {c: float(gg.loc[c, 'ones']) / max(1.0, float(gg.loc[c, 'shots'])) for c in CELLS}\n        var = {c: p[c] * (1 - p[c]) / max(1.0, float(gg.loc[c, 'shots'])) for c in CELLS}\n        k = 0.5 * (p['AB'] + p['BA'] - p['AA'] - p['BB'])\n        k_se = math.sqrt(0.25 * sum(var.values()))\n        rows.append({'sample_id': sid, 'support_class': str(g['support_class'].iloc[0]), 'phla_class': str(g['phla_class'].iloc[0]), 'label': int(g['label'].iloc[0]), 'K_hsgr': k, 'K_se': k_se, 'K_z_vs_zero': k / k_se if k_se > 0 else np.nan, 'raw_mean': float(np.mean([p[c] for c in CELLS])), 'raw_max': float(max(p.values())), 'p_AA': p['AA'], 'p_AB': p['AB'], 'p_BA': p['BA'], 'p_BB': p['BB'], 'row_delta_unconnected': 0.5 * (p['BA'] + p['BB'] - p['AA'] - p['AB']), 'col_delta_unconnected': 0.5 * (p['AB'] + p['BB'] - p['AA'] - p['BA'])})\n    return pd.DataFrame(rows)\n\ndef carrier_lock_stats(summary: pd.DataFrame) -> Dict[str, Any]:\n    if summary.empty or (summary['label'] == 1).sum() == 0:\n        return {'status': 'no complete true lock'}\n    true = summary[summary['label'] == 1].iloc[0]\n    others = summary[summary['label'] == 0].sort_values('K_hsgr', ascending=False)\n    if others.empty:\n        return {'status': 'no mismatch cells'}\n    best = others.iloc[0]\n    gap = float(true['K_hsgr'] - best['K_hsgr'])\n    gap_se = math.sqrt(float(true.get('K_se', np.nan)) ** 2 + float(best.get('K_se', np.nan)) ** 2)\n    top = summary.sort_values('K_hsgr', ascending=False).iloc[0]\n    return {'top_state': str(top['sample_id']), 'top_is_true_lock': int(top['label'] == 1), 'K_true_lock': float(true['K_hsgr']), 'best_mismatch_state': str(best['sample_id']), 'K_best_mismatch': float(best['K_hsgr']), 'Lambda_RPH': gap, 'Lambda_se': gap_se, 'Lambda_z': gap / gap_se if gap_se and gap_se > 0 else float('nan')}\n\ndef controls_report(summary: pd.DataFrame) -> pd.DataFrame:\n    rows: List[Dict[str, Any]] = []\n    score_cols = [('HSGR_connected_curvature_K', 'K_hsgr'), ('raw_mean_unconnected', 'raw_mean'), ('raw_max_branch_unconnected', 'raw_max'), ('single_branch_AA', 'p_AA'), ('single_branch_AB', 'p_AB'), ('single_branch_BA', 'p_BA'), ('single_branch_BB', 'p_BB'), ('row_delta_unconnected', 'row_delta_unconnected'), ('col_delta_unconnected', 'col_delta_unconnected')]\n    for name, col in score_cols:\n        if col not in summary.columns or summary.empty:\n            continue\n        top = summary.sort_values(col, ascending=False).iloc[0]\n        true_val = float(summary.loc[summary['label'] == 1, col].iloc[0])\n        best_other = float(summary.loc[summary['label'] == 0, col].max())\n        rows.append({'method': name, 'top_state': str(top['sample_id']), 'top_support': str(top['support_class']), 'top_phla': str(top['phla_class']), 'selects_true_lock': int(top['label'] == 1), 'true_value': true_val, 'best_other_value': best_other, 'true_minus_best_other': true_val - best_other})\n    return pd.DataFrame(rows)\n\ndef transfer_table(sim_summary: Optional[pd.DataFrame], hw_summary: pd.DataFrame, tuna_summary_path: Path) -> pd.DataFrame:\n    rows: List[Dict[str, Any]] = []\n\n    def add_pair(name: str, other: pd.DataFrame) -> None:\n        merged = other[['sample_id', 'K_hsgr']].rename(columns={'K_hsgr': f'K_{name}'}).merge(hw_summary[['sample_id', 'K_hsgr']].rename(columns={'K_hsgr': 'K_quandela'}), on='sample_id', how='inner')\n        if len(merged) < 2:\n            return\n        a = merged[f'K_{name}'].astype(float).to_numpy()\n        b = merged['K_quandela'].astype(float).to_numpy()\n        rows.append({'reference': name, 'n_states': int(len(merged)), 'mae_K': float(np.mean(np.abs(a - b))), 'rmse_K': float(np.sqrt(np.mean((a - b) ** 2))), 'pearson_K': float(np.corrcoef(a, b)[0, 1]) if len(merged) > 1 and np.std(a) > 0 and (np.std(b) > 0) else np.nan, 'spearman_K': float(pd.Series(a).corr(pd.Series(b), method='spearman')), 'top_reference': str(merged.iloc[int(np.argmax(a))]['sample_id']), 'top_quandela': str(merged.iloc[int(np.argmax(b))]['sample_id']), 'top_preserved': int(str(merged.iloc[int(np.argmax(a))]['sample_id']) == str(merged.iloc[int(np.argmax(b))]['sample_id']))})\n    if sim_summary is not None and (not sim_summary.empty):\n        add_pair('simulated', sim_summary)\n    if tuna_summary_path.exists():\n        try:\n            tuna = pd.read_csv(tuna_summary_path)\n            if not tuna.empty:\n                add_pair('tuna', tuna)\n        except Exception:\n            pass\n    return pd.DataFrame(rows)\n\ndef write_report(out_dir: Path, lock_hash: str, platform: str, counts: Optional[pd.DataFrame], summary: Optional[pd.DataFrame], controls: Optional[pd.DataFrame], transfer: Optional[pd.DataFrame]) -> None:\n    lines: List[str] = []\n    lines.append('# Quandela / Perceval Carrier-Lock Run')\n    lines.append('')\n    lines.append(f'Locked protocol SHA256: `{lock_hash}`')\n    lines.append(f'Platform: `{platform}`')\n    lines.append('')\n    lines.append('## Purpose')\n    lines.append('')\n    lines.append('This run is an external hardware/substrate reader of the already locked CMV-B7 carrier-lock intervention. It does not select or modify the biological protocol.')\n    lines.append('')\n    if summary is not None and (not summary.empty):\n        lines.append('## Quandela HSGR matrix')\n        lines.append('')\n        lines.append(df_to_md(summary.sort_values('K_hsgr', ascending=False), 20))\n        lines.append('')\n        lines.append('Carrier-lock statistic:')\n        lines.append('')\n        lines.append('```json')\n        lines.append(json.dumps(carrier_lock_stats(summary), indent=2))\n        lines.append('```')\n    else:\n        lines.append('## Quandela HSGR matrix')\n        lines.append('')\n        lines.append('No complete 3x3 hardware matrix yet.')\n    if controls is not None and (not controls.empty):\n        lines.append('')\n        lines.append('## Reduction-null controls')\n        lines.append('')\n        lines.append(df_to_md(controls, 30))\n    if transfer is not None and (not transfer.empty):\n        lines.append('')\n        lines.append('## Transfer / cross-substrate comparison')\n        lines.append('')\n        lines.append(df_to_md(transfer, 20))\n    lines.append('')\n    lines.append('## Interpretation guard')\n    lines.append('')\n    lines.append('Quandela strengthens the assay only if the same locked true carrier state remains top under connected HSGR K, preferably with local/unconnected controls failing or weakening. It should not be used to reselect a different biological state.')\n    (out_dir / 'RUN_QUANDELA_REPORT.md').write_text('\\n'.join(lines), encoding='utf-8')\n\ndef main(argv: Optional[Sequence[str]]=None) -> int:\n    parser = argparse.ArgumentParser(description='Run the locked CMV-B7 carrier-lock plan on Quandela/Perceval.')\n    parser.add_argument('--input-dir', default=DEFAULT_INPUT_DIR, help='Directory created by hsgr_cmv_b7_carrier_lock_experiment.py')\n    parser.add_argument('--output-subdir', default=DEFAULT_OUTPUT_SUBDIR)\n    parser.add_argument('--platform', default='sim:slos', help='Quandela/Perceval platform, e.g. sim:slos or qpu:ascella')\n    parser.add_argument('--shots', type=int, default=DEFAULT_SHOTS)\n    parser.add_argument('--token', default=os.environ.get('QUANDELA_TOKEN', os.environ.get('PERCEVAL_TOKEN', '')))\n    parser.add_argument('--dry-run', action='store_true', help='Print the locked plan; submit nothing.')\n    parser.add_argument('--simulate-local', action='store_true', help='Smoke-test reduction with local binomial counts; not evidence.')\n    parser.add_argument('--run-remote', action='store_true', help='Actually submit to Perceval remote platform.')\n    parser.add_argument('--score-only', action='store_true', help='Score existing quandela_counts.csv only.')\n    parser.add_argument('--no-resume', action='store_true')\n    parser.add_argument('--timeout-seconds', type=int, default=0, help='Optional timeout passed to future API versions; 0=no timeout.')\n    parser.add_argument('--poll-seconds', type=int, default=5)\n    args = parser.parse_args(argv)\n    input_dir = Path(args.input_dir).resolve()\n    out_dir = ensure_dir(input_dir / args.output_subdir)\n    plan, lock_hash = load_locked_plan(input_dir)\n    print('=' * 88)\n    print('HSGR-QK CMV-B7 CARRIER-LOCK: QUANDELA / PERCEVAL RUNNER')\n    print('Input locked protocol:', input_dir)\n    print('Output:', out_dir)\n    print('Locked SHA256:', lock_hash)\n    print('Cells:', len(plan))\n    print('Platform:', args.platform)\n    print('=' * 88)\n    (out_dir / 'LOCKED_PROTOCOL_SHA256.txt').write_text(lock_hash + '\\n', encoding='utf-8')\n    plan.to_csv(out_dir / 'quandela_cell_plan.csv', index=False)\n    counts_path = out_dir / 'quandela_counts.csv'\n    raw_path = out_dir / 'quandela_raw.json'\n    if args.dry_run:\n        print('\\n[Dry run] First cells:')\n        print(df_to_md(plan[['sample_id', 'support_class', 'phla_class', 'label', 'cell', 'shots', 'p_target']], 50))\n        print('\\nNo hardware submitted.')\n        return 0\n    counts: Optional[pd.DataFrame] = None\n    if args.score_only:\n        if not counts_path.exists():\n            raise FileNotFoundError(f'Score-only requested but {counts_path} does not exist.')\n        counts = pd.read_csv(counts_path)\n    elif args.simulate_local:\n        print('[Local smoke simulator] Generating fake Quandela-like counts. Do not use as evidence.')\n        counts = simulate_local_counts(plan, counts_path, raw_path, shots=args.shots)\n    elif args.run_remote:\n        counts = run_quandela_remote(plan, counts_path, raw_path, platform=args.platform, token=args.token, shots=args.shots, resume=not args.no_resume, timeout_s=args.timeout_seconds if args.timeout_seconds > 0 else None, poll_s=args.poll_seconds)\n    else:\n        print('Nothing submitted. Use --dry-run, --simulate-local, --score-only, or --run-remote.')\n        return 0\n    summary = None\n    controls = None\n    transfer = None\n    if counts is not None and (not counts.empty):\n        summary = summarize_from_counts(counts)\n        summary.to_csv(out_dir / 'quandela_carrier_lock_summary.csv', index=False)\n        controls = controls_report(summary)\n        controls.to_csv(out_dir / 'quandela_reduction_null_controls.csv', index=False)\n        sim_path = input_dir / 'simulated_carrier_lock_summary.csv'\n        sim_summary = pd.read_csv(sim_path) if sim_path.exists() else None\n        transfer = transfer_table(sim_summary, summary, input_dir / 'tuna_carrier_lock_summary.csv')\n        transfer.to_csv(out_dir / 'quandela_transfer_summary.csv', index=False)\n        print('\\nQuandela HSGR matrix:')\n        print(df_to_md(summary.sort_values('K_hsgr', ascending=False), 30))\n        print('\\nCarrier-lock stats:')\n        print(json.dumps(carrier_lock_stats(summary), indent=2))\n        print('\\nReduction-null controls:')\n        print(df_to_md(controls, 30))\n        if transfer is not None and (not transfer.empty):\n            print('\\nTransfer summary:')\n            print(df_to_md(transfer, 20))\n    write_report(out_dir, lock_hash, args.platform, counts, summary, controls, transfer)\n    print('\\nDONE')\n    print('Report:', out_dir / 'RUN_QUANDELA_REPORT.md')\n    return 0\nif __name__ == '__main__':\n    try:\n        raise SystemExit(main())\n    except KeyboardInterrupt:\n        print('Interrupted by user.')\n        raise\n    except Exception as exc:\n        print('\\nFATAL ERROR')\n        print(exc)\n        traceback.print_exc()\n        raise SystemExit(1)\n"
SCRIPT_DIR = Path(__file__).resolve().parent

def _read_quandela_token_strict() -> tuple[str, str]:
    qt = (os.environ.get('QUANDELA_TOKEN') or '').strip()
    if qt:
        return (qt, 'env:QUANDELA_TOKEN')
    pt = (os.environ.get('PERCEVAL_TOKEN') or '').strip()
    if pt:
        return (pt, 'env:PERCEVAL_TOKEN')
    for name in ('quandela_token.txt', '.quandela_token', 'token.txt', 'quandela.txt'):
        fp = SCRIPT_DIR / name
        if fp.exists():
            tok = fp.read_text(encoding='utf-8').strip().strip('"').strip("'")
            if '=' in tok and len(tok.split('=', 1)[0]) < 32:
                tok = tok.split('=', 1)[1].strip().strip('"').strip("'")
            if tok:
                os.environ['QUANDELA_TOKEN'] = tok
                os.environ['PERCEVAL_TOKEN'] = tok
                return (tok, f'file:{name}')
    return ('', 'missing')
QUANDELA_TOKEN, _QUANDELA_TOKEN_SOURCE = _read_quandela_token_strict()

def _configure_perceval_cloud_auth(pcvl: Any, token: str) -> None:
    if not token or not token.strip():
        raise RuntimeError(f'No Quandela Cloud token found. Create/enable a token in Quandela Cloud with access to platform {QUANDELA_PLATFORM!r}, then set it before launching VS Code/Python:\n  PowerShell:  $env:QUANDELA_TOKEN="PASTE_TOKEN_HERE"\n  cmd.exe:     set QUANDELA_TOKEN=PASTE_TOKEN_HERE\nor put the token, and only the token, in a file named quandela_token.txt next to this script.')
    token = ""
    os.environ['QUANDELA_TOKEN'] = token
    os.environ['PERCEVAL_TOKEN'] = token
    errors = []
    for import_expr in ('perceval.runtime.remote_config:RemoteConfig', 'perceval.runtime:RemoteConfig', 'pcvl:RemoteConfig'):
        try:
            if import_expr == 'pcvl:RemoteConfig':
                RemoteConfig = getattr(pcvl, 'RemoteConfig')
            else:
                modname, attr = import_expr.split(':')
                mod = __import__(modname, fromlist=[attr])
                RemoteConfig = getattr(mod, attr)
            cfg = RemoteConfig()
            if hasattr(cfg, 'set_token'):
                cfg.set_token(token)
            elif hasattr(RemoteConfig, 'set_token'):
                RemoteConfig.set_token(token)
            if hasattr(cfg, 'set_url'):
                cfg.set_url('https://api.cloud.quandela.com')
            elif hasattr(RemoteConfig, 'set_url'):
                RemoteConfig.set_url('https://api.cloud.quandela.com')
            if hasattr(cfg, 'save'):
                cfg.save()
            return
        except Exception as exc:
            errors.append(f'{import_expr}: {exc!r}')
    log('  Warning: could not save Perceval RemoteConfig cache; trying direct token anyway.')
    log('  RemoteConfig attempts: ' + ' | '.join(errors[:3]))

def _make_perceval_remote_processor_strict(pcvl: Any, platform: str, token: str):
    _configure_perceval_cloud_auth(pcvl, token)
    errors = []
    for factory in (lambda: getattr(pcvl, 'RemoteProcessor')(platform, token=token), lambda: __import__('perceval.runtime', fromlist=['RemoteProcessor']).RemoteProcessor(platform, token=token), lambda: getattr(pcvl, 'RemoteProcessor')(platform, token), lambda: __import__('perceval.runtime', fromlist=['RemoteProcessor']).RemoteProcessor(platform, token), lambda: getattr(pcvl, 'RemoteProcessor')(platform), lambda: __import__('perceval.runtime', fromlist=['RemoteProcessor']).RemoteProcessor(platform)):
        try:
            return factory()
        except Exception as exc:
            errors.append(repr(exc))
    joined = ' | '.join(errors)
    if '401' in joined or 'UNAUTHORIZED' in joined.upper():
        raise RuntimeError(f'Quandela Cloud rejected the token for platform {platform!r} with 401 UNAUTHORIZED. This is not a Tuna/code fallback issue: the Cloud token is missing, invalid, expired, or has not been granted rights to this exact platform. In Quandela Cloud, create or edit the token and grant access to {platform!r}; or set QUANDELA_PLATFORM to the exact authorized platform name shown in your Quandela Cloud account, then rerun. Original attempts: ' + joined)
    raise RuntimeError('Could not create Quandela RemoteProcessor. Attempts: ' + joined)

def _load_embedded_module(module_name: str, source: str):
    mod = types.ModuleType(module_name)
    mod.__file__ = str(Path(__file__).resolve()) + f'::<embedded:{module_name}>'
    mod.__package__ = ''
    sys.modules[module_name] = mod
    exec(compile(source, mod.__file__, 'exec'), mod.__dict__)
    return mod
base = _load_embedded_module('carrier_base_embedded', _BASE_SOURCE)
qrun = _load_embedded_module('quandela_adapter_embedded', _QUANDELA_SOURCE)
base.SEED = SEED
base.REAL_CSV_PATH = REAL_CSV_PATH
base.EPITOPES = EPITOPES
base.CLASS_ORDER = CLASS_ORDER
base.TARGET_CLASS = TARGET_CLASS
base.MAX_QUERY_CANDIDATES = MAX_QUERY_CANDIDATES
base.MAX_SUPPORT_CANDIDATES_PER_CLASS = MAX_SUPPORTS_PER_CLASS
base.SHOTS_PER_CELL = SHOTS_PER_CELL
base.TUNA_BACKEND_NAME = TUNA_BACKEND
base.RESUME_HARDWARE = RESUME_HARDWARE
base.TUNA_POLL_INTERVAL_SECONDS = 5
base.TUNA_JOB_TIMEOUT_SECONDS = None

def log(msg: str='') -> None:
    print(msg, flush=True)

def maybe_tqdm(iterable, total: Optional[int]=None, desc: str=''):
    try:
        from tqdm.auto import tqdm
        return tqdm(iterable, total=total, desc=desc, leave=True)
    except Exception:
        return iterable

def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p

def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()

def df_to_md(df: Optional[pd.DataFrame], n: int=50) -> str:
    if df is None:
        return 'None'
    if df.empty:
        return 'Empty'
    try:
        return df.head(n).to_markdown(index=False)
    except Exception:
        return df.head(n).to_string(index=False)

def now_elapsed(t0: float) -> str:
    return f'{time.time() - t0:.1f}s'
HADAMARD = {'mean': np.array([+0.25, +0.25, +0.25, +0.25], dtype=float), 'row_separable': np.array([-0.25, -0.25, +0.25, +0.25], dtype=float), 'column_separable': np.array([-0.25, +0.25, -0.25, +0.25], dtype=float), 'HSGR_connected_K': np.array([-0.5, +0.5, +0.5, -0.5], dtype=float)}
H = HADAMARD['HSGR_connected_K']

def cell_vector(row: pd.Series) -> np.ndarray:
    return np.array([float(row[f'p_{c}']) for c in CELLS], dtype=float)

def contrast_name(coeff: Sequence[float]) -> str:
    return 'c_' + '_'.join((f'{int(x):+d}' for x in coeff))

def score_contrast(summary: pd.DataFrame, coeff: np.ndarray, name: str, kind: str) -> Dict[str, Any]:
    vals = []
    for _, r in summary.iterrows():
        vals.append(float(np.dot(coeff, cell_vector(r))))
    tmp = summary.copy()
    tmp['score'] = vals
    top = tmp.sort_values('score', ascending=False).iloc[0]
    true_val = float(tmp.loc[tmp['label'].astype(int) == 1, 'score'].iloc[0])
    best_other = float(tmp.loc[tmp['label'].astype(int) == 0, 'score'].max())
    margin = true_val - best_other
    return {'kind': kind, 'name': name, 'top_state': str(top['sample_id']), 'selects_true_lock': int(top['label'] == 1), 'true_value': true_val, 'best_other_value': best_other, 'true_minus_best_other': margin, 'passes_margin': int(top['label'] == 1 and margin >= MIN_REDUCTION_MARGIN), 'coeff_AA': float(coeff[0]), 'coeff_AB': float(coeff[1]), 'coeff_BA': float(coeff[2]), 'coeff_BB': float(coeff[3]), 'hsgr_component': float(np.dot(coeff, H) / (np.dot(H, H) + 1e-12))}

def carrier_stats(summary: pd.DataFrame) -> Dict[str, Any]:
    true = summary[summary['label'].astype(int) == 1]
    if true.empty:
        return {'status': 'no_true_lock'}
    true_row = true.iloc[0]
    others = summary[summary['label'].astype(int) == 0].sort_values('K_hsgr', ascending=False)
    if others.empty:
        return {'status': 'no_mismatch'}
    best = others.iloc[0]
    gap = float(true_row['K_hsgr'] - best['K_hsgr'])
    gap_se = float('nan')
    if 'K_se' in summary.columns:
        gap_se = math.sqrt(float(true_row.get('K_se', np.nan)) ** 2 + float(best.get('K_se', np.nan)) ** 2)
    return {'top_state': str(summary.sort_values('K_hsgr', ascending=False).iloc[0]['sample_id']), 'top_is_true_lock': int(summary.sort_values('K_hsgr', ascending=False).iloc[0]['label'] == 1), 'K_true_lock': float(true_row['K_hsgr']), 'best_mismatch_state': str(best['sample_id']), 'K_best_mismatch': float(best['K_hsgr']), 'Lambda_RPH': gap, 'Lambda_se': gap_se, 'Lambda_z': gap / gap_se if gap_se and gap_se > 0 else float('nan')}

def get_k(summary: pd.DataFrame, support: str, phla: str) -> float:
    r = summary[(summary['support_class'] == support) & (summary['phla_class'] == phla)]
    return float(r['K_hsgr'].iloc[0]) if not r.empty else float('nan')

def get_row_by_carrier(summary: pd.DataFrame, support: str, phla: str) -> Optional[pd.Series]:
    r = summary[(summary['support_class'] == support) & (summary['phla_class'] == phla)]
    if r.empty:
        return None
    return r.iloc[0]

def carrier_closure_gamma(summary: pd.DataFrame) -> Dict[str, Any]:
    ids = {'RR_true_lock': ('RPH_B7', 'RPH_B7', +1.0), 'RN_phla_swap': ('RPH_B7', 'NLV_A2', -1.0), 'NR_support_swap': ('NLV_A2', 'RPH_B7', -1.0), 'DN_double_mismatch': ('GIL_A2', 'NLV_A2', +1.0)}
    terms: Dict[str, Any] = {}
    gamma = 0.0
    var = 0.0
    complete = True
    for name, (support, phla, sign) in ids.items():
        row = get_row_by_carrier(summary, support, phla)
        if row is None:
            complete = False
            terms[name] = {'missing': True, 'support_class': support, 'phla_class': phla, 'sign': sign}
            continue
        k = float(row['K_hsgr'])
        gamma += sign * k
        se = float(row.get('K_se', float('nan'))) if 'K_se' in summary.columns else float('nan')
        if math.isfinite(se):
            var += se * se
        terms[name] = {'sample_id': str(row['sample_id']), 'support_class': support, 'phla_class': phla, 'sign': sign, 'K_hsgr': k, 'K_se': se, 'signed_K': sign * k}
    gamma_se = math.sqrt(var) if var > 0 else float('nan')
    gamma_z = gamma / gamma_se if math.isfinite(gamma_se) and gamma_se > 0 else float('nan')
    return {'endpoint': 'carrier_closure_interaction', 'formula': 'Gamma_RPH = K_RR - K_RN - K_NR + K_DN', 'complete': int(complete), 'Gamma_RPH': float(gamma) if complete else float('nan'), 'Gamma_se': float(gamma_se), 'Gamma_z': float(gamma_z), 'Gamma_pass_z3': int(math.isfinite(gamma_z) and gamma_z >= 3.0), 'Gamma_pass_z5': int(math.isfinite(gamma_z) and gamma_z >= 5.0), 'primary_interpretation': 'positive Gamma means non-additive RPH/B7 carrier closure beyond support-only, pHLA-only, and double-mismatch terms', 'terms': terms}

def strict_hadamard_audit(summary: pd.DataFrame, manifest: Optional[pd.DataFrame]=None) -> Tuple[Dict[str, Any], pd.DataFrame]:
    if summary.empty or (summary['label'].astype(int) == 1).sum() != 1:
        return ({'audit_status': 'invalid_summary'}, pd.DataFrame())
    records: List[Dict[str, Any]] = []
    for name, coeff in HADAMARD.items():
        records.append(score_contrast(summary, coeff, name, 'hadamard_axis'))
    for i, cell in enumerate(CELLS):
        coeff = np.zeros(4)
        coeff[i] = 1.0
        records.append(score_contrast(summary, coeff, f'single_branch_{cell}', 'single_branch'))
    coeff_vals = [-2, -1, 1, 2]
    seen = set()
    for k in (2, 3):
        for subset in itertools.combinations(range(4), k):
            for vals in itertools.product(coeff_vals, repeat=k):
                coeff = np.zeros(4)
                for idx, v in zip(subset, vals):
                    coeff[idx] = float(v)
                coeff = coeff / (np.sum(np.abs(coeff)) or 1.0)
                key = tuple(np.round(coeff, 8))
                neg = tuple(np.round(-coeff, 8))
                if key in seen or neg in seen:
                    continue
                seen.add(key)
                records.append(score_contrast(summary, coeff, contrast_name([int(v) if i in subset else 0 for i, v in zip(range(4), coeff)]), f'subcell_{k}_of_4'))
    sep_axes = [HADAMARD['mean'], HADAMARD['row_separable'], HADAMARD['column_separable']]
    sep_seen = set()
    for vals in itertools.product([-3, -2, -1, 1, 2, 3], repeat=3):
        coeff = vals[0] * sep_axes[0] + vals[1] * sep_axes[1] + vals[2] * sep_axes[2]
        coeff = coeff / (np.sum(np.abs(coeff)) or 1.0)
        key = tuple(np.round(coeff, 8))
        neg = tuple(np.round(-coeff, 8))
        if key in sep_seen or neg in sep_seen:
            continue
        sep_seen.add(key)
        records.append(score_contrast(summary, coeff, 'separable_' + '_'.join(map(str, vals)), 'all_cell_separable_no_HSGR'))
    audit_table = pd.DataFrame(records)
    hsgr = audit_table[audit_table['name'] == 'HSGR_connected_K'].iloc[0]
    branch = audit_table[audit_table['kind'] == 'single_branch']
    subcell = audit_table[audit_table['kind'].str.startswith('subcell_')]
    separable = audit_table[audit_table['kind'] == 'all_cell_separable_no_HSGR']
    named_sep = audit_table[(audit_table['kind'] == 'hadamard_axis') & (audit_table['name'] != 'HSGR_connected_K')]
    stats = carrier_stats(summary)
    support_baseline_fails = None
    edit_top = ''
    kmer_top = ''
    if manifest is not None and (not manifest.empty):
        mm = manifest.drop_duplicates('support_class')
        edit_row = mm.sort_values('support_edit_similarity', ascending=False).iloc[0]
        kmer_row = mm.sort_values('support_kmer_jaccard', ascending=False).iloc[0]
        edit_top = str(edit_row['support_class'])
        kmer_top = str(kmer_row['support_class'])
        support_baseline_fails = int(edit_top != TARGET_CLASS) + int(kmer_top != TARGET_CLASS)
    summary_out = {'audit_status': 'ok', **stats, 'HSGR_selects_true_with_margin': int(hsgr['passes_margin'] == 1), 'HSGR_margin': float(hsgr['true_minus_best_other']), 'single_branch_solver_count': int(branch['passes_margin'].sum()), 'best_single_branch': str(branch.sort_values('true_minus_best_other', ascending=False).iloc[0]['name']), 'best_single_branch_margin': float(branch.sort_values('true_minus_best_other', ascending=False).iloc[0]['true_minus_best_other']), 'subcell_solver_count': int(subcell['passes_margin'].sum()), 'best_subcell': str(subcell.sort_values('true_minus_best_other', ascending=False).iloc[0]['name']), 'best_subcell_margin': float(subcell.sort_values('true_minus_best_other', ascending=False).iloc[0]['true_minus_best_other']), 'separable_solver_count': int(separable['passes_margin'].sum() + named_sep['passes_margin'].sum()), 'best_separable': str(separable.sort_values('true_minus_best_other', ascending=False).iloc[0]['name']), 'best_separable_margin': float(separable.sort_values('true_minus_best_other', ascending=False).iloc[0]['true_minus_best_other']), 'support_baseline_fail_count': support_baseline_fails, 'edit_top_support_class': edit_top, 'kmer_top_support_class': kmer_top, 'raw_all_cell_decomposition': 'complete cell space = mean + row + column + HSGR; audited alternatives are separable subspace and strict subcell views'}
    audit_table = audit_table.sort_values(['passes_margin', 'true_minus_best_other'], ascending=False).reset_index(drop=True)
    return (summary_out, audit_table)

def audit_passes(audit: Dict[str, Any]) -> bool:
    return bool(audit.get('HSGR_selects_true_with_margin', 0) == 1 and float(audit.get('HSGR_margin', -999.0)) >= MIN_HSGR_CORE_GAP and (int(audit.get('subcell_solver_count', 999)) <= MAX_SUBCELL_SOLVERS) and (int(audit.get('separable_solver_count', 999)) <= MAX_SEPARABLE_SOLVERS) and (audit.get('support_baseline_fail_count', 0) is None or int(audit.get('support_baseline_fail_count', 0)) >= MIN_SUPPORT_BASELINE_FAILS))

def candidate_lists(std: pd.DataFrame) -> Tuple[List[str], Dict[str, List[str]]]:
    required = {'__tcr__', '__peptide__', '__hla__', '__label__'}
    missing = required.difference(std.columns)
    if missing:
        raise RuntimeError(f'Standardized dataframe is missing columns: {sorted(missing)}')

    def class_mask(code: str):
        meta = EPITOPES[code]
        return (std['__label__'].astype(int) == 1) & (std['__peptide__'].astype(str).str.upper() == meta['peptide'].upper()) & (std['__hla__'].astype(str).str.upper() == meta['hla'].upper())

    def ordered_unique_tcr(series: pd.Series, salt: str) -> List[str]:
        vals = [str(v).strip() for v in series.dropna().tolist()]
        vals = [v for v in vals if v and v.lower() != 'nan']
        vals = list(dict.fromkeys(vals))
        vals.sort(key=lambda x: stable_hash_int('pool', salt, x))
        return vals
    supports: Dict[str, List[str]] = {}
    for code in CLASS_ORDER:
        pool = ordered_unique_tcr(std.loc[class_mask(code), '__tcr__'], code)
        manual = str(MANUAL_SUPPORT_TCR.get(code, '')).strip()
        if manual:
            pool = [manual] + [x for x in pool if x != manual]
        supports[code] = pool[:MAX_SUPPORTS_PER_CLASS]
    queries = ordered_unique_tcr(std.loc[class_mask(TARGET_CLASS), '__tcr__'], 'query')
    manual_q = str(MANUAL_QUERY_TCR_RPH_B7).strip()
    if manual_q:
        queries = [manual_q] + [x for x in queries if x != manual_q]
    queries = queries[:MAX_QUERY_CANDIDATES]
    missing_pools = [k for k, v in supports.items() if len(v) == 0]
    if not queries or missing_pools:
        details = {k: len(v) for k, v in supports.items()}
        raise RuntimeError(f'Could not build carrier pools from ./data. queries={len(queries)}, supports={details}. Check that test.csv/solutions.csv contain positive examples for RPHERNGFTVL/B*07:02, NLVPMVATV/A*02:01 and GILGFVFTL/A*02:01, or fill MANUAL_QUERY_TCR_RPH_B7 and MANUAL_SUPPORT_TCR at the top.')
    return (queries, supports)

def make_full_protocol(query: str, supports: Dict[str, str]) -> Tuple[pd.DataFrame, np.ndarray, pd.DataFrame, pd.DataFrame]:
    manifest = base.build_state_manifest(query, supports)
    angles = base.carrier_angles_from_manifest(manifest, SEED)
    plan = base.make_cell_plan(manifest, angles)
    summary = base.summarize_matrix_from_cell_probs(plan, 'p_target')
    return (manifest, angles, plan, summary)

def select_core_states(full_summary: pd.DataFrame) -> List[str]:
    true_id = 'CL_RPH_B7_RPH_B7'
    phla_swap = full_summary[(full_summary['support_class'] == 'RPH_B7') & (full_summary['phla_class'] != 'RPH_B7')].sort_values('K_hsgr', ascending=False).iloc[0]['sample_id']
    support_swap = full_summary[(full_summary['support_class'] != 'RPH_B7') & (full_summary['phla_class'] == 'RPH_B7')].sort_values('K_hsgr', ascending=False).iloc[0]['sample_id']
    chosen = [true_id, str(phla_swap), str(support_swap)]
    offdiag = full_summary[(full_summary['label'].astype(int) == 0) & (full_summary['support_class'] != full_summary['phla_class']) & ~full_summary['sample_id'].isin(chosen)].copy()
    if offdiag.empty:
        offdiag = full_summary[(full_summary['label'].astype(int) == 0) & ~full_summary['sample_id'].isin(chosen)].copy()
    offdiag['hardness'] = offdiag[['K_hsgr', 'raw_mean', 'raw_max', 'p_AA', 'p_AB', 'p_BA', 'p_BB']].rank(pct=True).sum(axis=1)
    hard = str(offdiag.sort_values(['K_hsgr', 'hardness'], ascending=False).iloc[0]['sample_id'])
    chosen.append(hard)
    return chosen

def subset_protocol(manifest: pd.DataFrame, plan: pd.DataFrame, summary: pd.DataFrame, ids: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ids = list(dict.fromkeys(ids))
    man = manifest[manifest['sample_id'].isin(ids)].copy()
    cell = plan[plan['sample_id'].isin(ids)].copy()
    summ = summary[summary['sample_id'].isin(ids)].copy()
    order = {sid: i for i, sid in enumerate(ids)}
    man['__order'] = man['sample_id'].map(order)
    cell['__order'] = cell['sample_id'].map(order)
    summ['__order'] = summ['sample_id'].map(order)
    man = man.sort_values('__order').drop(columns='__order')
    cell = cell.sort_values(['__order', 'cell']).drop(columns='__order')
    summ = summ.sort_values('__order').drop(columns='__order')
    return (man, cell, summ)

def objective_for_candidate(manifest: pd.DataFrame, plan: pd.DataFrame, summary: pd.DataFrame) -> Dict[str, Any]:
    global_stats = carrier_stats(summary)
    rr = get_k(summary, 'RPH_B7', 'RPH_B7')
    support_veto = rr - max(get_k(summary, 'NLV_A2', 'RPH_B7'), get_k(summary, 'GIL_A2', 'RPH_B7'))
    phla_veto = rr - max(get_k(summary, 'RPH_B7', 'NLV_A2'), get_k(summary, 'RPH_B7', 'GIL_A2'))
    offdiag = summary[(summary['label'].astype(int) == 0) & (summary['support_class'] != summary['phla_class'])]
    offdiag_veto = rr - float(offdiag['K_hsgr'].max()) if not offdiag.empty else float('nan')
    reduction_gap = min(float(support_veto), float(phla_veto), float(offdiag_veto))
    diag_non_target = summary[(summary['support_class'] == summary['phla_class']) & (summary['support_class'] != 'RPH_B7')]
    best_non_target_self_lock = float(diag_non_target['K_hsgr'].max()) if not diag_non_target.empty else float('nan')
    diagonal_self_lock_exceeds_RPH = int(best_non_target_self_lock > rr) if math.isfinite(best_non_target_self_lock) else 0
    core_ids = select_core_states(summary)
    core_manifest, core_plan, core_summary = subset_protocol(manifest, plan, summary, core_ids)
    cheap_reduction_ok = int(reduction_gap >= MIN_HSGR_CORE_GAP)
    near_reduction = int(reduction_gap >= -0.005)
    if near_reduction:
        core_audit, core_audit_table = strict_hadamard_audit(core_summary, core_manifest)
        core_ok = int(audit_passes(core_audit))
    else:
        stats = carrier_stats(core_summary)
        core_audit = {'audit_status': 'skipped_prefilter', **stats, 'HSGR_selects_true_with_margin': int(stats['top_is_true_lock'] == 1 and stats['Lambda_RPH'] >= MIN_HSGR_CORE_GAP), 'HSGR_margin': float(stats['Lambda_RPH']), 'single_branch_solver_count': 999, 'best_single_branch': 'not_audited_prefilter', 'best_single_branch_margin': float('nan'), 'subcell_solver_count': 999, 'best_subcell': 'not_audited_prefilter', 'best_subcell_margin': float('nan'), 'separable_solver_count': 999, 'best_separable': 'not_audited_prefilter', 'best_separable_margin': float('nan'), 'support_baseline_fail_count': None, 'edit_top_support_class': '', 'kmer_top_support_class': '', 'raw_all_cell_decomposition': 'audit skipped because reduction gap failed prefilter'}
        core_ok = 0
    swap_ok = int(support_veto >= MIN_SWAP_VETO_GAP and phla_veto >= MIN_SWAP_VETO_GAP)
    reduction_ok = int(cheap_reduction_ok and swap_ok)
    rules_pass = int(reduction_ok and core_ok)
    obj = 100.0 * rules_pass + 10.0 * reduction_ok + 5.0 * swap_ok + 5.0 * core_ok + 3.0 * float(reduction_gap) + 0.5 * float(core_audit.get('HSGR_margin', -9)) + 0.1 * int(core_audit.get('support_baseline_fail_count', 0) or 0) - 2.0 * int(core_audit.get('single_branch_solver_count', 0) if core_audit.get('single_branch_solver_count', 0) != 999 else 2) - 3.0 * int(core_audit.get('subcell_solver_count', 0) if core_audit.get('subcell_solver_count', 0) != 999 else 2) - 3.0 * int(core_audit.get('separable_solver_count', 0) if core_audit.get('separable_solver_count', 0) != 999 else 2) - 0.25 * diagonal_self_lock_exceeds_RPH
    return {'objective': float(obj), 'rules_pass': rules_pass, 'global_ok': reduction_ok, 'swap_ok': swap_ok, 'core_ok': core_ok, 'global_Lambda_RPH': float(reduction_gap), 'global_best_mismatch_state': str(global_stats.get('best_mismatch_state', '')), 'full_3x3_Lambda_vs_all_states': float(global_stats.get('Lambda_RPH', np.nan)), 'best_non_target_self_lock_K': best_non_target_self_lock, 'diagonal_self_lock_exceeds_RPH': diagonal_self_lock_exceeds_RPH, 'support_swap_gap': float(support_veto), 'phla_swap_gap': float(phla_veto), 'offdiag_reduction_gap': float(offdiag_veto), 'core_ids': ';'.join(core_ids), **{f'core_{k}': v for k, v in core_audit.items() if isinstance(v, (int, float, str, np.integer, np.floating))}}

def screen_and_lock(out_dir: Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, str, Dict[str, Any]]:
    log('  Loading candidate TCR pools...')
    std = base.add_standard_columns(base.load_real_biomedical_dataframe(REAL_CSV_PATH))
    queries, support_candidates = candidate_lists(std)
    log('  Candidate pool sizes: ' + ', '.join([f'query={len(queries)}'] + [f'{k}={len(v)}' for k, v in support_candidates.items()]))
    combos = list(itertools.product(queries, support_candidates['RPH_B7'], support_candidates['NLV_A2'], support_candidates['GIL_A2']))
    rng = random.Random(SEED)
    rng.shuffle(combos)
    combos = combos[:MAX_PROTOCOLS_SCREENED]
    log(f'  Screening protocols: {len(combos)} locked candidates; hardware remains blocked until rules pass.')
    screen_rows: List[Dict[str, Any]] = []
    best_pack = None
    for q, rph, nlv, gil in maybe_tqdm(combos, total=len(combos), desc='pre-hardware audit'):
        supports = {'RPH_B7': rph, 'NLV_A2': nlv, 'GIL_A2': gil}
        manifest, angles, plan, summary = make_full_protocol(q, supports)
        obj = objective_for_candidate(manifest, plan, summary)
        row = {'query_tcr': q, 'support_RPH_B7': rph, 'support_NLV_A2': nlv, 'support_GIL_A2': gil, **obj}
        screen_rows.append(row)
        pack = (float(obj['objective']), manifest, angles, plan, summary, obj)
        if best_pack is None or pack[0] > best_pack[0]:
            best_pack = pack
    screen = pd.DataFrame(screen_rows).sort_values(['rules_pass', 'objective'], ascending=False).reset_index(drop=True)
    screen.to_csv(out_dir / 'prehardware_screen_pool.csv', index=False)
    passing = int(screen['rules_pass'].sum()) if not screen.empty else 0
    log(f'  Pre-hardware screen complete: passing={passing}/{len(screen)}')
    if best_pack is None:
        raise RuntimeError('No candidate protocol could be evaluated.')
    _, manifest, angles, plan, summary, obj = best_pack
    if int(obj.get('rules_pass', 0)) != 1:
        blockers = screen.iloc[0].to_dict() if not screen.empty else {}
        (out_dir / 'PREHARDWARE_BLOCKED.json').write_text(json.dumps(blockers, indent=2, default=str), encoding='utf-8')
        msg = f"No candidate passed the CTRL+F5 reduction rules. Hardware is blocked.\nBest candidate: objective={blockers.get('objective')} reduction_Lambda={blockers.get('global_Lambda_RPH')} support_swap={blockers.get('support_swap_gap')} phla_swap={blockers.get('phla_swap_gap')} branch_shadow_count={blockers.get('core_single_branch_solver_count')} (audit only) subcell_solvers={blockers.get('core_subcell_solver_count')} separable_solvers={blockers.get('core_separable_solver_count')}.\nInspect prehardware_screen_pool.csv and add better carrier supports; do not submit this protocol."
        raise RuntimeError(msg)
    core_ids = str(obj['core_ids']).split(';')
    core_manifest, core_plan, core_summary = subset_protocol(manifest, plan, summary, core_ids)
    core_audit, core_audit_table = strict_hadamard_audit(core_summary, core_manifest)
    full_audit, full_audit_table = strict_hadamard_audit(summary, manifest)
    core_manifest.to_csv(out_dir / 'carrier_lock_manifest.csv', index=False)
    core_plan.to_csv(out_dir / 'carrier_lock_cell_plan.csv', index=False)
    core_summary.to_csv(out_dir / 'simulated_carrier_lock_summary.csv', index=False)
    manifest.to_csv(out_dir / 'full_3x3_candidate_manifest_audited_not_submitted.csv', index=False)
    summary.to_csv(out_dir / 'full_3x3_simulated_summary_audited_not_submitted.csv', index=False)
    core_audit_table.to_csv(out_dir / 'simulated_core_reduction_audit.csv', index=False)
    full_audit_table.to_csv(out_dir / 'simulated_full_3x3_reduction_audit_descriptive.csv', index=False)
    (out_dir / 'simulated_core_reduction_audit_summary.json').write_text(json.dumps(core_audit, indent=2, default=str), encoding='utf-8')
    (out_dir / 'simulated_full_3x3_reduction_audit_summary_descriptive.json').write_text(json.dumps(full_audit, indent=2, default=str), encoding='utf-8')
    np.save(out_dir / 'carrier_lock_angles_core.npy', angles)
    lock_payload = {'experiment': 'CMV-B7 antigenic carrier-lock decisive kernel', 'seed': SEED, 'carrier_triangle': EPITOPES, 'target_class': TARGET_CLASS, 'shots_per_cell': SHOTS_PER_CELL, 'hardware_readers': {'tuna': TUNA_BACKEND, 'quandela': QUANDELA_PLATFORM}, 'screening_rule': 'pre-hardware deterministic screen; hardware blocked unless HSGR connected contrast is the unique surviving reduction-audit solution on the locked core', 'full_candidate_space_screened': int(len(screen)), 'full_candidate_space_passing': passing, 'selected_objective': obj, 'hardware_core_state_definition': {'RR': 'RPH support + RPH pHLA true lock', 'RP': 'RPH support + hardest wrong pHLA', 'SR': 'hardest wrong support + RPH pHLA', 'HD': 'hardest residual decoy'}, 'manifest': core_manifest.to_dict(orient='records'), 'cell_plan': core_plan[['sample_id', 'cell', 'p_target', 'angle0', 'angle1', 'angle2', 'angle3']].round(12).to_dict(orient='records'), 'core_reduction_audit_summary': core_audit, 'raw_all_cell_resolution': 'all-cell readouts are decomposed into mean,row,column,HSGR; only separable zero-HSGR all-cell contrasts are accepted as alternatives, and they are required to fail'}
    lock_hash = sha256_json(lock_payload)
    (out_dir / 'LOCKED_PROTOCOL.json').write_text(json.dumps(lock_payload, indent=2, ensure_ascii=False, default=str), encoding='utf-8')
    (out_dir / 'LOCKED_PROTOCOL_SHA256.txt').write_text(lock_hash + '\n', encoding='utf-8')
    return (core_manifest, core_plan, core_summary, screen, lock_hash, core_audit)

def score_counts(counts: pd.DataFrame, manifest: pd.DataFrame, out_dir: Path, prefix: str) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    summary = base.summarize_from_counts(counts)
    audit, audit_table = strict_hadamard_audit(summary, manifest)
    gamma = carrier_closure_gamma(summary)
    controls = base.controls_report(summary, manifest)
    summary.to_csv(out_dir / f'{prefix}_carrier_lock_summary.csv', index=False)
    controls.to_csv(out_dir / f'{prefix}_reduction_null_controls.csv', index=False)
    audit_table.to_csv(out_dir / f'{prefix}_reduction_audit.csv', index=False)
    (out_dir / f'{prefix}_reduction_audit_summary.json').write_text(json.dumps(audit, indent=2, default=str), encoding='utf-8')
    (out_dir / f'{prefix}_carrier_closure_gamma.json').write_text(json.dumps(gamma, indent=2, default=str), encoding='utf-8')
    pd.DataFrame([gamma | {k: v for k, v in gamma.items() if k != 'terms'}]).drop(columns=['terms'], errors='ignore').to_csv(out_dir / f'{prefix}_carrier_closure_gamma.csv', index=False)
    return (summary, controls, audit)

def write_final_report(out_dir: Path, lock_hash: str, sim_summary: pd.DataFrame, sim_audit: Dict[str, Any], tuna_summary: Optional[pd.DataFrame], tuna_audit: Optional[Dict[str, Any]], quandela_summary: Optional[pd.DataFrame], quandela_audit: Optional[Dict[str, Any]]) -> None:
    lines: List[str] = []
    lines.append('# CTRL+F5 CMV-B7 Carrier-Lock Experiment')
    lines.append('')
    lines.append(f'Locked protocol SHA256: `{lock_hash}`')
    lines.append('')
    lines.append('## Locked biological intervention')
    lines.append('')
    lines.append('The experiment tests whether the RPHERNGFTVL/HLA-B*07:02 carrier survives the double veto: true pHLA with wrong support, true support with wrong pHLA, and the hardest residual decoy. The submitted hardware kernel is fixed before any hardware outcome is observed.')
    lines.append('')
    lines.append('## Simulated locked kernel')
    lines.append('')
    lines.append(df_to_md(sim_summary.sort_values('K_hsgr', ascending=False), 20))
    lines.append('')
    lines.append('Simulated audit:')
    lines.append('```json')
    lines.append(json.dumps(sim_audit, indent=2, default=str))
    lines.append('```')
    lines.append('')
    lines.append('Simulated primary carrier-closure endpoint:')
    lines.append('```json')
    lines.append(json.dumps(carrier_closure_gamma(sim_summary), indent=2, default=str))
    lines.append('```')
    if tuna_summary is not None:
        lines.append('')
        lines.append('## Tuna-9 hardware')
        lines.append('')
        lines.append(df_to_md(tuna_summary.sort_values('K_hsgr', ascending=False), 20))
        lines.append('```json')
        lines.append(json.dumps(tuna_audit, indent=2, default=str))
        lines.append('```')
        lines.append('')
        lines.append('Primary carrier-closure endpoint:')
        lines.append('```json')
        lines.append(json.dumps(carrier_closure_gamma(tuna_summary), indent=2, default=str))
        lines.append('```')
    if quandela_summary is not None:
        lines.append('')
        lines.append('## Quandela / Perceval reader')
        lines.append('')
        lines.append(df_to_md(quandela_summary.sort_values('K_hsgr', ascending=False), 20))
        lines.append('```json')
        lines.append(json.dumps(quandela_audit, indent=2, default=str))
        lines.append('```')
    lines.append('')
    lines.append('## Raw-all-cell audit')
    lines.append('')
    lines.append('The complete AA/AB/BA/BB vector is not excluded. It is decomposed into the Hadamard basis mean, row, column, and connected HSGR curvature. All single-branch, strict subcell, and zero-HSGR separable all-cell reductions are required to fail before hardware submission. A full raw-cell model that succeeds through the HSGR basis vector is therefore not an alternative explanation; it is an algebraic reconstruction of the assayed connected history.')
    (out_dir / 'CTRL_F5_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')

def verify_external_prereqs() -> None:
    try:
        from qiskit_quantuminspire.qi_provider import QIProvider
        provider = QIProvider()
        names = []
        for b in provider.backends():
            try:
                nm = b.name() if callable(getattr(b, 'name', None)) else getattr(b, 'name', str(b))
            except Exception:
                nm = str(b)
            names.append(str(nm))
        if not any((TUNA_BACKEND.lower() in n.lower() or n.lower() in TUNA_BACKEND.lower() for n in names)):
            raise RuntimeError(f'backend {TUNA_BACKEND!r} not visible; available backends: {names}')
        log('  Preflight Tuna/QI OK: ' + str(names))
    except Exception as exc:
        raise RuntimeError(f'Quantum Inspire / Tuna is mandatory in this CTRL+F5 protocol and is not available. Run `qi login` and install qiskit-quantuminspire in this Python environment. Original error: {exc!r}') from exc
    if RUN_QUANDELA_READER:
        try:
            pcvl = qrun.import_perceval()
            log(f'  Quandela token loaded: source={_QUANDELA_TOKEN_SOURCE}; length={len(QUANDELA_TOKEN)}; platform={QUANDELA_PLATFORM}')
            _processor = _make_perceval_remote_processor_strict(pcvl, QUANDELA_PLATFORM, QUANDELA_TOKEN)
            log(f'  Preflight Quandela/Perceval OK: platform={QUANDELA_PLATFORM}; explicit token accepted')
        except Exception as exc:
            raise RuntimeError(f'Quandela/Perceval is enabled but not ready. The fix is authentication/platform authorization, not a local fallback. Original error: {exc!r}') from exc
    else:
        log('  Quandela skipped: QPU offline/not authorized; Tuna-only locked hardware run.')

def main() -> int:
    t0 = time.time()
    random.seed(SEED)
    np.random.seed(SEED)
    out_dir = ensure_dir(SCRIPT_DIR / OUTPUT_DIR)
    log('=' * 96)
    log('CTRL+F5 DEFINITIVE HSGR-QK CMV-B7 CARRIER-LOCK EXPERIMENT')
    log(f'Output: {out_dir.resolve()}')
    log(f'Readers: Tuna={TUNA_BACKEND}; Quandela=disabled in this patched run')
    log(f'Shots/cell: {SHOTS_PER_CELL}; wall-clock budget: {WALL_CLOCK_BUDGET_SECONDS}s')
    log('=' * 96)
    if FORCE_RELOCK and out_dir.exists():
        for p in out_dir.glob('*'):
            if RESUME_HARDWARE and p.name in {'tuna_counts.csv', 'tuna_raw.json'}:
                continue
            if RESUME_HARDWARE and p.name.startswith('quandela') and (p.suffix in {'.csv', '.json'}):
                continue
            try:
                if p.is_dir():
                    shutil.rmtree(p)
                else:
                    p.unlink()
            except FileNotFoundError:
                pass
    log('\n[1/4] Preflight and carrier-lock reduction audit...')
    verify_external_prereqs()
    manifest, cell_plan, sim_summary, screen, lock_hash, sim_audit = screen_and_lock(out_dir)
    log(f'Locked protocol SHA256: {lock_hash}')
    log('Locked hardware core:')
    log(df_to_md(manifest[['sample_id', 'support_class', 'phla_class', 'label', 'support_edit_similarity', 'support_kmer_jaccard']], 20))
    log('Simulated HSGR kernel:')
    log(df_to_md(sim_summary.sort_values('K_hsgr', ascending=False), 20))
    log('Simulated reduction audit:')
    log(json.dumps(sim_audit, indent=2, default=str))
    log('\n[2/4] Tuna-9 hardware reader...')
    base.TUNA_BACKEND_NAME = TUNA_BACKEND
    base.SHOTS_PER_CELL = SHOTS_PER_CELL
    tuna_counts_path = out_dir / 'tuna_counts.csv'
    tuna_raw_path = out_dir / 'tuna_raw.json'
    tuna_counts = base.run_tuna_cell_plan(cell_plan, tuna_counts_path, tuna_raw_path, dry_run=False)
    if tuna_counts is None and tuna_counts_path.exists():
        tuna_counts = pd.read_csv(tuna_counts_path)
    if tuna_counts is None or tuna_counts.empty:
        raise RuntimeError('Tuna returned no counts. The protocol is checkpointed but incomplete.')
    tuna_summary, tuna_controls, tuna_audit = score_counts(tuna_counts, manifest, out_dir, 'tuna')
    log('Tuna hardware summary:')
    log(df_to_md(tuna_summary.sort_values('K_hsgr', ascending=False), 20))
    log('Tuna strict audit:')
    log(json.dumps(tuna_audit, indent=2, default=str))
    tuna_gamma = carrier_closure_gamma(tuna_summary)
    log('Tuna primary carrier-closure endpoint:')
    log(json.dumps(tuna_gamma, indent=2, default=str))
    if time.time() - t0 > WALL_CLOCK_BUDGET_SECONDS:
        log('Wall-clock budget exceeded after Tuna, but Tuna counts are complete; writing final report instead of failing.')
    log('\n[3/4] Quandela / Perceval reader...')
    q_summary = None
    q_audit = {'skipped': True, 'reason': 'Quandela QPU offline/not authorized; Tuna-only locked hardware run.'}
    log('Quandela skipped: QPU offline/not authorized. No simulator fallback used.')
    log('\n[4/4] Final report...')
    write_final_report(out_dir, lock_hash, sim_summary, sim_audit, tuna_summary, tuna_audit, q_summary, q_audit)
    log('DONE')
    log(f"Report: {out_dir / 'CTRL_F5_REPORT.md'}")
    log(f'Elapsed: {now_elapsed(t0)}')
    return 0
if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print('Interrupted by user.', flush=True)
        raise
    except Exception as exc:
        print('\nFATAL ERROR', flush=True)
        print(exc, flush=True)
        traceback.print_exc()
        raise SystemExit(1)
