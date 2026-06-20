# hsgr-cmv-b7-carrier-closure

Code-only repository for the current HSGR CMV-B7 carrier-closure paper.

## Layout

The experimental runners are kept at the repository root because each file is a standalone paper runner with its own output directory.

`cmv_b7_tuna_block2048.py` runs the 2048-shot CMV-B7 Tuna-9 block.

`cmv_b7_tuna_highcount.py` runs the 6144-shot CMV-B7 Tuna-9 high-count block.

`one_shot_epitope_retrieval_tuna9.py` runs the one-shot RPH/B7 retrieval experiment.

`one_click_real_tuna9.py` runs the implemented-history feature-map stress and Tuna-9 reader.

`one_click_qi_quandela.py` runs the feature-map stress with Quantum Inspire and Quandela adapters.

`photonic_wave_particle_decompression_chunk_A.py` and `photonic_wave_particle_decompression_chunk_B.py` run the two photonic wave-particle decompression chunks.

`quandela_hom_history_distinguishability.py` runs the HOM history-distinguishability test.

`local_null_causal_decompression_ibm.py` runs the IBM local-null causal decompression test.

`born_lock_claim_grade_ibm.py` runs the IBM Born-lock holonomy screen.

`figures/make_figures.py` regenerates the paper figures from the ledger files in `data/`.

## Run

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Generate figures:

```bash
python run_all.py figures
```

List experiments:

```bash
python run_all.py list
```

Run a group:

```bash
python run_all.py cmv
python run_all.py qml
python run_all.py photonic
python run_all.py ibm
```

Run all live runners:

```bash
python run_all.py all
```

Hardware execution requires local backend access and environment tokens. Token fields in the code are intentionally empty.
