# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

RFML-UAV: PhD-level research repo for radio-frequency machine learning applied to UAV (drone) signal
detection and identification. Two ongoing research papers live side by side here:

- **paper1-uav-identification**: RF fingerprinting + deep learning (CNN/RNN) classification of drone
  identity from spectral features (PSD/STFT/Wavelets). Published: MoMLeT-2025 (CEUR Vol. 4004).
- **paper2-cascade-detection-method**: burst-aware cascade signal-presence detector (energy → burst
  aggregation → cyclostationary analysis) for computationally cheap UAV RF detection.

Experiments are notebook-driven; the `src/rfml_uav` package holds the shared, reusable code that
every notebook imports from — no experiment should reimplement detection/model logic inline.

## Environment setup

Conda-managed. No test suite, linter, or CI configured in this repo.

```bash
conda env create -f requirements.yml
conda activate rfml-uav
pip install -e .                                    # installs src/rfml_uav as editable package
python -c "import rfml_uav; print(rfml_uav.__file__)"  # verify install
```

`.env` must define `DATA_PATH` (see `.env.sample`), pointing at a directory containing a `raw/`
subfolder with the extracted DroneRF `.csv` files (dataset: https://data.mendeley.com/datasets/f4c2b4n755/1).
Every notebook and script reads `DATA_PATH` via `python-dotenv` + `os.getenv("DATA_PATH")` — there is
no config file, this env var is the single source of truth for data location. Paper3 also reads
`DRONEDETECT_PATH`: the DroneDetect V2 folder (`CLEAN/ BLUE/ WIFI/ BOTH/` of 2-s `.dat` I/Q
recordings, 374 GB, kept on an external drive). Derived DroneDetect features/results go under
`DATA_PATH/results/paper3/phase1/`.

All experimentation happens in Jupyter notebooks under `notebooks/`; there are no CLI entry points
or scripts to "run the pipeline" beyond executing notebooks in order.

## Data flow (matters for understanding any notebook)

`data/drone-rf/` (fully gitignored, see `.gitignore`) holds pipeline stages as sibling directories,
populated by running `notebooks/data-processing/*.ipynb` in numeric order:

```
raw/ → (1_Data_Processing_Chunking) → chunked/ (.npz, per UAV BUI + segment)
                                     → (2_Data_Processing_{PSD,STFT,Wavelets}) → PSD/ STFT/ Wavelets/
chunked/ → (3_Data_Balancing) → balanced/
```

`chunked/{bui}{L|H}_{n}.npz` holds chunks under positional key `arr_0` plus `starts` (window start
sample index, ascending). The Wavelets notebook also writes `Wavelets/features.npz` (`X, bui, n,
chunk_idx, start, is_dup`): the per-chunk provenance needed for recording-level splits (paper3).

Paper2's cascade detector notebook consumes `chunked/` directly (raw-ish signal chunks), not the
feature-transformed PSD/STFT/Wavelet directories — those are inputs to paper1's classifiers instead.

`archived/` holds the original `.rar` dataset archives; `utils/extract_dataset.py` and
`utils/flatten_file_structure.py` are one-off scripts (not a package API) for unpacking DroneRF's
nested archive structure into `raw/`.

## Package architecture (`src/rfml_uav`)

- **`drone_rf/consts.py`** — DroneRF dataset constants: `BUI_dict`/`BUI` (5-digit Binary UAV
  Identifier codes mapping to {Background, Bebop, AR, Phantom} drones), `FS_HZ`/`FS_MHZ` (80 MHz
  sample rate), FFT params (`M`, `Q`). This is the canonical BUI→drone-name mapping; every notebook
  that labels data by drone type imports from here rather than hardcoding BUI strings.
- **`drone_rf/utils.py`** — label derivation from BUI: `get_binary_label` (signal-present vs.
  background, for paper2), `get_class_label` (4-class drone identity, for paper1),
  `get_segment_count` (per-BUI segment counts — irregular, e.g. `10111` has 18 not 21),
  `get_input_dim` (expected feature-vector length per representation: PSD=2048, STFT=100,
  Wavelets=256).
- **`drone_detect/dataset.py`** — DroneDetect V2 (7 drones, 60 MS/s complex I/Q, 2.4375 GHz):
  `inventory(root)` (one row per recording; folder = label, since `MP1`/`MP2` files are prefixed
  `MA1`/`MAV`; `rec_id` unique across subsets), `read(path)` (complex64 memmap, actual length),
  `select_windows` (non-overlapping 4000-sample windows, DC-removed power vs 10th-percentile floor →
  active / noise-only starts capped per recording, plus uncapped active fraction). No Background class in this dataset.
  `load_data.py` is the dataset authors' demo script, not an API.
- **`signal_detection/methods.py`** — the three detector primitives used standalone or as cascade
  stages: `energy_detector` (mean squared amplitude), `wavelet_detector` (DWT coefficient energy),
  `cyclo_detector` (blind spectral correlation function / cyclostationary detector — no prior
  knowledge of modulation params assumed).
- **`signal_detection/cascade.py`** — `cascade_detector`: orchestrates the paper2 pipeline —
  cheap `energy_detector` screens every chunk, `aggregate_bursts` groups consecutive detections into
  duration-constrained bursts (`min_burst_len`), then `cyclo_detector` runs *only* on burst regions
  (the computational-savings mechanism the paper evaluates). Pass `return_meta=True` to get
  per-burst scores/timings for the cascade selectivity analysis in the notebook.
- **`nn/models.py`** — `get_model(name, input_dim, n_classes, **kwargs)` factory dispatching to `"CNN"` or
  `"RNN"` (kwargs reach the model, e.g. `linear_tail=True`); this is the only intended entry point notebooks use to construct paper1 models (avoid
  instantiating `CNN`/`RNN` directly in notebooks — go through the factory so architecture swaps
  stay a one-line change).
- **`nn/cnn.py`** / **`nn/rnn.py`** — 1D-CNN and 2-layer-LSTM classifiers over spectral feature
  vectors, both returning 4-class **logits** (background/Bebop/AR/Phantom via `get_class_label`);
  softmax is applied only at inference / in `utils/export_onnx.py` (ONNX output `probs`). Published
  MoMLeT-2025 numbers come from tag `momlet-2025` (softmax-before-CE, chunk split).
  `CNN(..., linear_tail=True)` drops `bn7`/`prelu4` so logits come straight from `fc4`; the default
  keeps the old architecture and checkpoint compatibility.
- **`nn/train.py`** — `train_best_val` (Adam + CE, keeps the epoch with best val macro-F1) and
  `predict_logits`: the shared training loop for paper3 notebooks.
- **`data/chunking.py`** — `flag_duplicates(starts, chunk_size)`: marks windows overlapping the last
  kept window of the same recording by >50% (L/H offset near-duplicates).
- **`data/wavelets.py`** — `wpd_features` (dmey level-6 wavelet packet, RMS+STD per node = 128 per real
  channel; used by the DroneRF Wavelets notebook) and `iq_wpd_features` (complex window → DC removed,
  unit power, WPD(I) ‖ WPD(Q) = 256).
- **`data/normalise.py`** — receiver-noise normalisation (thesis 3.2), centring only: `noise_mean`, `centre`,
  `session_normalise(X, rec_id, is_noise)` (per-recording noise mean) and `stream_normalise` (EMA over
  noise windows, no look-ahead, k-window warm-up; `return_drift=True` adds the per-window noise-floor drift
  ‖μ_i − μ_0‖₁/‖μ_0‖₁ against the warm-up mean, the receiver gate's input). Same transform at training and test time; no division by
  the noise std (rejected: it inflates features under gain steps).
- **`data/impairments.py`** — `impair(x, kind, severity, rng)`: shift-B receiver impairments (`awgn`,
  `gain`, `tilt`, `adc`) × severities 1–3 (+4 escalation) on real or complex windows; severity 0 =
  identity; seed `default_rng([seed, KIND_ID[kind], severity, row_id])` for per-row determinism.
- **`adapt/baselines.py`** — label-free adaptation baselines `adabn`, `tent`, `pseudo_label`:
  `(model, X, **hp) -> (adapted copy, info)`; no label argument, source untouched, `info` = forward/backward
  passes per window + updated-param count (E3; reused by the OG-TCST stream harness).
- **`adapt/stream.py`** — `run_stream(model, X, active, method, hp, calib, seed)`: the chunked prequential
  stream runner (thesis 3.3; no label argument). Per chunk: predict → energy gate (calibration quantile,
  re-anchored after refreshes) → sliding vote over W → buffer → energy drift trigger → adapt. Methods in `METHODS`:
  `source`, `triggered` (guarded BN refresh: full if buffer votes cover ≥ D classes, else conv-BN λ-blend),
  `continuous`, `periodic`, `tent`, `pl`, `vote_pl`, `vote_pl_head`. Returns pred/vote/energy/known + `cost`
  (window-passes, events, refreshes, changed counts). Self-check: `python -m rfml_uav.adapt.stream`.
  Phase 6 (optional `drift` argument): `balanced` (continuous AdaBN on a per-vote-class FIFO buffer, Bc per class,
  updates only when ≥ D classes are half full), `gated_continuous` / `gated_balanced` (only while the receiver gate
  is ON: drift > φ_on, OFF below h·φ_on restores the source BN statistics).
- **`eval/splits.py`** — `make_splits(y, groups, mode)`: K outer test folds + val carved from train;
  `mode="recording"` groups by `f"{bui}_{n}"` (leakage-free), `mode="chunk"` is the legacy paper-1 split.
  `undersample(idx, y, seed)`: the paper-3 class balancing (every class down to the smallest).
- **`eval/metrics.py`** — `classification_report_dict`: accuracy, macro-F1, per-class P/R/F1,
  confusion matrix, max-softmax confidence split by correct/wrong.
- **`utils/e9_bench.py`** / **`utils/e9_energy.py`** — E9 energy on the Pi 4: the bench runs every pipeline stage
  (gate, WPD, forward, BN update, refresh, TENT, end-to-end stream per method) for fixed-duration phases and writes
  timestamped marks; the analysis aligns the FNB58 trace and gives J/op net of idle. Procedure: `docs/e9-runbook.md`.
  `utils/e9_session.sh` runs one whole session from the PC (logger, Pi bench, analysis).
- **`eval/stats.py`** — `paired_test(a, b)`: paired mean diff over runs, 95% bootstrap CI, Wilcoxon p
  (the significance test every paper3 table reports).

There is no top-level package API exposed in `rfml_uav/__init__.py` (it's empty) — everything is
imported from its submodule directly, e.g. `from rfml_uav.signal_detection.cascade import cascade_detector`.

## Working in notebooks

- Reproduce results by running notebooks in their numeric/dated prefix order within each directory.
- `notebooks/paper2-cascade-detection-method/review-1/` and `review-2/` hold review-round scratch
  notebooks (stress tests, timing analysis) — treat as working notes tied to specific PR/review
  rounds, not the canonical pipeline.
- When adding detection logic or model code referenced from more than one notebook, put it in
  `src/rfml_uav` and import it — don't duplicate implementations across notebooks.
