# Proposal

## Why

E9 measured what each pipeline stage costs on the node, but not what each adaptation method costs. Three valid FNB58 sessions on the Raspberry Pi 4 (2026-12-01_1217 with 4 jobs, 2026-12-01_1356 with 1 job, 2026-12-04_1212 with cap 110) give J/op for:
- the gate: 99 µJ per window;
- WPD features: 20.4 mJ per window;
- CNN forward: 1.38 mJ per window with torch, 0.77 mJ with ONNX;
- BN update: 0.39 J per chunk;
- guarded refresh: 1.54 J per event;
- TENT step: 0.89 J per chunk;
- end-to-end source pipeline: 46.8 J per 2-s segment at cap 1000 and 7.44 J at cap 110.

The adaptation methods were not run on the Pi. Their pass and event counts sit in the Phase 5/6 cost ledgers. The clean replay files have no drift, so `gated_continuous` triggered 0 updates on the Pi.

The paper's objective is macro-F1 **and** node energy. It needs a per-method J/segment next to the F1 gains, and that number must rest on a checked model, not on MAC estimates. The additive model (measured J/op × ledger counts) predicts:
- 45.1 J/segment against 46.8 J measured at cap 1000 (−3.6%);
- 7.54 J/segment against 7.44 J measured at cap 110 (+1.3%).

That is accurate enough to report. The submission deadline is 2027-01-20.

This change serves **RQ3** ("what event-triggered label-free adaptation adds, *at what cost*"), experiment **E9 (edge energy)**. Results feed **thesis section 5.4**.

## What Changes

- **New notebook** `notebooks/paper3-label-free-adaptation/10_Edge_Energy.ipynb`. It reads only E9 results and the Phase 5/6 outputs. It does no new Pi runs and does not retrain.
  - **Stage table:** J/op mean ± std per stage and session; idle power; throughput and real-time factor; the share of segment energy per stage (gate, features, forward).
  - **Additive-model check:** predicted vs measured end-to-end J/segment at cap 1000 and cap 110 for both job counts, with the relative error.
  - **Per-method table:** J/segment and its extra cost over `source` for every Phase 5 and Phase 6 method (source, triggered, continuous, periodic, tent, pl, vote_pl, vote_pl_head, balanced, gated_continuous, gated_balanced). Costs are composed from the ledger counts and measured J/op, and shown next to the methods' target and prefix vote F1 (an energy–F1 table plus one figure).
  - **Budget and real time:** J/segment and real-time factor against the window cap (1000, 110). This states the gate floor: the Pi 4 needs ≥ 1.56× real time for the gate alone on a 60 MS/s stream.
  - **Node lifetime** for a stated battery and sensing period, as a function of J/segment.
- **Outputs:** `results/paper3/e9/` gets `stage_energy.csv`, `model_check.csv`, `method_energy.csv` and `energy_f1.png`.
- **Docs:**
  - `openspec/config.yaml` context: "RPi 5 + Jetson" becomes "Raspberry Pi 4 (Jetson out of scope)";
  - NOTES "Next session" hardware item marked done, with an E9 outcome section;
  - README gets a Phase 7 (E9) section.

### Out of scope
- New Pi sessions (drifted replay files, gradient-method end-to-end runs), Jetson, the multimeter cross-check of the FNB58.
- Avoided false alarms: the E5-lite gate did not separate unknown drones (RQ4 answer "no"), so there is nothing to price.
- Optimising the pipeline for real time (a cheaper gate, decimation, ONNX features). Noted as future work.

## Capabilities

### New Capabilities
- `edge-energy-evaluation`: the E9 protocol. Measured per-stage J/op on the node, net of idle and with throttle-checked phases. An additive per-method energy model built from the stream cost ledgers, checked against measured end-to-end runs. The per-method energy–F1 report, the real-time and window-budget statement, and node lifetime.

### Modified Capabilities
(none: the bench and analysis tools already exist; the stream runner and ledgers are unchanged)

## Impact

- **Code:** none in `src/` (reuses `rfml_uav.utils.e9_energy.analyse` output CSVs). One new notebook.
- **Data:** reads `results/paper3/e9/e9_*.csv`, `marks_*.jsonl`, `phase5/cost_ledger.csv`, `phase5/stream_e3.csv`, `phase6/cost.csv`, `phase6/gated_e3.csv` and stream lengths from `phase5/streams/`; writes to `results/paper3/e9/`.
- **Compute:** seconds.
- **Paper:** thesis 5.4 gets a measured per-method energy table. The Phase 6 claim "+19 pp on gain steps at ≈ 3% extra compute" becomes a figure in joules.
