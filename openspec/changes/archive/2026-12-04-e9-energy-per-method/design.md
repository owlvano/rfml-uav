# Design

## Context

- **E9 outputs**, in `results/paper3/e9/`: per-phase CSVs from `rfml_uav.utils.e9_energy`, with stage, unit, ops, P_W, net_W, J_per_op, valid, rt_factor, windows, active and updates.
  - `e9_2026-12-01_1217`: 4 jobs, cap 1000, all stages.
  - `e9_2026-12-01_1356`: 1 job, cap 1000, all stages.
  - `e9_2026-12-04_1212`: 4 jobs, cap 110, gate and end-to-end only.
  - Failed sessions are in `e9/failed/` and are not read.
- **Bench op definitions** (`e9_bench.py`). One `bn_update` is a train-mode forward on M = 250 windows. One `refresh` is a guarded refresh on B = 1000 windows. One `tent` is forward, backward and an Adam step on M windows. The `e2e_<m>` stages cover gate, features, normalisation, forward and the stream runner, per 2-s recording.
- **Ledgers.**
  - `phase5/cost_ledger.csv`: forward and backward passes per active window, plus events, for 8 methods (mean over targets × models).
  - `phase6/cost.csv`: the same pass counts for balanced, gated_continuous, gated_balanced and the oracle.
  - Forward passes per window include the inference pass (1.0) and every train-mode pass of updates and refreshes.
- **Streams.** `phase5/streams/*.npz` `rows` index `phase1/features.npz`, which carries `rec_id`. Active windows per segment = active rows / distinct `rec_id` per stream.

## Goals / Non-Goals

**Goals:**
- One notebook that rebuilds every number from the CSVs in seconds, with no Pi needed.
- Prices that come from measurements only; MAC counts appear at most as a cross-reference.

**Non-Goals:**
- A new `src/` module. The composition is about ten lines of pandas used by one notebook, so it stays inline. Move it if a second consumer appears.
- Statistical tests on energy. The repeats agree to within 1–2%, so mean ± std is enough.

## Decisions

1. **Base = measured end-to-end source J/segment, not the stage sum.** The measured run already includes the stream runner, normalisation and Python overhead that the stage sum misses (a 3.6% gap at cap 1000). Methods add their deltas on top.
   - Alternative: build every method from the stage sum. Rejected because it would carry the 3.6% model error into every row.
2. **One train-mode forward price per window, e_tf = bn_update / M** (1.57 mJ). Refresh / B gives 1.545 mJ, 1.6% lower; it is shown as a sensitivity row instead of being priced separately.
   - Extra forward per window = ledger forward − 1, priced at e_tf. This covers updates, refreshes and the balanced buffer passes.
3. **Backward price e_b = tent / M − e_tf** (about 2.0 mJ per window, including the Adam step). It is used for tent, pl, vote_pl and vote_pl_head.
   - vote_pl_head only backpropagates the head, so the full-model price is an upper bound. Its backward count is 0.004 per window, so the bound changes nothing visible. This is stated in the table note.
4. **Active windows per segment from the Phase 5 streams** (rows / distinct `rec_id`), not from the 2 bench recordings. Both are reported. The stream value is the one that matches the ledger's "per active window" counts.
5. **Two sessions, two bases.** Results are reported for jobs 4 (main) and jobs 1 (sensitivity).
   - Session 2 had a sticky undervoltage bit (0x50000) set during setup, before any phase. It is reported as is, with that note, and its stage costs agree with session 1 within 2%.
6. **Uncertainty.** The std of each J/op over repeats is propagated linearly, assuming independence, into J/segment. It is shown as ±.
7. **Real time.**
   - Gate floor = 30,000 raw windows per segment / gate throughput / 2 s. Gate throughput = gate ops / phase duration from the marks.
   - The measured end-to-end `rt_factor` is reported per cap.
   - Method deltas add time e_time = Δops / measured stage throughput, the same composition as for energy, so each method row also carries an rt_factor.
8. **Lifetime.** A battery of 37 Wh (a 10,000 mAh, 3.7 V power bank) and sensing periods T ∈ {60, 300} s.
   - Formula: hours = Wh·3600 / (P_idle·T + E_seg net) / (3600 / T).
   - T must be at least the segment processing time.
   - These are assumptions, stated in the table caption, not a deployment claim.
9. **F1 source.** `phase5/stream_e3.csv` gives vote_f1 per target; `phase6/gated_e3.csv` gives vote_f1 and prefix_vote_f1. Values are strings of the form "mean ± std", parsed for the mean.
   - The figure plots extra J/segment against target ΔF1 over source, one point per method, for gain 3, awgn 3 and tilt 4.

## Risks / Trade-offs

- **[Ledger counts are means over targets × models]** → per-target cost is not needed. Events depend on drift, but the forward count is dominated by inference (1.0) except for continuous, tent, pl and balanced. The table notes that costs are stream means.
- **[Clean replay has no drift]**, so measured e2e for `gated_continuous` equals source. → The model, not the replay, provides its update cost, and the proposal states this.
- **[Features dominate (≈ 87% of the segment)]**, so method deltas look small. → The deltas are reported as absolute J and as a percentage of the source, and the features share is stated as the main lever (future work: cheaper features or ONNX).
- **[One device]** → stated as a limitation. Jetson is out of scope.

## Migration Plan

None. This is additive (a notebook, result files and docs).
