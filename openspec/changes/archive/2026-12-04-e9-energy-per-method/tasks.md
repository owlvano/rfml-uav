# Tasks

## 1. Stage table and model check

- [x] 1.1 Create `notebooks/paper3-label-free-adaptation/10_Edge_Energy.ipynb`. Load the three valid session CSVs plus their marks (for gate throughput), and build the stage table: J/op mean ± std, unit, idle W, excluded phases per session, session id (jobs, cap). Write `results/paper3/e9/stage_energy.csv`. Verify: gate ≈ 99 µJ/window in all 3 sessions, features ≈ 20 mJ, 0 excluded phases.
- [x] 1.2 Add the additive-model check: gate × 30,000 + features × selected windows + forward × active windows per segment, against measured e2e J/segment for each session and cap. Write `model_check.csv`. Verify: relative error ≈ −3.6% (cap 1000, jobs 4) and +1.3% (cap 110), none above 10%.
- [x] 1.3 Add the real-time cell: the gate floor (≥ 1.56) and the measured rt_factor per session and cap. Verify: the floor is identical across sessions within 2%.

## 2. Per-method energy

- [x] 2.1 Derive active windows per segment from `phase5/streams` rows and `phase1/features.npz` `rec_id`, and print it next to the bench value (933.5 at cap 1000). Verify: the stream value is printed and finite.
- [x] 2.2 Compose J/segment per method from `phase5/cost_ledger.csv` and `phase6/cost.csv`, with e_tf = bn_update/M and e_b = tent/M − e_tf, linear ± propagation, and the time-based rt_factor. Include a refresh/B sensitivity row. Write `method_energy.csv`. Verify: `source` adds 0 J, and the continuous and tent extras equal the hand calculation in a printed assert.
- [x] 2.3 Join vote F1 (target, prefix) from `phase5/stream_e3.csv` and `phase6/gated_e3.csv`, and plot extra J/segment against target ΔF1 over source for gain 3, awgn 3 and tilt 4. Save `energy_f1.png`. Verify: every ledger method has an F1 row, and the figure file exists.
- [x] 2.4 Add the lifetime table: 37 Wh, T ∈ {60, 300} s, T ≥ segment processing time, assumptions printed in the caption. Verify: the lifetime for `source` at T = 60 s matches the hand formula in an assert.

## 3. Docs

- [x] 3.1 Add a Phase 7 (E9) section to `notebooks/paper3-label-free-adaptation/README.md` (inputs, outputs, how to rerun a session with `e9_session.sh`) and an E9 outcome section to `NOTES.md`; mark the hardware item in "Next session" done. Verify: README links `docs/e9-runbook.md`.
- [x] 3.2 Update the `openspec/config.yaml` context: "E9 energy on RPi 5 + Jetson" becomes "E9 energy on Raspberry Pi 4 (Jetson out of scope)". Verify: `openspec validate e9-energy-per-method --strict` passes.

## Workflow follow-up

- Review the notebook outputs, then archive the change, commit and push.
- Back up `results/paper3/e9` to the KINGSTON drive as for Phase 6, only after the user confirms writing to it (it holds the dissertation recordings).
- After the review: remove `/etc/sudoers.d/010-rfmlpi` on the Pi, put the friend's SD card back and return the Pi.
