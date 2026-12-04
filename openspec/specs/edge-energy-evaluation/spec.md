# edge-energy-evaluation Specification

## Purpose

Defines how node energy is evaluated for paper 3 (E9, thesis 5.4). Per-stage costs are measured on the Raspberry Pi 4 with an inline USB power meter. Per-method energy comes from an additive model over the stream cost ledgers, the model is checked against measured end-to-end runs, and the result is reported next to macro-F1, real-time capability and node lifetime.

## Requirements

### Requirement: Measured per-stage cost net of idle
Per-stage energy SHALL be the mean node power during a fixed-duration phase minus the mean idle power of the same session, times the phase duration, divided by the operations done. Each phase SHALL be trimmed at both edges and aligned to the meter trace by the measured clock offset.

#### Scenario: Stage table
- **WHEN** the stage table is built from a session
- **THEN** each stage row gives J/op mean ± std over the valid repeats, the op unit, the session's idle power, and the session id (jobs, cap)

### Requirement: Throttle-checked phases
A phase SHALL be excluded when a current throttle or undervoltage condition is set at either edge, or a sticky "has occurred" condition appears during it. The report SHALL state the count of excluded phases per session.

#### Scenario: Clean sessions
- **WHEN** a session has no current or new throttle flags
- **THEN** all its phases are valid and the report states 0 excluded phases

### Requirement: Additive per-method energy model
The J/segment of a method SHALL be the measured end-to-end source cost per segment, plus its extra train-mode forward passes, backward passes and events from the stream cost ledgers, each priced at the measured per-window or per-event cost. No MAC-based estimate SHALL be used for joules.

#### Scenario: Source method
- **WHEN** the model prices `source`
- **THEN** its J/segment equals the measured end-to-end source cost, with zero added cost

#### Scenario: Ledger-driven method
- **WHEN** a method's ledger has more forward passes per window than 1 or a non-zero backward count
- **THEN** its added J/segment is the extra passes per window times active windows per segment, times the measured train-mode cost per window

### Requirement: Model checked against measured end-to-end runs
Before the per-method table is reported, the composed stage sum (gate on every raw window, features on every selected window, forward on every active window) SHALL be compared with the measured end-to-end J/segment for every session and cap. The report SHALL give the relative error.

#### Scenario: Two window budgets
- **WHEN** the check runs on cap 1000 and cap 110 sessions
- **THEN** it reports predicted J/segment, measured J/segment and relative error per session, and flags any error above 10%

### Requirement: Energy reported with accuracy
Each method's J/segment and extra J over source SHALL be reported next to its target and prefix vote macro-F1 from Phases 5 and 6, on the same streams, with the Phase 6 post-hoc status kept as the Phase 6 report states it.

#### Scenario: Energy–F1 table
- **WHEN** the per-method table is built
- **THEN** each row gives method, phase, J/segment, extra J over source, extra percent, and mean target and prefix vote F1 per target condition

### Requirement: Real-time capability statement
The report SHALL give the real-time factor (wall time / signal time) per session and cap. It SHALL state the floor set by the gate alone at the recorder's full sample rate, and whether the node keeps up in real time.

#### Scenario: Gate floor
- **WHEN** the gate throughput is measured
- **THEN** the report gives raw windows per segment / gate throughput / segment duration as the minimum real-time factor, independent of the window cap

### Requirement: Node lifetime under stated assumptions
Node lifetime SHALL be computed from a stated battery energy and a stated sensing period: one segment processed per period, and idle power for the rest. The period SHALL be no shorter than the processing time of one segment.

#### Scenario: Lifetime row
- **WHEN** lifetime is reported for a method
- **THEN** it states battery Wh, the period, the per-segment energy used, and the lifetime in hours
