"""E9 energy analysis, laptop side: FNB58 trace + e9_bench marks -> J/op per stage (differential over idle).

    python -m rfml_uav.utils.e9_energy power.txt marks.jsonl --offset 0.012 --battery-wh 37 --out e9.csv
    python -m rfml_uav.utils.e9_energy --selftest

power.txt: fnirsi_logger.py output (space-separated, epoch timestamp, voltage_V, current_A; .gz ok).
--offset: Pi clock minus laptop clock, seconds (measured at session start, see docs/e9-runbook.md).
Per phase: mean power over [t0 + trim, t1 - trim]; net = mean - idle mean (all idle phases);
J/op = net * phase duration / ops. A phase is invalid if throttling was flagged before or after it.
"""
import argparse
import json

import numpy as np
import pandas as pd


def load_power(path):
    df = pd.read_csv(path, sep=r"\s+")
    return df["timestamp"].to_numpy(float), (df["voltage_V"] * df["current_A"]).to_numpy(float)


def load_marks(path):
    with open(path) as fh:
        recs = [json.loads(line) for line in fh if line.strip()]
    return [r for r in recs if r["kind"] == "phase"]


def _bits(state):
    s = state.get("throttled")
    return None if s is None else int(s.split("=")[1], 16)


def _ok(before, after):
    """Valid unless a current-condition bit (0xF: undervoltage, capped, throttled, soft limit) is set at either
    edge, or a sticky "has occurred" bit (0xF0000) appears during the phase. A sticky bit set earlier (e.g. during
    bench setup) does not invalidate later phases, but it hides new events of that kind: cross-check J/op against
    a clean session."""
    b, a = _bits(before), _bits(after)
    if b is None or a is None:
        return True
    return not (b & 0xF or a & 0xF or (a & ~b) & 0xF0000)


def analyse(t, p, marks, offset=0.0, trim=2.0, battery_wh=None):
    rows = []
    for m in marks:
        a, b = m["t0"] - offset + trim, m["t1"] - offset - trim
        sel = (t >= a) & (t <= b)
        rows.append({"i": m["i"], "stage": m["stage"], "unit": m["unit"], "ops": m["ops"],
                     "dur_s": m["t1"] - m["t0"], "n": int(sel.sum()), "P_W": p[sel].mean() if sel.any() else np.nan,
                     "temp_c": m["after"].get("temp_c"), "throttled": m["after"].get("throttled"),
                     "valid": _ok(m["before"], m["after"]) and sel.sum() >= 10,
                     **{k: m.get(k) for k in ("rt_factor", "segment_s", "updates", "active", "windows")}})
    df = pd.DataFrame(rows)
    idle = df[(df.stage == "idle") & df.valid]
    assert len(idle), "no valid idle phase"
    p_idle = idle.P_W.mean()
    df["net_W"] = df.P_W - p_idle
    df["J_per_op"] = df.net_W * df.dur_s / df.ops
    df.loc[df.stage == "idle", "J_per_op"] = np.nan
    if battery_wh:  # node lifetime: busy = always running this stage; rt = duty-cycled, only if it keeps up
        df["life_busy_h"] = battery_wh / df.P_W
        rt = df.rt_factor.astype(float)
        df["life_rt_h"] = np.where(rt <= 1, battery_wh / (p_idle + df.J_per_op / df.segment_s.astype(float)), np.nan)
    return df, p_idle, (idle.P_W.iloc[0], idle.P_W.iloc[-1])


def summary(df):
    v = df[df.valid & (df.stage != "idle")]
    cols = [c for c in ("P_W", "net_W", "J_per_op", "rt_factor", "life_busy_h", "life_rt_h") if c in v]
    return v.groupby(["stage", "unit"], sort=False)[cols].agg(["mean", "std"])


def _selftest():
    rng = np.random.default_rng(0)
    t = np.arange(0, 400, 0.01) + 1.7e9
    p = np.full(len(t), 2.7)
    plan = [("idle", 10, 70, 60, "s"), ("forward", 80, 140, 6000, "window"), ("refresh", 150, 210, 30, "event"),
            ("idle", 220, 280, 60, "s")]
    net = {"forward": 2.0, "refresh": 1.0}
    offset = 0.5  # Pi clock runs 0.5 s ahead of the laptop
    marks = []
    for i, (s, a, b, ops, u) in enumerate(plan):
        p[(t >= 1.7e9 + a) & (t < 1.7e9 + b)] += net.get(s, 0)
        marks.append({"i": i, "stage": s, "unit": u, "ops": ops, "t0": 1.7e9 + a + offset, "t1": 1.7e9 + b + offset,
                      "before": {"throttled": "throttled=0x0"}, "after": {"throttled": "throttled=0x0"}})
    p += rng.normal(0, 0.05, len(p))
    df, p_idle, _ = analyse(t, p, marks, offset=offset)
    j = df.set_index("stage").J_per_op
    assert abs(p_idle - 2.7) < 0.01 and abs(j["forward"] - 2.0 * 60 / 6000) < 1e-4 and abs(j["refresh"] - 2.0) < 0.02, j
    # a phase throttled at an edge, or with a sticky bit appearing during it, is invalid and leaves the summary
    marks[1]["after"]["throttled"] = "throttled=0x50005"
    df, _, _ = analyse(t, p, marks, offset=offset)
    assert not df.valid[1] and "forward" not in summary(df).index.get_level_values(0)
    marks[1]["after"]["throttled"] = "throttled=0x50000"
    assert not analyse(t, p, marks, offset=offset)[0].valid[1]
    # a sticky bit already set before the phase (one event during setup) leaves it valid
    for m in marks:
        m["before"]["throttled"] = m["after"]["throttled"] = "throttled=0x50000"
    assert analyse(t, p, marks, offset=offset)[0].valid.all()
    print("e9_energy self-check OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("power", nargs="?")
    ap.add_argument("marks", nargs="?")
    ap.add_argument("--offset", type=float, default=0.0, help="Pi clock minus laptop clock, s")
    ap.add_argument("--trim", type=float, default=2.0, help="s dropped at each phase edge")
    ap.add_argument("--battery-wh", type=float)
    ap.add_argument("--out", help="per-phase CSV")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return _selftest()
    t, p = load_power(args.power)
    df, p_idle, (i0, i1) = analyse(t, p, load_marks(args.marks), args.offset, args.trim, args.battery_wh)
    print(f"idle {p_idle:.3f} W (first {i0:.3f}, last {i1:.3f}); {(~df.valid).sum()} invalid phases")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary(df))
    if args.out:
        df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
