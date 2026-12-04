"""E9 energy benchmark, Pi side: fixed-duration phases of each pipeline stage, timestamped for the power trace.

Every phase loops one stage for --seconds and writes a mark (start/end unix time, op count, temperature,
throttling) to a JSONL file. The laptop logs node power with the FNB58 and `e9_energy` turns marks + trace into
J/op (differential over the idle phases). Run detached, so ssh stays idle during measurement:

    nohup python -m rfml_uav.utils.e9_bench --dat f1.dat f2.dat --out marks.jsonl > bench.log 2>&1 &

Stages (per-op unit):
  idle       sleep (baseline)                                 s
  gate       window power vs threshold (DC-removed variance)  window
  features   iq_wpd_features                                  window
  forward    CNN forward, batch M, torch                      window
  onnx       CNN forward, batch M, onnxruntime (--onnx only)  window
  bn_update  train-mode forward on one chunk (continuous / gated-continuous update)   update
  refresh    guarded BN refresh on the B-window buffer (triggered event)              event
  tent       forward + backward + Adam step on one chunk (TENT update)                update
  e2e_<m>    whole pipeline over all --dat files as one stream, method m              segment (one recording)
"""
import argparse
import concurrent.futures
import copy
import json
import os
import platform
import socket
import subprocess
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from dotenv import load_dotenv

from rfml_uav.adapt.baselines import _bn_layers
from rfml_uav.adapt.stream import HP, conv_bns, energy, refresh, run_stream
from rfml_uav.data.normalise import centre, noise_mean, stream_normalise
from rfml_uav.data.wavelets import iq_wpd_features
from rfml_uav.drone_detect.dataset import DRONES, FS_HZ, read, select_windows
from rfml_uav.nn.models import get_model

WINDOW, BETA, K_WARM = 4000, 0.01, 50  # Phase 1 window, Phase 4 stream estimator
COMPONENTS = ["gate", "features", "forward", "onnx", "bn_update", "refresh", "tent"]


def _quiet():
    warnings.filterwarnings("ignore")  # pywt: level 6 is deep for 4000 samples (same as Phase 1)


def _sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None  # not a Pi (dry run on the laptop)


def _read(path):
    try:
        with open(path) as fh:
            return fh.read().strip()
    except OSError:
        return None


def node_state():
    t = _read("/sys/class/thermal/thermal_zone0/temp")
    f = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq")
    return {"temp_c": None if t is None else int(t) / 1000, "throttled": _sh(["vcgencmd", "get_throttled"]),
            "freq_mhz": None if f is None else int(f) / 1000}


def feats(windows, pool):
    if pool is None:
        return np.stack([iq_wpd_features(w) for w in windows])
    return np.stack(list(pool.map(iq_wpd_features, windows, chunksize=32)))


def load_hparams(paths):
    hp = {}
    for p in paths:
        if os.path.exists(p):
            with open(p) as fh:
                hp.update(json.load(fh)["methods"])
    return hp


def stream_inputs(xs, cap, pool):
    """Recordings -> one time-ordered stream: (centred X, active, drift, n windows). Same steps as Phases 1 and 4."""
    X, act = [], []
    for x in xs:
        a, nz, _ = select_windows(x, size=WINDOW, cap=cap)
        starts = np.concatenate([a, nz])
        order = np.argsort(starts, kind="stable")
        X.append(feats([x[s:s + WINDOW] for s in starts[order]], pool))
        act.append(np.r_[np.ones(len(a), bool), np.zeros(len(nz), bool)][order])
    X, act = np.concatenate(X), np.concatenate(act)
    Xn, valid, drift = stream_normalise(X, ~act, beta=BETA, k=K_WARM, return_drift=True)
    return Xn, act & valid, drift, len(X)


def main():
    load_dotenv()
    data = os.getenv("DATA_PATH", ".")
    p3 = os.path.join(data, "results/paper3")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dat", nargs="+", required=True, help="DroneDetect .dat files to replay (<= 4: page cache)")
    ap.add_argument("--ckpt", default=os.path.join(data, "checkpoints/paper3/noisenorm/active_linear_s0_f0.pt"))
    ap.add_argument("--onnx", help="exported ONNX of the same checkpoint (adds the onnx stage)")
    ap.add_argument("--hparams", nargs="*", default=[os.path.join(p3, "phase5/stream_hparams.json"),
                                                     os.path.join(p3, "phase6/hparams.json")])
    ap.add_argument("--out", default="marks.jsonl")
    ap.add_argument("--stages", nargs="+", default=COMPONENTS)
    ap.add_argument("--methods", nargs="*", default=["source", "gated_continuous"], help="e2e methods")
    ap.add_argument("--seconds", type=float, default=60, help="duration of every phase")
    ap.add_argument("--gap", type=float, default=10, help="sleep between phases (trace settles)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4, help="torch threads")
    ap.add_argument("--jobs", type=int, default=1, help="feature worker processes (1 = in-process)")
    ap.add_argument("--cap", type=int, default=1000, help="active/noise windows per recording (Phase 1 budget)")
    args = ap.parse_args()
    if args.cap * len(args.dat) <= K_WARM:  # stream_normalise warm-up eats the first K_WARM noise windows
        ap.error(f"--cap {args.cap} x {len(args.dat)} recordings leaves no windows after the {K_WARM}-window warm-up")

    _quiet()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    pool = (concurrent.futures.ProcessPoolExecutor(args.jobs, initializer=_quiet) if args.jobs > 1 else None)
    hps = load_hparams(args.hparams)

    model = get_model("CNN", input_dim=256, n_classes=len(DRONES), linear_tail=True)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu"))
    model.eval()

    # --- setup (not measured): warm the page cache, build stage inputs from the first recording ---
    xs = [read(p) for p in args.dat]
    for x in xs:
        for b in range(0, len(x), 1 << 24):
            np.asarray(x[b:b + (1 << 24)]).sum()
    seg_s = sum(len(x) for x in xs) / FS_HZ
    x0 = xs[0]
    a, nz, _ = select_windows(x0, size=WINDOW, cap=args.cap)
    assert len(a) and len(nz), "first recording needs active and noise windows"
    wins = [np.asarray(x0[s:s + WINDOW]) for s in a[:256]]
    Xf = feats([x0[s:s + WINDOW] for s in a], pool)
    Xc = torch.as_tensor(centre(Xf, noise_mean(feats([x0[s:s + WINDOW] for s in nz[:K_WARM]], pool)))).unsqueeze(1)
    hp = {**HP, **hps.get("gated_continuous", {})}
    M, B = hp["M"], hp["B"]
    Xb = Xc[np.arange(M) % len(Xc)]
    Xbuf = Xc[np.arange(B) % len(Xc)]
    with torch.no_grad():
        # ponytail: gate calibration = source energies on the replayed active windows. Cost-only, F1 is not
        # evaluated on the Pi; copy the notebook's CLEAN-validation energies if gate rates must match exactly.
        calib = energy(model(Xc[np.arange(max(len(Xc), 2 * M)) % len(Xc)])).numpy()
    blk = np.asarray(x0[:min(2500, len(x0) // WINDOW) * WINDOW]).reshape(-1, WINDOW)
    thr = np.percentile(np.var(blk, axis=1), 10) * 10 ** 0.6  # floor + 6 dB, as select_windows

    m_bn = copy.deepcopy(model)
    m_ref = copy.deepcopy(model)
    src_conv = [(bn.running_mean.clone(), bn.running_var.clone()) for bn in conv_bns(model)]
    votes = np.arange(B) % len(DRONES)
    m_tent = copy.deepcopy(model)
    for p in m_tent.parameters():
        p.requires_grad_(False)
    tparams = [p for bn in _bn_layers(m_tent) for p in (bn.weight, bn.bias) if p is not None]
    for p in tparams:
        p.requires_grad_(True)
    opt = torch.optim.Adam(tparams, lr=hps.get("tent", {}).get("lr", HP["lr"]))
    sess = None
    if args.onnx:
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = args.threads
        sess = ort.InferenceSession(args.onnx, so)
        Xb_np = Xb.numpy()

    def bn_update():
        m_bn.train()
        with torch.no_grad():
            m_bn(Xb)
        m_bn.eval()

    def tent():
        m_tent.train()
        out = m_tent(Xb)
        loss = -(F.softmax(out, 1) * F.log_softmax(out, 1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        m_tent.eval()

    def forward():
        with torch.no_grad():
            model(Xb)

    stage_fn = {  # name -> (one call, ops per call, unit)
        "gate": (lambda: np.var(blk, axis=1) >= thr, len(blk), "window"),
        "features": (lambda: feats(wins, pool), len(wins), "window"),
        "forward": (forward, M, "window"),
        "onnx": (lambda: sess.run(None, {"input": Xb_np}), M, "window"),
        "bn_update": (bn_update, 1, "update"),
        "refresh": (lambda: refresh(m_ref, src_conv, Xbuf, votes, hp["D"], hp["lam"]), 1, "event"),
        "tent": (tent, 1, "update"),
    }
    for s in args.stages:  # warm-up (first-call allocation / kernel selection) stays out of the phases
        if s in stage_fn and (s != "onnx" or sess is not None):
            stage_fn[s][0]()

    def e2e(method):
        """Full pipeline over all recordings, repeated until --seconds; ops = recordings processed."""
        h = {**HP, **hps.get(method, {})}
        n = act = upd = win = 0
        t = time.time()
        while n == 0 or time.time() - t < args.seconds:
            Xn, a_, d_, nw = stream_inputs(xs, args.cap, pool)
            o = run_stream(model, torch.as_tensor(Xn).unsqueeze(1), a_, method, h, calib, drift=d_)
            n, act, upd, win = n + len(xs), act + int(a_.sum()), upd + o["cost"]["updates"], win + nw
        wall = time.time() - t
        return n, "segment", {"windows": win, "active": act, "updates": upd, "segment_s": seg_s / len(xs),
                              "rt_factor": wall / (seg_s * n / len(xs))}

    meta = {"kind": "meta", "host": socket.gethostname(), "platform": platform.platform(),
            "torch": torch.__version__, "threads": args.threads, "jobs": args.jobs, "cap": args.cap,
            "ckpt": args.ckpt, "onnx": args.onnx, "dat": args.dat, "M": M, "B": B, "hp_gated": hp,
            "governor": _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
            "arm_clock": _sh(["vcgencmd", "measure_clock", "arm"]), "seconds": args.seconds, "start": time.time()}
    plan = (["idle"] + [s for s in args.stages if s != "onnx" or sess is not None]
            + [f"e2e_{m}" for m in args.methods]) * args.repeats + ["idle"]
    print(f"{len(plan)} phases, ~{len(plan) * (args.seconds + args.gap) / 60:.0f} min", flush=True)

    with open(args.out, "a") as fh:
        fh.write(json.dumps(meta) + "\n")
        for i, stage in enumerate(plan):
            time.sleep(args.gap)
            s0 = node_state()
            t0 = time.time()
            extra = {}
            if stage == "idle":
                time.sleep(args.seconds)
                ops, unit = args.seconds, "s"
            elif stage.startswith("e2e_"):
                ops, unit, extra = e2e(stage[4:])
            else:
                fn, per, unit = stage_fn[stage]
                calls = 0
                while calls == 0 or time.time() - t0 < args.seconds:
                    fn()
                    calls += 1
                ops = calls * per
            t1 = time.time()
            rec = {"kind": "phase", "i": i, "stage": stage, "t0": t0, "t1": t1, "ops": ops, "unit": unit,
                   "before": s0, "after": node_state(), **extra}
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
            print(f"[{i + 1}/{len(plan)}] {stage}: {ops} {unit} in {t1 - t0:.1f} s, "
                  f"{rec['after']['temp_c']} C, {rec['after']['throttled']}", flush=True)
    if pool is not None:
        pool.shutdown()
    print("done", flush=True)


if __name__ == "__main__":
    main()
