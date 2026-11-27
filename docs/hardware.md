# Hardware checklist

Two uses, different deadlines:

- **Paper 3 (E9 energy, submit 2027-01-20):** J/segment, J/update, node lifetime of the stream
  detector on a Raspberry Pi 4. Runs on **file replay** of DroneDetect `.dat` files: no SDR, no RF.
  Real cross-receiver (E8) is out of paper-3 scope (`openspec/config.yaml`).
- **Later (E8, thesis / next paper):** bladeRF on the Pi (edge detector), USRP on laptop/desktop
  (reference receiver). Paired captures give real receiver shift (complements the synthetic shift-B
  impairments in `rfml_uav.data.impairments`).

## Have

- [x] Raspberry Pi 4, 8 GB RAM (NOTES planned an RPi 5; Pi 4 is used instead, state it in the paper)
- [x] 5.1 V / 3 A USB-C PSU (official)
- [x] Kingston XS1000 1 TB SSD (USB 3.2 Gen2; ~350 MB/s cap on Pi 4)
- [x] bladeRF 2.0 micro (AD9361 2×2, 47 MHz–6 GHz, 61.44 MS/s, 10/38.4 MHz ref in)
- [x] USRP B200mini (AD9364 1×1, 70 MHz–6 GHz, 56 MS/s, 10 MHz + PPS in)
- [x] Telescopic antenna 7123-7 (40 MHz–6 GHz, SMA-male, 164–770 mm): bench/tests only

## Paper 3 (E9): bought

- [x] **FNIRSI FNB58, no-Bluetooth version** (USB-C inline power logger, PC link, CSV). Sits between
  the PSU and the Pi, so it measures the whole node (Pi + anything USB-powered from it). Energy =
  mean power over long runs, differential (detect minus idle). Display-only meters (e.g. KWS-2301C)
  don't qualify: no trace, coarse current steps on a 12 A shunt.
  - Linux logging: `baryluk/fnirsi-usb-power-data-logger` (~100 sps → CSV); vendor software is
    Windows-only. Check it writes a CSV before the first session.
  - Cross-check once against a multimeter on a steady load; report model, sample rate and accuracy.
- [x] **Fanless finned aluminium armour case for Pi 4** (2-piece shell, 4 thermal pads). No fan load
  in the power trace. Pads on SoC, RAM, VL805 (USB controller, near the USB ports) and PMIC; tighten
  screws evenly. Acceptance: `stress-ng --cpu 4 --timeout 30m` → `get_throttled=0x0`, < ~75 °C;
  record room temperature.
- [x] Ethernet cable (Pi ↔ laptop): headless runs with Wi-Fi/BT off, no internet (see Offline runs).
- Jetson data point: CloudJetson (remote), nothing to buy.

## Software

- [ ] Raspberry Pi OS 64-bit Lite, boot from SSD (`rpi-eeprom-update` if old EEPROM)
- [ ] onnxruntime (aarch64)
- [ ] Later (E8): libbladeRF + FPGA image; UHD + B200mini images; SoapySDR + SoapyBladeRF + SoapyUHD

## Offline runs (direct Ethernet, no internet)

E9 needs no internet at run time. Do everything that downloads first, then go offline for good.

1. **Online once** (Wi-Fi or router): `apt full-upgrade`, `rpi-eeprom-update -a`, install
   `stress-ng`, `pip install onnxruntime numpy` (+ `pip install -e .` of this repo), copy the
   DroneDetect test `.dat` files and exported `.onnx` models to the SSD. Check one replay runs end to end.
2. **Go offline:** add `dtoverlay=disable-wifi` + `dtoverlay=disable-bt` to `/boot/firmware/config.txt`,
   reboot. Cable Pi ↔ laptop directly (Pi 4 auto-MDIX, no crossover needed).
3. **Addressing:** link-local works on both ends with zero config: `ssh pi@<hostname>.local`
   (avahi on Pi is default). On laptop set the wired connection to "Link-Local Only" (NetworkManager).
   Fallback: static IPs, e.g. Pi `10.0.0.2/24`, laptop `10.0.0.1/24`.
4. **No RTC on Pi 4, no NTP offline:** clock is wrong after boot. Before each session
   `ssh pi@... sudo date -s @$(date +%s)`, or timestamp everything on the laptop.
5. **FNB58 logger runs on the laptop** (FNB58 PC port → laptop USB), not on the Pi: logging on the Pi
   would add its own load to the trace. Laptop drives the run over ssh and writes start/stop marks next
   to the power CSV; keep the ssh session idle during a run (no live `top`/log streaming).
6. **Results back:** `scp`/`rsync` over the same cable after the run.

## E9 measurement rules

- **No powered USB hub.** It would feed the SSD (and bladeRF) past the meter. If one is ever needed,
  meter upstream of everything, or use two meters.
- **Wi-Fi and BT off** (`dtoverlay=disable-wifi`, `dtoverlay=disable-bt`): they add power noise.
- **Fixed clock.** `performance` cpufreq governor at a fixed clock (state it in the paper). Log
  `vcgencmd get_throttled` + temperature every run; a throttled or undervoltage run is invalid.
- **Idle baseline each session** (same OS state, SSD mounted, no workload) → subtract for J/segment.
- **Receiver power.** Optional: measure bladeRF streaming with the model idle once, report it as a
  constant node cost (the SDR is not needed for the compute energy).
- **No accelerator.** Coral USB needs int8 TFLite and shares USB3 bandwidth; add one only if measured
  CPU latency misses the real-time budget.

## Later (E8): RF chain

- [ ] 2-way **Wilkinson** splitter covering 2.4 GHz (port isolation stops one receiver's LO leakage
  reaching the other; a resistive splitter doesn't). Needed for cabled replay.
- [ ] Inline SMA DC block before the attenuators (bladeRF has a switchable bias-tee)
- [ ] SMA attenuators 10 / 20 / 30 dB (40–60 dB total for cabled replay). Fine SNR steps come from TX
  gain / digital scaling, so no step attenuator.
- [ ] 2–3× short low-loss SMA male-male cables (RG316 or better); SMA↔RP-SMA adapters if needed
- [ ] 2× identical dual-band 2.4/5.8 GHz dipoles for over-the-air tests (or 1 dipole into the splitter)
- [ ] Cheap Wi-Fi toy drone (live indoor sanity check)
- [ ] Optional: 2.4 GHz bandpass filter; 10 MHz reference (GPSDO) + U.FL→SMA pigtail; LiteVNA

**Open before buying RF parts: TX bandwidth.** DroneDetect is 60 MS/s. TX at 60 MS/s sc16 (240 MB/s)
plus RX on the same bladeRF exceeds USB3; the Pi cannot host the TX; B200mini caps at 56 MS/s.
Options: bladeRF on a desktop with sc8 TX (TX quantisation is shared by both receivers, so no
confound) and B200mini on a separate USB controller, or a third SDR as transmitter.

## Notes

- **USB3 bus is shared.** Both Pi 4 USB3 ports go through one VL805 chip on a single PCIe Gen2 lane
  (~350 MB/s real). bladeRF RX at 20 MS/s sc16 = 80 MB/s; raw I/Q to SSD at the same time ≈ 160 MB/s
  total. Measure before relying on >20 MS/s.
- **One SDR per Pi at high rate.** For paired captures: bladeRF on Pi + B200mini on laptop, or both
  on a desktop with separate USB3 controllers.
- **Same RFIC family (AD936x).** bladeRF-vs-USRP shift comes from front-end, gain control, clock
  offset, and DC/IQ imbalance, not ADC architecture. Don't claim cross-hardware generality beyond that.
- **Telescopic antenna length is a free variable.** Fix it (fully collapsed), record it in capture
  metadata, and never change it mid-campaign. Use identical antennas on both receivers.
- **SSD.** Format ext4, use a blue USB3 port. Check sustained write past the SLC cache before long
  raw captures; it should stay >160 MB/s for the full run:
  `fio --name=seqw --filename=/mnt/ssd/test --rw=write --bs=1M --size=60G --direct=1 --ioengine=libaio`.
  1 TB ≈ 3.5 h raw I/Q at 20 MS/s sc16.

## Setup decisions

- **Bench use** (desk, mains power, network). Field kit (power bank, RTC/GPS HAT, weatherproof
  enclosure) is not needed. Indoor 2.4 GHz has office Wi-Fi and multipath: record a background-only
  capture each session (noise-only windows for `session_normalise`, and a Background class).
- **Pi does both, as two separate modes:**
  - *record*: raw I/Q straight to SSD, no processing (dataset building).
  - *detect*: live energy gate → features + model only on active windows; writes decisions,
    features and short I/Q snippets around detections. Latency and energy benchmarks run in this
    mode only; disk I/O from record mode would contaminate them.
  - Running both at once is possible at ≤20 MS/s (bus fits), but not for benchmark runs.

## Testing plan (no drones)

Paper 3 needs test 1 only. Tests 2–4 are E8 (later).

1. **File replay, no RF (paper 3 / E9).** Feed DroneDetect `.dat` files into Pi *detect* mode in place
   of the SDR stream. Checks pipeline correctness, latency, throughput, and whether the energy gate keeps
   up with real time; with the power logger it gives J/segment and J/update. Needs only Pi + SSD + meter.
2. **Cabled replay (E8 main test).** bladeRF TX plays DroneDetect I/Q (complex, 60 MS/s, 2.4375 GHz;
   bladeRF TX ≤61.44 MS/s) → attenuators → splitter → bladeRF RX + B200mini RX. Both receivers get
   the same signal at the same time, so the only difference is the receiver: clean paired data for
   real receiver shift. Add AWGN or a gain step before TX for a real-hardware version of the `impair()`
   shift-B tests. DroneRF is a worse fit (real-valued, 40 MHz halves; needs conversion first).
   - **Limit (state in paper):** the signal passes through the original DroneDetect receiver plus
     our TX chain. Valid for relative shift (bladeRF vs USRP) and latency, not as live-drone accuracy.
   - **Safety/legal:** cable with attenuators only. Never connect TX directly to RX; use 40–60 dB total
     and keep RX input below about −20 dBm to protect the front end. No over-the-air transmission of
     replayed drone signals.
3. **Real non-drone emitters, over the air (receive only).** Phone hotspot, Bluetooth headset,
   microwave oven, a router under load: realistic false-alarm sources for the energy gate and unknown
   signals for the open-set gate (RQ4). Plus the per-session background capture.

3b. **Live indoor sanity check (receive only).** Cheap Wi-Fi toy drone (props off, or a short indoor
   hover) plus the Wi-Fi/BT emitters, received by both SDRs over the air. A few minutes of data showing
   the pipeline works on a live signal, not only replays. Not in DroneDetect, so a natural unknown
   class for the open-set gate.
4. **Bench extras (cabled replay).**
   - SNR sweep: step TX gain / digital scaling, with known noise added → detection probability and
     false-alarm rate vs SNR curves (range stand-in).
   - Soak test: 8–24 h continuous run; log temperature, throttling, dropped samples, and noise-floor
     drift (`stream_normalise(..., return_drift=True)`): real slow receiver drift for the gate.
   - Gain: manual gain only (AGC off) for datasets; deliberate gain steps = real gain-shift test.
   - Overflow accounting: count RX overflows/dropped samples every run; a run with drops is invalid.
   - Overlap: sum two replay files (two drones, or drone + Wi-Fi) before TX.

**Not covered on the bench** (needs field + real drones; state as limitation): flight distance and
motion, antenna orientation and pattern, changing multipath, outdoor interference, drone models and
protocols outside DroneDetect (e.g. newer DJI links, 5.8 GHz).

**Scope.** Paper 3 claims energy and latency on a Pi 4 with file replay, nothing about live RF.
Bench cabled replay (E8) studies real receiver shift and is enough for a later cross-receiver
paper or thesis section. Use "hardware-in-the-loop", "cabled replay", "cross-receiver"; avoid
"real-world deployment", "detection range", "operational". Field tests (range, newer drones,
5.8 GHz) are future work; top venues (TAES, TIFS) may expect them.
