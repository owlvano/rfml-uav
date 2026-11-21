# Hardware checklist

Edge RF capture/detection setup: bladeRF on Raspberry Pi 4 (edge detector), USRP on laptop/desktop
(reference receiver). Paired captures of the same drone give real receiver shift (complements the
synthetic shift-B impairments in `rfml_uav.data.impairments`).

## Have

- [x] Raspberry Pi 4, 8 GB RAM
- [x] bladeRF 2.0 micro (AD9361 2×2, 47 MHz–6 GHz, 61.44 MS/s, 10/38.4 MHz ref in)
- [x] USRP B200mini (AD9364 1×1, 70 MHz–6 GHz, 56 MS/s, 10 MHz + PPS in)
- [x] Telescopic antenna 7123-7 (40 MHz–6 GHz, SMA-male, 164–770 mm): bench/tests only
- [x] Kingston XS1000 1 TB SSD (USB 3.2 Gen2; ~350 MB/s cap on Pi 4)

## RF chain

- [ ] 2× identical dual-band 2.4/5.8 GHz dipoles (SMA-male), **or** 1 dipole + 2-way SMA splitter (2.4–6 GHz)
- [ ] SMA attenuators 10 / 20 / 30 dB (close-range drone saturates ADC)
- [ ] Short low-loss SMA cables (RG316 or better); SMA↔RP-SMA adapters if needed
- [ ] Optional: 2.4 GHz bandpass filter (+5.8 GHz if recording there)
- [ ] Optional: 10 MHz reference (GPSDO) + U.FL→SMA pigtail for bladeRF ref input
- [ ] Optional: LiteVNA (to 6 GHz) for antenna SWR checks

## Pi

- [ ] 5.1 V / 3 A USB-C PSU (official)
- [ ] Case with active fan (or heatsink tower)
- [ ] Powered USB3 hub (or bladeRF DC supply). Pi USB budget is 1.2 A total
- [ ] Ethernet cable (Pi ↔ laptop)

## Software

- [ ] Raspberry Pi OS 64-bit Lite, boot from SSD (`rpi-eeprom-update` if old EEPROM)
- [ ] libbladeRF + FPGA image; UHD + B200mini images
- [ ] SoapySDR + SoapyBladeRF + SoapyUHD
- [ ] onnxruntime (aarch64)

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
- **Benchmarks.** Use `performance` cpufreq governor at a fixed clock (state it in the paper). Log
  `vcgencmd get_throttled` + temperature every run; a throttled or undervoltage run is invalid.
- **No accelerator.** Coral USB needs int8 TFLite and shares USB3 bandwidth; add one only if measured
  CPU latency misses the real-time budget.

## Setup decisions

- **Bench use** (desk, mains power, network). Field kit (power bank, RTC/GPS HAT, weatherproof
  enclosure) is not needed. Indoor 2.4 GHz has office Wi-Fi and multipath: record a background-only
  capture each session (noise-only windows for `session_normalise`, and a Background class).
- **Pi does both, as two separate modes:**
  - *record*: raw I/Q straight to SSD, no processing (dataset building).
  - *detect*: live energy gate → features + model only on active windows; writes decisions,
    features and short I/Q snippets around detections. Latency benchmarks run in this mode only;
    disk I/O from record mode would contaminate the timing.
  - Running both at once is possible at ≤20 MS/s (bus fits), but not for benchmark runs.
