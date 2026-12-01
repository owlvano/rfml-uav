# E9 runbook: energy on Raspberry Pi 4 (file replay, offline)

> Ukrainian translation: [`e9-runbook.uk.md`](e9-runbook.uk.md).

What it measures: J per pipeline stage (gate, WPD features, CNN forward, BN update, refresh, TENT
step) and J per 2-s DroneDetect segment end to end, plus real-time factor and node lifetime.
How: `rfml_uav.utils.e9_bench` on the Pi runs each stage for a fixed time and writes timestamped
marks; the FNB58 logs node power on the laptop; `rfml_uav.utils.e9_energy` subtracts the idle
baseline and divides by the op count. Rules behind the choices: `docs/hardware.md` (E9 measurement rules).

Placeholders: `<user>` = Pi user, `pi` = `<user>@rfml-pi.local`, `<eth>` = laptop wired interface.

## A. One-time: flash and boot (laptop)

1. SSD into laptop. Raspberry Pi Imager → device **Pi 4**, OS **Raspberry Pi OS Lite (64-bit)**,
   storage = XS1000. Customisation: hostname `rfml-pi`, user + password, **SSH with public key**
   (`~/.ssh/id_*.pub`), Wi-Fi (setup only), timezone.
2. SSD → Pi **blue** USB3 port, no SD card. Power path: PSU → FNB58 in → FNB58 out → Pi USB-C.
   Pi does not boot from USB (old EEPROM): Imager → Misc utility images → Bootloader → USB Boot onto an
   SD card, boot it once, remove it.

> **Borrowed Pi.** The owner's OS lives on their SD card; the Pi itself keeps none. Remove their card and
> set it aside (left in, the Pi boots SD first). In Imager, check the target is the XS1000 before writing:
> their card, if plugged into the laptop, is in the same list and would be wiped. The USB Boot image goes on
> a spare SD card, never theirs. `rpi-eeprom-update -a` (step 3) is the only change that stays on the Pi:
> their card still boots and the update can be undone, but try booting the SSD without it first, update
> only if USB boot fails, and tell the owner. Return: SSD out, their card back in.

## B. One-time: software (Pi, online over Wi-Fi)

3. `ssh pi`, then
   ```bash
   sudo apt update && sudo apt full-upgrade -y && sudo reboot
   sudo rpi-eeprom-update -a && sudo reboot   # only if needed, see Borrowed Pi
   sudo apt install -y python3-venv stress-ng rsync
   python3 -m venv ~/venv && . ~/venv/bin/activate
   pip install --no-cache-dir numpy pandas scikit-learn PyWavelets python-dotenv onnxruntime
   pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu   # PyPI aarch64 torch pulls CUDA (+3.5 GB)
   ```
4. On the laptop: export the ONNX model and copy code, model, hyperparameters and replay files.
   `D=$DATA_PATH`, `DD=$DRONEDETECT_PATH`. Pick 4 CLEAN recordings of different drones (4 × ~1 GB stays
   in the Pi page cache):
   ```bash
   python src/rfml_uav/utils/export_onnx.py --ckpt $D/checkpoints/paper3/noisenorm/active_linear_s0_f0.pt \
       --onnx $D/checkpoints/paper3/noisenorm/active_linear_s0_f0.onnx --n-classes 7 --linear-tail
   rsync -a --exclude .git --exclude /data --exclude .env ./ pi:~/rfml-uav/
   rsync -aR $D/./checkpoints/paper3/noisenorm/active_linear_s0_f0.{pt,onnx} \
       $D/./results/paper3/phase5/stream_hparams.json $D/./results/paper3/phase6/hparams.json pi:~/data/
   ls $DD/CLEAN/                              # pick folders, e.g. AIR_ON, DIS_ON, INS_FY, PHA_HO
   rsync -a $DD/CLEAN/AIR_ON/AIR_0000_00.dat ... pi:~/dronedetect/   # 4 files
   ```
5. On the Pi:
   ```bash
   . ~/venv/bin/activate && pip install -e ~/rfml-uav
   printf 'DATA_PATH=%s/data\nDRONEDETECT_PATH=%s/dronedetect\n' $HOME $HOME > ~/rfml-uav/.env
   cd ~/rfml-uav && python -m rfml_uav.adapt.stream && python -m rfml_uav.utils.e9_energy --selftest
   ```
6. Smoke run, ~4 s per stage (fails fast on a missing file):
   ```bash
   cd ~ && python -m rfml_uav.utils.e9_bench --dat ~/dronedetect/*.dat \
       --onnx ~/data/checkpoints/paper3/noisenorm/active_linear_s0_f0.onnx \
       --seconds 3 --gap 1 --repeats 1 --jobs 4 --out smoke.jsonl
   ```
   Note the `e2e_*` real-time factor: it decides whether `--jobs 4` is required to keep up.

## C. One-time: thermal and power acceptance (case installed)

7. Idle: `vcgencmd get_throttled` → `throttled=0x0`.
8. 30-min load:
   ```bash
   stress-ng --cpu 4 --timeout 30m &
   while pgrep stress-ng >/dev/null; do echo "$(date +%T) $(vcgencmd measure_temp) $(vcgencmd get_throttled)"; sleep 10; done | tee thermal.log
   ```
   Pass: < ~75 °C throughout, `throttled=0x0`. Record room temperature. Undervoltage bit (`0x1`,
   `0x10000`) = voltage drop through the meter: shorter / thicker FNB58 → Pi cable.

## D. One-time: lock down (last step needing Wi-Fi)

9. Append to `/boot/firmware/config.txt`:
   ```
   dtoverlay=disable-wifi
   dtoverlay=disable-bt
   ```
10. Governor at every boot:
    ```bash
    echo "@reboot root echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null" \
        | sudo tee /etc/cron.d/e9-governor
    ```
    Then the direct-cable profile on the Pi (starts by itself when a cable is in; static, since this OS does
    no IPv4 link-local):
    ```bash
    sudo nmcli con add type ethernet ifname eth0 con-name direct ipv4.method manual ipv4.addresses 10.0.0.2/24 \
        ipv4.never-default yes ipv6.method link-local connection.autoconnect yes connection.autoconnect-priority 10
    ```
11. `sudo reboot`. From now on Ethernet only.

## E. One-time: laptop

12. Direct-cable profile on the PC (started by hand, internet stays on Wi-Fi); cable Pi ↔ PC, not via the router:
    ```bash
    nmcli con add type ethernet ifname <eth> con-name pi-direct ipv4.method manual ipv4.addresses 10.0.0.1/24 \
        ipv4.never-default yes ipv6.method link-local connection.autoconnect no
    nmcli con up pi-direct && ping -c 3 10.0.0.2
    ```
    `~/.ssh/config` → `Host pi`: `HostName 10.0.0.2`, `HostKeyAlias rfml-pi.local`.
13. FNB58 logger:
    ```bash
    git clone https://github.com/baryluk/fnirsi-usb-power-data-logger ~/fnirsi && cd ~/fnirsi
    sudo apt install -y python3-usb   # system python3: the logger runs outside conda
    sudo install --mode=0644 --target-directory=/etc/udev/rules.d/ udev/90-usb-power-meter.rules && sudo udevadm trigger
    ```
    Connect the meter's PC port (Micro-USB, top edge; a data cable, not charge-only) to the laptop. `./fnirsi_logger.py`
    must print `timestamp sample_in_packet voltage_V current_A ...` and ~100 lines/s.
14. Dry run: logger on, Pi idle 10 min, then `ssh pi stress-ng --cpu 4 --timeout 5m`. Expect a clear
    step (≈2.5–3 W idle → ≈6 W). Optional once: multimeter cross-check via a USB-C breakout; otherwise
    quote the FNB58 accuracy spec.

## F. Every session

Steps 16–21 are automated by `src/rfml_uav/utils/e9_session.sh [e9_bench args]` (run on the PC after step 15;
logger first, then waits for Pi uptime ≥ 600 s, syncs code and clock, runs the bench, watches the logger and the
bench, analyses, copies results to `DATA_PATH/results/paper3/e9/`; a failed session stays in `~/e9` and exits 1).
The manual steps below are what it does.

15. Pi booted ≥ 10 min (temperature settled), nothing else running, same SSD and cable setup.
    **Replug the FNB58 Micro-USB (PC side) right before every session.** After a previous logging session the
    meter often does not answer the next start (read timeout), and a failed start can freeze its screen. A fresh
    plug-in has started reliably every time; replugging the Micro-USB also unfreezes a frozen meter (the power
    side and the Pi can stay on).
16. Clock (Pi has no RTC) and governor:
    ```bash
    off() { a=$(date +%s.%N); p=$(ssh pi date +%s.%N); b=$(date +%s.%N); python3 -c "print(round($p-($a+$b)/2, 3))"; }
    ssh pi sudo date -s @$(date +%s.%N)       # coarse: lands ~1 s behind (ssh handshake)
    o=$(off); ssh pi "sudo date -s @\$(python3 -c 'import time; print(time.time() - ($o))')"   # relative fix on the Pi
    off                                       # ~0.0x s: note it, pass as --offset
    ssh pi cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor   # performance
    ssh pi vcgencmd get_throttled                                       # throttled=0x0
    ```
17. Start logging (laptop, own terminal):
    ```bash
    mkdir -p ~/e9 && cd ~/fnirsi
    /usr/bin/python3 -c "import sys,runpy,usb.core; usb.core.Device.reset=lambda s: None; sys.argv=['fnirsi_logger.py']; runpy.run_path('fnirsi_logger.py', run_name='__main__')" > ~/e9/power_$(date +%F_%H%M).txt
    ```
    The wrapper skips the logger's `dev.reset()`: on the FNB58 it hung the PC's USB port once (`error -71`,
    unkillable process, PC reboot). Use a rear USB 2.0 port; the meter must show its main V/A screen. Stop with
    Ctrl-C (clean release), not kill.
18. Start the bench detached, then leave ssh:
    ```bash
    ssh pi 'cd ~ && . venv/bin/activate && nohup python -m rfml_uav.utils.e9_bench \
        --dat ~/dronedetect/*.dat --onnx ~/data/checkpoints/paper3/noisenorm/active_linear_s0_f0.onnx \
        --jobs 4 --repeats 3 --out marks_$(date +%F_%H%M).jsonl > bench.log 2>&1 &'
    ```
    Default plan: (idle + 7 stages + 2 e2e) × 3 + idle = 31 phases × 70 s ≈ 36 min. Do not touch the Pi or
    the meter meanwhile.
19. Done when `ssh pi tail -1 bench.log` prints `done`. Stop the logger (Ctrl-C). Repeat step 16's echo
    (offset after).
20. Optional second session with `--jobs 1`: the single-core reference for the paper.

## G. Analysis (laptop)

21. ```bash
    rsync -a pi:'~/marks_*.jsonl' ~/e9/
    python -m rfml_uav.utils.e9_energy ~/e9/power_<...>.txt ~/e9/marks_<...>.jsonl \
        --offset <mean of before/after offsets> --battery-wh <pack Wh> --out ~/e9/e9_<...>.csv
    ```
    Output: idle power (first vs last idle phase), invalid-phase count, and per stage mean ± std over
    repeats of power, net power, **J/op** (unit column: window / update / event / segment), real-time
    factor, lifetime (busy = always running the stage; rt = duty-cycled, only when rt_factor ≤ 1).
22. Session is valid when: 0 invalid phases (no throttling), first and last idle within ~2 %, every
    phase ≥ 10 trace samples. Otherwise repeat the session.
23. Copy `power_*.txt`, `marks_*.jsonl` and the CSV to `DATA_PATH/results/paper3/e9/`. Per-method J/segment
    for the ledger: J/window × fwd_per_window + J/update × updates (counts from the Phase 5/6 cost
    ledgers); `e2e_*` phases cross-check that sum.

## Paper notes

- State: Pi 4 8 GB (not Pi 5), governor `performance` + measured ARM clock (meta line of the marks file),
  torch/onnxruntime versions, threads/jobs, FNB58 at 100 sps, room temperature, file replay (no SDR).
- Window budget per segment = Phase 1 (`--cap 1000` active + 1000 noise per 2-s recording), not every
  window of the recording; say so next to the real-time factor.
- Gate calibration on the Pi uses the replayed windows (cost only); accuracy numbers stay from the notebooks.
