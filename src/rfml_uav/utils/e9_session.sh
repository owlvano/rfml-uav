#!/bin/bash
# One E9 energy session (docs/e9-runbook.md, part F-G), run on the PC:
#   FNB58 logger -> wait for Pi uptime >= 600 s -> code sync + clock -> e9_bench on the Pi -> e9_energy.
# Usage: src/rfml_uav/utils/e9_session.sh [extra e9_bench args, e.g. --jobs 1]
# Needs: `ssh pi` (key loaded, passwordless sudo on the Pi), FNB58 on the PC, logger clone in $FNIRSI_DIR.
# Replug the FNB58 Micro-USB right before running (runbook step 15).
set -u
REPO=$(cd "$(dirname "$0")/../../.." && pwd)
E9_DIR=${E9_DIR:-$HOME/e9}
FNIRSI_DIR=${FNIRSI_DIR:-$HOME/fnirsi}
mkdir -p "$E9_DIR"
off() { a=$(date +%s.%N); p=$(ssh -o BatchMode=yes pi date +%s.%N); b=$(date +%s.%N); python3 -c "print(round($p-($a+$b)/2, 3))"; }
S=$(date +%F_%H%M)

# Logger first: the meter must not sit idle before the start. dev.reset() is skipped (it hung the PC's USB port);
# system python3 (has pyusb). Bench starts only once data flows.
cd "$FNIRSI_DIR" && rm -f fnirsi_stop
/usr/bin/python3 -c "import sys,runpy,usb.core; usb.core.Device.reset=lambda s: None; sys.argv=['fnirsi_logger.py']; runpy.run_path('fnirsi_logger.py', run_name='__main__')" \
    > "$E9_DIR/power_$S.txt" 2> "$E9_DIR/logger_$S.err" &
LP=$!; sleep 8
n=$(wc -l < "$E9_DIR/power_$S.txt")
[ "$n" -ge 300 ] || { echo "LOGGER_NO_DATA_AT_START ($n lines): replug the FNB58 Micro-USB and rerun"; \
    kill -INT $LP 2>/dev/null; grep -v "^    " "$E9_DIR/logger_$S.err" | tail -2; exit 1; }
echo "logger OK ($n lines) $(date +%T); waiting for Pi uptime >= 600 s"
until [ "$(ssh -o BatchMode=yes pi "cut -d. -f1 /proc/uptime")" -ge 600 ] 2>/dev/null; do sleep 15; done

rsync -a --exclude .git --exclude /data --exclude .env --exclude '__pycache__' --exclude '*.egg-info' \
    --exclude /notebooks --exclude /archived "$REPO/" pi:~/rfml-uav/ || { echo "RSYNC_FAILED"; exit 1; }
# Pi has no RTC and no NTP offline: coarse set (lands ~1 s behind: ssh handshake), then relative fix on the Pi.
ssh pi sudo date -s @$(date +%s.%N) >/dev/null
o=$(off); ssh pi "sudo date -s @\$(python3 -c 'import time; print(time.time() - ($o))')" >/dev/null
OFF0=$(off)
echo "session $S start $(date +%T), offset before $OFF0 s"
ssh pi 'echo "state: $(vcgencmd get_throttled) $(vcgencmd measure_temp) $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"'
ssh pi "cd ~ && . venv/bin/activate && nohup python -m rfml_uav.utils.e9_bench --dat ~/dronedetect/*.dat \
    --onnx ~/data/checkpoints/paper3/noisenorm/active_linear_s0_f0.onnx --jobs 4 --repeats 3 $* \
    --out marks_$S.jsonl > bench_$S.log 2>&1 &"

# Watch: the power file must keep growing (kill -0 passes on a zombie logger); [r] keeps pgrep off its own shell.
FAIL=""
while true; do
    sleep 30
    st=$(ssh -o BatchMode=yes pi "tail -1 bench_$S.log; pgrep -f '[r]fml_uav.utils.e9_bench' >/dev/null && echo RUNNING || echo STOPPED" 2>/dev/null)
    n1=$(wc -l < "$E9_DIR/power_$S.txt"); [ "$n1" -gt "$n" ] || { FAIL="LOGGER_STALLED $(date +%T) at $n1 lines"; break; }; n=$n1
    echo "$st" | grep -q "^done" && break
    echo "$st" | grep -q STOPPED && { FAIL="BENCH_STOPPED: $(echo "$st" | head -1)"; break; }
done
[ -n "$FAIL" ] && ssh pi "pkill -INT -f '[r]fml_uav.utils.e9_bench'"

# Stop the logger via its stop file; draining can take long, so INT only after 120 s.
touch "$FNIRSI_DIR/fnirsi_stop"
for i in $(seq 120); do [ -z "$(ps -o stat= -p $LP 2>/dev/null | grep -v Z)" ] && break; sleep 1; done
kill -0 $LP 2>/dev/null && kill -INT $LP; rm -f "$FNIRSI_DIR/fnirsi_stop"
OFF1=$(off)
echo "end $(date +%T), offset after $OFF1 s, power lines $(wc -l < "$E9_DIR/power_$S.txt")"
scp -q pi:marks_$S.jsonl pi:bench_$S.log "$E9_DIR/"
grep -E "^\[|Error|Traceback" "$E9_DIR/bench_$S.log" | tail -40
[ -n "$FAIL" ] && { echo "FAILED: $FAIL (files kept in $E9_DIR only)"; exit 1; }

cd "$REPO" && eval "$(conda shell.bash hook)" && conda activate rfml-uav
python -m rfml_uav.utils.e9_energy "$E9_DIR/power_$S.txt" "$E9_DIR/marks_$S.jsonl" \
    --offset $(python3 -c "print(($OFF0+$OFF1)/2)") --out "$E9_DIR/e9_$S.csv" || exit 1
D=$(grep ^DATA_PATH .env | cut -d= -f2)/results/paper3/e9; mkdir -p "$D"
cp "$E9_DIR"/{power,marks,bench,e9}_$S.* "$D"/ && echo "saved to $D"
