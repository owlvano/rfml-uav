# Регламент E9: енергоспоживання на Raspberry Pi 4 (відтворення з файлів, офлайн)

> Переклад [`e9-runbook.md`](e9-runbook.md). У разі розбіжностей чинна англійська версія.

Що вимірюємо: Дж на кожен етап конвеєра (енергетичний поріг, ознаки WPD, прямий прохід CNN, оновлення BN,
оновлення статистик (refresh), крок TENT) і Дж на 2-с сегмент DroneDetect наскрізно, а також коефіцієнт
реального часу та час автономної роботи вузла.
Як: `rfml_uav.utils.e9_bench` на Pi виконує кожен етап фіксований час і записує мітки з часом;
FNB58 записує потужність вузла на ноутбуці; `rfml_uav.utils.e9_energy` віднімає базову потужність
простою і ділить на кількість операцій. Обґрунтування рішень: `docs/hardware.md` (E9 measurement rules).

Позначення: `<user>` — користувач на Pi, `pi` = `<user>@rfml-pi.local`, `<eth>` — дротовий інтерфейс ноутбука.

## A. Одноразово: запис образу та завантаження (ноутбук)

1. Підключіть SSD до ноутбука. Raspberry Pi Imager → пристрій **Pi 4**, ОС **Raspberry Pi OS Lite (64-bit)**,
   накопичувач — XS1000. Налаштування: hostname `rfml-pi`, користувач і пароль, **SSH з публічним ключем**
   (`~/.ssh/id_*.pub`), Wi-Fi (лише на час налаштування), часовий пояс.
2. SSD → **синій** порт USB3 на Pi, без SD-карти. Живлення: БЖ → вхід FNB58 → вихід FNB58 → USB-C Pi.
   Якщо Pi не завантажується з USB (старий EEPROM): Imager → Misc utility images → Bootloader → USB Boot
   на SD-карту, завантажтеся з неї один раз, вийміть.

> **Позичений Pi.** ОС власника — на його SD-карті; сам Pi жодної ОС не зберігає. Вийміть його карту
> й відкладіть (якщо лишити, Pi спершу завантажиться з SD). В Imager перед записом перевірте, що вибрано
> XS1000: карта власника, якщо вставлена в ноутбук, є в тому ж списку й буде стерта. Образ USB Boot —
> лише на запасну SD-карту, не на його. `rpi-eeprom-update -a` (крок 3) — єдина зміна, що лишається на Pi:
> карта власника й далі завантажується, оновлення можна відкотити, але спершу спробуйте завантажитися з SSD
> без нього, оновлюйте лише якщо USB-завантаження не працює, і скажіть власнику. Повернення: SSD вийняти,
> його карту вставити.

## B. Одноразово: програмне забезпечення (Pi, з інтернетом через Wi-Fi)

3. `ssh pi`, далі
   ```bash
   sudo apt update && sudo apt full-upgrade -y && sudo reboot
   sudo rpi-eeprom-update -a && sudo reboot   # лише за потреби, див. «Позичений Pi»
   sudo apt install -y python3-venv stress-ng rsync
   python3 -m venv ~/venv && . ~/venv/bin/activate
   pip install --no-cache-dir numpy pandas scikit-learn PyWavelets python-dotenv onnxruntime
   pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu   # PyPI aarch64 torch тягне CUDA (+3,5 ГБ)
   ```
4. На ноутбуці: експортуйте модель в ONNX і скопіюйте код, модель, гіперпараметри та файли для відтворення.
   `D=$DATA_PATH`, `DD=$DRONEDETECT_PATH`. Виберіть 4 записи CLEAN різних дронів (4 × ~1 ГБ вміщуються
   в page cache Pi):
   ```bash
   python src/rfml_uav/utils/export_onnx.py --ckpt $D/checkpoints/paper3/noisenorm/active_linear_s0_f0.pt \
       --onnx $D/checkpoints/paper3/noisenorm/active_linear_s0_f0.onnx --n-classes 7 --linear-tail
   rsync -a --exclude .git --exclude /data --exclude .env ./ pi:~/rfml-uav/
   rsync -aR $D/./checkpoints/paper3/noisenorm/active_linear_s0_f0.{pt,onnx} \
       $D/./results/paper3/phase5/stream_hparams.json $D/./results/paper3/phase6/hparams.json pi:~/data/
   ls $DD/CLEAN/                              # виберіть теки, напр. AIR_ON, DIS_ON, INS_FY, PHA_HO
   rsync -a $DD/CLEAN/AIR_ON/AIR_0000_00.dat ... pi:~/dronedetect/   # 4 файли
   ```
5. На Pi:
   ```bash
   . ~/venv/bin/activate && pip install -e ~/rfml-uav
   printf 'DATA_PATH=%s/data\nDRONEDETECT_PATH=%s/dronedetect\n' $HOME $HOME > ~/rfml-uav/.env
   cd ~/rfml-uav && python -m rfml_uav.adapt.stream && python -m rfml_uav.utils.e9_energy --selftest
   ```
6. Пробний запуск, ~4 с на етап (швидко падає, якщо бракує файлу):
   ```bash
   cd ~ && python -m rfml_uav.utils.e9_bench --dat ~/dronedetect/*.dat \
       --onnx ~/data/checkpoints/paper3/noisenorm/active_linear_s0_f0.onnx \
       --seconds 3 --gap 1 --repeats 1 --jobs 4 --out smoke.jsonl
   ```
   Зверніть увагу на коефіцієнт реального часу `e2e_*`: від нього залежить, чи потрібен `--jobs 4`,
   щоб встигати.

## C. Одноразово: приймання за теплом і живленням (корпус встановлено)

7. У простої: `vcgencmd get_throttled` → `throttled=0x0`.
8. Навантаження 30 хв:
   ```bash
   stress-ng --cpu 4 --timeout 30m &
   while pgrep stress-ng >/dev/null; do echo "$(date +%T) $(vcgencmd measure_temp) $(vcgencmd get_throttled)"; sleep 10; done | tee thermal.log
   ```
   Прийнято: увесь час < ~75 °C, `throttled=0x0`. Запишіть температуру в кімнаті. Біт пониженої напруги
   (`0x1`, `0x10000`) = падіння напруги на вимірювачі: коротший / товщий кабель FNB58 → Pi.

## D. Одноразово: фіксація налаштувань (останній крок, що потребує Wi-Fi)

9. Додайте в кінець `/boot/firmware/config.txt`:
   ```
   dtoverlay=disable-wifi
   dtoverlay=disable-bt
   ```
10. Governor при кожному завантаженні:
    ```bash
    echo "@reboot root echo performance | tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null" \
        | sudo tee /etc/cron.d/e9-governor
    ```
    Далі профіль прямого кабелю на Pi (вмикається сам, коли кабель під'єднано; статичний, бо ця ОС не
    підтримує IPv4 link-local):
    ```bash
    sudo nmcli con add type ethernet ifname eth0 con-name direct ipv4.method manual ipv4.addresses 10.0.0.2/24 \
        ipv4.never-default yes ipv6.method link-local connection.autoconnect yes connection.autoconnect-priority 10
    ```
11. `sudo reboot`. Далі лише Ethernet.

## E. Одноразово: ноутбук

12. Профіль прямого кабелю на ПК (вмикається вручну, інтернет лишається на Wi-Fi); кабель Pi ↔ ПК, не через роутер:
    ```bash
    nmcli con add type ethernet ifname <eth> con-name pi-direct ipv4.method manual ipv4.addresses 10.0.0.1/24 \
        ipv4.never-default yes ipv6.method link-local connection.autoconnect no
    nmcli con up pi-direct && ping -c 3 10.0.0.2
    ```
    `~/.ssh/config` → `Host pi`: `HostName 10.0.0.2`, `HostKeyAlias rfml-pi.local`.
13. Логер FNB58:
    ```bash
    git clone https://github.com/baryluk/fnirsi-usb-power-data-logger ~/fnirsi && cd ~/fnirsi
    sudo apt install -y python3-usb   # системний python3: логер працює поза conda
    sudo install --mode=0644 --target-directory=/etc/udev/rules.d/ udev/90-usb-power-meter.rules && sudo udevadm trigger
    ```
    Під'єднайте до ноутбука порт вимірювача для ПК (Micro-USB на верхньому торці; кабель з передаванням даних, не лише для заряджання).
    `./fnirsi_logger.py` має друкувати `timestamp sample_in_packet voltage_V current_A ...` і ~100 рядків/с.
14. Пробний вимір: логер увімкнено, Pi у простої 10 хв, потім `ssh pi stress-ng --cpu 4 --timeout 5m`.
    Очікується чіткий стрибок (≈2,5–3 Вт у простої → ≈6 Вт). Необов'язково, один раз: перевірка мультиметром
    через USB-C breakout; інакше вкажіть точність FNB58 за паспортом.

## F. Кожна сесія

Кроки 16–21 автоматизує `src/rfml_uav/utils/e9_session.sh [аргументи e9_bench]` (запуск на ПК після кроку 15;
спершу логер, далі чекає uptime Pi ≥ 600 с, синхронізує код і годинник, запускає бенчмарк, стежить за логером і
бенчмарком, аналізує, копіює результати в `DATA_PATH/results/paper3/e9/`; невдала сесія лишається в `~/e9`, код 1).
Нижче — ручні кроки, які він виконує.

15. Pi увімкнено ≥ 10 хв (температура усталилась), нічого стороннього не запущено, ті самі SSD і кабелі.
    **Перед кожною сесією перепід'єднайте Micro-USB FNB58 (з боку ПК).** Після попередньої сесії запису вимірювач
    часто не відповідає на наступний старт (тайм-аут читання), а невдалий старт може заморозити його екран.
    Свіже під'єднання щоразу стартувало надійно; перепід'єднання Micro-USB також розморожує вимірювач (живлення
    і Pi можна не вимикати).
16. Годинник (у Pi немає RTC) і governor:
    ```bash
    off() { a=$(date +%s.%N); p=$(ssh pi date +%s.%N); b=$(date +%s.%N); python3 -c "print(round($p-($a+$b)/2, 3))"; }
    ssh pi sudo date -s @$(date +%s.%N)       # coarse: lands ~1 s behind (ssh handshake)
    o=$(off); ssh pi "sudo date -s @\$(python3 -c 'import time; print(time.time() - ($o))')"   # relative fix on the Pi
    off                                       # ~0.0x s: note it, pass as --offset
    ssh pi cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor   # performance
    ssh pi vcgencmd get_throttled                                       # throttled=0x0
    ```
17. Запустіть запис (ноутбук, окремий термінал): 
    ```bash
    mkdir -p ~/e9 && cd ~/fnirsi
    /usr/bin/python3 -c "import sys,runpy,usb.core; usb.core.Device.reset=lambda s: None; sys.argv=['fnirsi_logger.py']; runpy.run_path('fnirsi_logger.py', run_name='__main__')" > ~/e9/power_$(date +%F_%H%M).txt
    ```
    Обгортка пропускає `dev.reset()` логера: на FNB58 він одного разу завісив USB-порт ПК (`error -71`,
    процес, який не вбити, перезавантаження ПК). Використовуйте задній порт USB 2.0; вимірювач має показувати
    головний екран V/A. Зупиняйте Ctrl-C (коректне звільнення), не kill.
18. Запустіть бенчмарк у фоні й вийдіть з ssh:
    ```bash
    ssh pi 'cd ~ && . venv/bin/activate && nohup python -m rfml_uav.utils.e9_bench \
        --dat ~/dronedetect/*.dat --onnx ~/data/checkpoints/paper3/noisenorm/active_linear_s0_f0.onnx \
        --jobs 4 --repeats 3 --out marks_$(date +%F_%H%M).jsonl > bench.log 2>&1 &'
    ```
    План за замовчуванням: (простій + 7 етапів + 2 e2e) × 3 + простій = 31 фаза × 70 с ≈ 36 хв.
    Тим часом не чіпайте Pi і вимірювач.
19. Готово, коли `ssh pi tail -1 bench.log` друкує `done`. Зупиніть логер (Ctrl-C). Повторіть `echo`
    з кроку 16 (зсув після).
20. Необов'язково: друга сесія з `--jobs 1` — одноядерний еталон для статті.

## G. Аналіз (ноутбук)

21. ```bash
    rsync -a pi:'~/marks_*.jsonl' ~/e9/
    python -m rfml_uav.utils.e9_energy ~/e9/power_<...>.txt ~/e9/marks_<...>.jsonl \
        --offset <середнє зсувів до/після> --battery-wh <ємність батареї, Вт·год> --out ~/e9/e9_<...>.csv
    ```
    Вивід: потужність простою (перша й остання фази простою), кількість недійсних фаз і для кожного етапу
    середнє ± std за повторами: потужність, чиста потужність, **Дж/оп** (стовпець unit: window / update /
    event / segment), коефіцієнт реального часу, час роботи (busy — етап виконується безперервно; rt — зі
    скважністю, лише якщо rt_factor ≤ 1).
22. Сесія дійсна, якщо: 0 недійсних фаз (без тротлінгу), перша й остання фази простою різняться не більш
    ніж на ~2 %, кожна фаза має ≥ 10 відліків. Інакше повторіть сесію.
23. Скопіюйте `power_*.txt`, `marks_*.jsonl` і CSV у `DATA_PATH/results/paper3/e9/`. Дж/сегмент для кожного
    методу: Дж/вікно × fwd_per_window + Дж/оновлення × updates (лічильники з журналів вартості фаз 5/6);
    фази `e2e_*` перевіряють цю суму.

## Для статті

- Вказати: Pi 4 8 ГБ (не Pi 5), governor `performance` і виміряну частоту ARM (рядок meta у файлі міток),
  версії torch/onnxruntime, threads/jobs, FNB58 зі 100 відліками/с, температуру в кімнаті, відтворення з
  файлів (без SDR).
- Бюджет вікон на сегмент = фаза 1 (`--cap 1000` активних + 1000 шумових на 2-с запис), а не всі вікна
  запису; зазначити це поруч із коефіцієнтом реального часу.
- Калібрування порога на Pi використовує відтворені вікна (лише для вартості); показники точності — з Jupyter-ноутбуків.
