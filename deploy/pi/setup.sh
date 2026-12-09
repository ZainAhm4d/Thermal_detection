#!/bin/bash
# One-time install on a Raspberry Pi 5 (Raspberry Pi OS Bookworm, 64-bit) with
# an AI HAT+. Run as root from the repository cloned to /opt/thermal-vision:
#
#   sudo git clone <repo> /opt/thermal-vision
#   sudo /opt/thermal-vision/deploy/pi/setup.sh
#
# Safe to re-run. See docs/RASPBERRY_PI.md for the whole procedure.
set -euo pipefail

APP=/opt/thermal-vision
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"

[ "$(id -u)" -eq 0 ] || { echo "run as root (sudo)"; exit 1; }
[ "$REPO" = "$APP" ] || { echo "clone the repository to $APP first (found $REPO)"; exit 1; }
[ "$(uname -m)" = "aarch64" ] || echo "warning: not a 64-bit ARM system"

echo "== packages"
apt-get update
apt-get install -y python3-venv python3-dev ffmpeg v4l-utils nginx curl jq git zram-tools
# HailoRT driver + firmware + Python bindings for the AI HAT+
apt-get install -y hailo-all || echo "warning: hailo-all not installed (is the AI HAT+ fitted? see docs)"

echo "== user"
id thermal >/dev/null 2>&1 || useradd --system --home "$APP" --shell /usr/sbin/nologin thermal
for g in video gpio plugdev; do getent group "$g" >/dev/null && usermod -aG "$g" thermal; done

echo "== python"
if [ ! -d "$APP/.venv" ]; then
    # system site packages: hailo_platform comes from apt (hailo-all)
    python3 -m venv --system-site-packages "$APP/.venv"
fi
"$APP/.venv/bin/pip" install --upgrade pip
"$APP/.venv/bin/pip" install -r "$APP/requirements-pi.txt"
# Radio mount control. RPi.GPIO does not support the Pi 5: rpi-lgpio replaces it.
"$APP/.venv/bin/pip" install rpi-lgpio
"$APP/.venv/bin/pip" install --no-deps rpi-rf

echo "== go2rtc"
if [ ! -x /usr/local/bin/go2rtc ]; then
    curl -fsSL -o /usr/local/bin/go2rtc \
        https://github.com/AlexxIT/go2rtc/releases/latest/download/go2rtc_linux_arm64
    chmod +x /usr/local/bin/go2rtc
fi
# Merge the capture-stick stream into the app-managed go2rtc.yaml (once).
"$APP/.venv/bin/python" - "$APP/go2rtc.yaml" "$HERE/go2rtc.capture.yaml" <<'EOF'
import sys, yaml
main_path, extra_path = sys.argv[1], sys.argv[2]
try:
    cfg = yaml.safe_load(open(main_path)) or {}
except FileNotFoundError:
    cfg = {}
extra = yaml.safe_load(open(extra_path)) or {}
streams = cfg.get("streams") or {}
for k, v in (extra.get("streams") or {}).items():
    streams.setdefault(k, v)
cfg["streams"] = streams
cfg.setdefault("api", {"listen": ":1984", "origin": "*"})
cfg.setdefault("rtsp", {"listen": "127.0.0.1:8554"})
yaml.safe_dump(cfg, open(main_path, "w"), sort_keys=False)
print("go2rtc streams:", ", ".join(streams))
EOF

echo "== web UI"
if [ ! -f "$APP/ui/dist/index.html" ]; then
    echo "warning: ui/dist missing. Build it on a PC (cd ui && npm install && npm run build)"
    echo "         and copy ui/dist to $APP/ui/dist, then re-run this script."
fi
sed -e "s#root /app/ui/dist;#root $APP/ui/dist;#" -e "s#listen 8099;#listen 80;#" \
    "$APP/nginx_addon.conf" > /etc/nginx/sites-available/thermal-vision
ln -sf /etc/nginx/sites-available/thermal-vision /etc/nginx/sites-enabled/thermal-vision
rm -f /etc/nginx/sites-enabled/default
nginx -t && systemctl reload-or-restart nginx

echo "== config"
[ -f "$APP/.env" ] || cp "$APP/env.example" "$APP/.env"
mkdir -p "$APP/data/models" "$APP/logs"
chown -R thermal:thermal "$APP"
chmod +x "$HERE/healthcheck.sh"

echo "== PCIe Gen 3 for the Hailo-8 (M.2 HAT+ + Hailo-8 M.2 module)"
# The AI HAT+ switches to Gen 3 by itself; the M.2 HAT+ does not. Gen 3
# doubles the link speed to the accelerator. Takes effect after a reboot.
BOOTCFG=/boot/firmware/config.txt
[ -f "$BOOTCFG" ] || BOOTCFG=/boot/config.txt
grep -q '^dtparam=pciex1_gen=3' "$BOOTCFG" || printf '\n[all]\ndtparam=pciex1\ndtparam=pciex1_gen=3\n' >> "$BOOTCFG"

echo "== 24/7: watchdog, memory, logs"
# Hardware watchdog: if the whole Pi freezes, it reboots by itself.
mkdir -p /etc/systemd/system.conf.d
cat > /etc/systemd/system.conf.d/watchdog.conf <<'EOF'
[Manager]
RuntimeWatchdogSec=15
RebootWatchdogSec=2min
EOF
# Compressed RAM swap instead of a swap file (no storage wear).
sed -i -e 's/^#\?ALGO=.*/ALGO=zstd/' -e 's/^#\?PERCENT=.*/PERCENT=50/' /etc/default/zramswap
systemctl disable --now dphys-swapfile 2>/dev/null || true
systemctl enable --now zramswap || true
# Cap the system log.
mkdir -p /etc/systemd/journald.conf.d
cat > /etc/systemd/journald.conf.d/size.conf <<'EOF'
[Journal]
SystemMaxUse=200M
EOF
systemctl restart systemd-journald

echo "== services"
install -m 644 "$HERE/go2rtc.service" /etc/systemd/system/go2rtc.service
install -m 644 "$HERE/thermal-vision.service" /etc/systemd/system/thermal-vision.service
install -m 644 "$HERE/thermal-vision-health.service" /etc/systemd/system/thermal-vision-health.service
install -m 644 "$HERE/thermal-vision-health.timer" /etc/systemd/system/thermal-vision-health.timer
systemctl daemon-reload
systemctl enable --now go2rtc.service thermal-vision.service thermal-vision-health.timer

echo
echo "Done. Next (docs/RASPBERRY_PI.md):"
echo "  1. copy the compiled model to $APP/data/models/yolov8s-thermal.hef"
echo "  2. open http://<pi-address>/ , add the camera: rtsp://127.0.0.1:8554/skua"
echo "  3. settings: detection.inference_backend=hailo, scene_motion (see docs)"
echo "  4. reboot once so the watchdog setting takes effect"
