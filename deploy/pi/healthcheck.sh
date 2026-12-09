#!/bin/sh
# Restart the backend if it stops answering (a hang, not a crash: systemd
# already restarts crashes). Run every minute by thermal-vision-health.timer.
# Three failed checks in a row (about 3 minutes) trigger a restart.
STATE=/run/thermal-vision-health.fails
if curl -fsS --max-time 10 http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    echo 0 > "$STATE"
    exit 0
fi
FAILS=$(( $(cat "$STATE" 2>/dev/null || echo 0) + 1 ))
echo "$FAILS" > "$STATE"
logger -t thermal-vision-health "health check failed ($FAILS/3)"
if [ "$FAILS" -ge 3 ]; then
    logger -t thermal-vision-health "restarting thermal-vision"
    systemctl restart thermal-vision.service
    echo 0 > "$STATE"
fi
