#!/usr/local/bin/bash
# bt_web 看门狗：进程不在则用 screen 拉起（cron 每分钟调用）
pgrep -f bt_web.main >/dev/null 2>&1 && exit 0
cd "$HOME/bt_web" || exit 1
screen -dmS btweb bash -c 'cd ~/bt_web && exec python3 -m bt_web.main >> ~/bt_web/logs/out.log 2>&1'
echo "$(date -u +%F\ %T) watchdog restarted bt_web" >> ~/bt_web/logs/watchdog.log
