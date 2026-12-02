#!/usr/local/bin/bash
# bt_web 看门狗：进程不在则用 screen 拉起（cron 每分钟调用）；顺带轮转大日志
for f in "$HOME/bt_web/logs/out.log" "$HOME/bt_web/logs/watchdog.log"; do
  [ -f "$f" ] || continue
  if [ "$(stat -f %z "$f")" -gt 20971520 ]; then mv -f "$f" "$f.1"; fi
done
pgrep -f bt_web.main >/dev/null 2>&1 && exit 0
cd "$HOME/bt_web" || exit 1
screen -dmS btweb bash -c 'cd ~/bt_web && exec python3 -m bt_web.main >> ~/bt_web/logs/out.log 2>&1'
echo "$(date -u +%F\ %T) watchdog restarted bt_web" >> ~/bt_web/logs/watchdog.log
