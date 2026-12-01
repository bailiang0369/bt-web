#!/usr/bin/env python3
"""serv00 入口：cd ~/bt_web && python3 -m bt_web.main

布局：
  ~/bt_web/bt_web/     本包
  ~/bt_web/static/     前端
  ~/bt_web/models/h15wd/{meta.json, models/m0~4.txt}
  ~/bt_web/logs/       JSONL 预测记录
端口：serv00 devil port 已开放的 52275（外网 http://byh0088.serv00.net:52275）。
"""
from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path

from .engine import Config, Engine
from .server import start_server

PORT = int(os.environ.get("BT_WEB_PORT", "52275"))
BASE = Path(__file__).resolve().parent.parent


def main() -> None:
    state: dict = {"configs": {}, "prices": {}, "engine": {"started": time.time() * 1000}}
    lock = threading.Lock()

    # 一期 + 二期配置：5 个格子全部点亮（days_mode 由 Config 自动从 meta.json 读取）。
    cfgs = [
        Config("btc_h15wd", "BTCUSDT", BASE / "models" / "h15wd"),
        Config("btc_h10",   "BTCUSDT", BASE / "models" / "h10"),
        Config("btc_h30",   "BTCUSDT", BASE / "models" / "h30wd"),
        Config("btc_h15we", "BTCUSDT", BASE / "models" / "h15_we"),
        Config("eth_h15",   "ETHUSDT", BASE / "models" / "eth_h15"),
    ]

    # 规划中的格子：先占位展示状态（实验总结 §1/§47.12 定稿口径，禁上格子不列）
    planned = [
        ("btc_h3ob", "BTCUSDT", "BTC 1m→3m（订单簿）", "三期：需盘口数据通道"),
    ]
    for cid, sym, label, note in planned:
        state["configs"][cid] = {
            "id": cid, "symbol": sym, "label": label, "note": note,
            "status": "pending", "thr": None, "payout": None, "horizon": None,
            "p": None, "dir": None, "signal": False, "last_bar_close_ms": None,
            "open": [], "history": [], "roll": [],
            "stats": {"total": 0, "long": 0, "short": 0, "wins": 0, "winrate": None},
        }

    engine = Engine(cfgs, state, lock, BASE / "logs")
    start_server(state, lock, PORT, BASE / "static")
    print(f"bt_web up on :{PORT}", flush=True)
    while True:
        time.sleep(60)
        with lock:
            state["engine"]["uptime_s"] = int((time.time() * 1000
                                               - state["engine"]["started"]) / 1000)


if __name__ == "__main__":
    main()
