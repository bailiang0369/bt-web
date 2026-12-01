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

    # 一期配置：BTC 1m→15m 工作日专模（唯一有现成导出模型的格子）。
    # 后续从 Kaggle 导出新模型后，在这里追加 Config 即可点亮新格子。
    cfgs = [Config("btc_h15wd", "BTCUSDT", BASE / "models" / "h15wd")]

    # 规划中的格子：先占位展示状态（实验总结 §1/§47.12 定稿口径，禁上格子不列）
    planned = [
        ("btc_h3ob",  "BTCUSDT", "BTC 1m→3m（订单簿）",   "三期：需盘口数据通道"),
        ("btc_h10",   "BTCUSDT", "BTC 1m→10m（基线）",    "二期：Kaggle 导出模型后点亮"),
        ("btc_h30",   "BTCUSDT", "BTC 1m→30m（精品腿）",  "二期：Kaggle 导出模型后点亮"),
        ("btc_h15we", "BTCUSDT", "BTC 1m→15m 周末专模",   "二期：未确认档"),
        ("eth_h15",   "ETHUSDT", "ETH 1m→15m（全周）",    "二期：Kaggle 导出模型后点亮"),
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
