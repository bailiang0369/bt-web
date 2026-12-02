#!/usr/bin/env python3
"""盘中实时预测（WS kline 推流驱动，forming bar 逐点）。

数据通道（2026-12-01 修正）：币安 2026-03-06 公告 U 本位合约 WS 架构升级，
2026-04-23 老地址（/ws、/stream）退役，行情流（kline/aggTrade/markPrice 等）
迁移到 **wss://fstream.binance.com/market/ws**。老地址握手/订阅/ack 仍正常但
不再推任何数据——之前误判为 IP 属地静默，实为新地址未换（用户指正）。

订阅：
  - 合约：wss://fstream.binance.com/market/ws/btcusdt@kline_1m
  - 现货：wss://stream.binance.com:9443/ws/btcusdt@kline_1m（现货未迁移，老地址有效）

每条推送更新 forming bar 快照（featport 临时行）→ 重算 49 特征 → 5seed 推理
→ 写 state["configs"][id]["live"]。bar 收盘：REST runner 在 close+2s 做权威
判定与记账（口径与回放逐位一致）。
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import threading
import time

import websockets

MS_MIN = 60_000
FUT_URL = "wss://fstream.binance.com/market/ws/btcusdt@kline_1m"
SPOT_URL = "wss://stream.binance.com:9443/ws/btcusdt@kline_1m"
HIST_CAP = 300          # 盘中 p 值演变数据最多保留点数


def log(msg: str) -> None:
    print(f"[{dt.datetime.now(dt.timezone.utc).strftime('%m-%d %H:%M:%S')}] {msg}",
          flush=True)


class LivePredictor(threading.Thread):
    """每个 Config 一个。live_eng 基础数据由 REST runner 喂入（只含已收盘 bar），
    forming bar 临时行由本线程维护并逐点预测。"""

    def __init__(self, cfg, live_eng, state: dict, lock, symbol: str = "BTCUSDT"):
        super().__init__(name=f"live-{cfg.id}", daemon=True)
        self.c = cfg
        self.eng = live_eng
        self.state = state
        self.lock = lock
        s = symbol.lower()
        self.fut_url = f"wss://fstream.binance.com/market/ws/{s}@kline_1m"
        self.spot_url = f"wss://stream.binance.com:9443/ws/{s}@kline_1m"
        self.k = {"um": None, "sp": None}   # 两条流共同读写的最新 forming kline
        self.closed_um = None               # WS 合约 K 线收盘事件 {ct, close}（开单锚价来源）
        self.closed_map = {}                # ct -> close（近期收盘K线，供 WS 结算）
        self.predicts = 0

    # ---------- 状态更新 ----------
    def _put(self, **kw):
        with self.lock:
            live = self.state["configs"][self.c.id].setdefault("live", {"hist": []})
            live.update(kw)

    def _on_tick(self):
        um_k, sp_k = self.k["um"], self.k["sp"]
        if um_k is None or sp_k is None or self.eng is None or not self.eng.ready:
            return
        ct = int(um_k["t"]) + MS_MIN
        u_buy = float(um_k["V"])
        u_sell = float(um_k["v"]) - u_buy
        s_buy = float(sp_k["V"])
        s_sell = float(sp_k["v"]) - s_buy
        self.eng.set_provisional(ct, float(um_k["c"]), float(sp_k["c"]),
                                 u_buy, u_sell, s_buy, s_sell)
        feats = self.eng.last_features()
        x = {i: feats[name] for i, name in enumerate(self.c.feats)}
        p = self.c.ensemble.predict(x)
        self.predicts += 1
        now_ms = int(time.time() * 1000)
        with self.lock:
            st = self.state["configs"][self.c.id]
            live = st.setdefault("live", {"hist": []})
            hist = live.get("hist", [])
            if ct != live.get("bar_close_ms"):      # 新的一根 K：清空演变数据
                hist = []
            hist.append([now_ms, p])
            live.update({
                "p": p, "dir": int(p > 0.5), "px": float(um_k["c"]),
                "signal": abs(p - 0.5) >= self.c.thr,
                "bar_close_ms": ct, "updated_ms": now_ms,
                "n_ticks": self.predicts,
                "hist": hist[-HIST_CAP:],
            })

    # ---------- WS ----------
    async def _drain(self, url: str, tag: str, key: str):
        backoff = 3
        while True:
            try:
                async with websockets.connect(url, ping_interval=20, ping_timeout=20,
                                              max_queue=4) as ws:
                    log(f"[{self.c.id}] {tag} WS 已连接")
                    backoff = 3
                    async for raw in ws:
                        m = json.loads(raw)
                        d = m.get("data", m)      # 组合流包 data，单流直接是事件
                        k = d.get("k")
                        if k:
                            self.k[key] = k
                            if key == "um" and k.get("x"):   # 合约 K 线收盘事件
                                ct = int(k["t"]) + MS_MIN
                                self.closed_um = {"ct": ct, "close": float(k["c"])}
                                self.closed_map[ct] = float(k["c"])
                                if len(self.closed_map) > 240:
                                    for old in sorted(self.closed_map)[:-120]:
                                        del self.closed_map[old]
                            self._on_tick()
            except Exception as e:
                log(f"[{self.c.id}] {tag} WS 断开: {e!r}，{backoff}s 后重连")
                self._put(ws_status=f"{tag} 重连中")
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 60)

    def run(self):
        async def main():
            await asyncio.gather(
                self._drain(self.fut_url, "fut", "um"),
                self._drain(self.spot_url, "spot", "sp"),
            )
        try:
            asyncio.run(main())
        except Exception as e:
            log(f"[{self.c.id}] live 线程退出: {e!r}")
