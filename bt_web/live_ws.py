#!/usr/bin/env python3
"""盘中实时预测（forming bar 逐点）。

数据通道（2026-12-01 实测）：serv00 出口 IP 上 fstream（合约 WS）能连接但
静默不推任何数据（币安按 IP 静默压制，现货 WS 正常）——因此本模块用
REST 2s 轮询 forming bar（fapi 延迟 65ms；币安 kline 推流本身也是 1~2s
粒度的快照，轮询粒度无损失，且无 websockets 依赖）。

每个轮询点：更新 forming bar 快照（featport 临时行）→ 重算 49 特征 →
5seed 推理 → 写 state["configs"][id]["live"]。
bar 收盘：REST runner 在 close+2s 做权威判定与记账（口径与回放逐位一致）。
"""
from __future__ import annotations

import datetime as dt
import json
import threading
import time
import urllib.parse
import urllib.request

from .engine import fetch_klines

FAPI = "https://fapi.binance.com"
SPOT_API = "https://api.binance.com"
POLL_SEC = 2.0
HIST_CAP = 300          # 盘中 p 值演变曲线最多保留点数


def log(msg: str) -> None:
    print(f"[{dt.datetime.now(dt.timezone.utc).strftime('%m-%d %H:%M:%S')}] {msg}",
          flush=True)


def _forming_k(base: str, path: str, symbol: str) -> dict | None:
    """最新一根 bar（含 forming），转成轻量 dict：t/c/v/V。"""
    rows = fetch_klines(base, path, symbol, None, 1)
    if not rows:
        return None
    r = rows[-1]
    return {"t": int(r[0]), "c": float(r[4]), "v": float(r[5]), "V": float(r[9])}


class LivePredictor(threading.Thread):
    """每个 Config 一个。live_eng 基础数据由 REST runner 喂入（只含已收盘 bar），
    forming bar 临时行由本线程维护并逐点预测。"""

    def __init__(self, cfg, live_eng, state: dict, lock, symbol: str = "BTCUSDT"):
        super().__init__(name=f"live-{cfg.id}", daemon=True)
        self.c = cfg
        self.eng = live_eng
        self.state = state
        self.lock = lock
        self.symbol = symbol
        self.predicts = 0

    # ---------- 状态更新 ----------
    def _put(self, **kw):
        with self.lock:
            live = self.state["configs"][self.c.id].setdefault("live", {"hist": []})
            live.update(kw)

    def _on_tick(self, um_k: dict, sp_k: dict):
        ct = um_k["t"] + 60_000
        u_buy = um_k["V"]
        u_sell = um_k["v"] - u_buy
        s_buy = sp_k["V"]
        s_sell = sp_k["v"] - s_buy
        self.eng.set_provisional(ct, um_k["c"], sp_k["c"],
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
            if ct != live.get("bar_close_ms"):      # 新的一根 K：清空演变曲线
                hist = []
            hist.append([now_ms, p])
            live.update({
                "p": p, "dir": int(p > 0.5), "px": um_k["c"],
                "signal": abs(p - 0.5) >= self.c.thr,
                "bar_close_ms": ct, "updated_ms": now_ms,
                "n_ticks": self.predicts,
                "hist": hist[-HIST_CAP:],
            })

    # ---------- 主循环 ----------
    def run(self):
        log(f"[{self.c.id}] 实时预测启动（REST {POLL_SEC}s 轮询 forming bar）")
        while True:
            try:
                um_k = _forming_k(FAPI, "/fapi/v1/klines", self.symbol)
                sp_k = _forming_k(SPOT_API, "/api/v3/klines", self.symbol)
                if um_k and sp_k:
                    self._on_tick(um_k, sp_k)
            except Exception as e:
                log(f"[{self.c.id}] live 轮询异常: {e!r}")
                time.sleep(5)
            time.sleep(POLL_SEC)
