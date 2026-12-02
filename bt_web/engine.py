#!/usr/bin/env python3
"""serv00 实时预测 engine（纯标准库，口径对齐 paper_runner.py）。

职责：
  - 预热：REST 拉 5 天 BTCUSDT 1m K 线（合约+现货，币安 REST 在 serv00/波兰可用）；
  - 每分钟 bar close 后 +2s：增量拉 bar → featport 特征 → lgb_txt 5seed 推理
    → 阈值/冷却/槽位/工作日/有效期闸门 → 记 paper 单（JSONL）；
  - 到期结算：t+H 根 bar 的 um close vs 锚定价，win/loss 记账；
  - 每 5s 轮询 BTC/ETH 现货+合约 ticker 更新展示价；
  - 全程更新共享 state（server 线程读取渲染）。

纪律（与 paper_runner / §47.18 回放一致）：特征口径 featport 已过逐位校验（PARITY_OK）；
锚价 = 信号 bar 的 um close；结算价 = t+H bar 的 um close；过了 meta.valid_until_ms 拒绝开新单。
"""
from __future__ import annotations

import datetime as dt
import json
import math
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path

from .featport import FeatureEngine
from .lgb_txt import Ensemble
from .ob_live import ObFeed

MS_MIN = 60_000
FAPI = "https://fapi.binance.com"
SPOT_API = "https://api.binance.com"
ROLL_BARS = 8000          # 内存保留 bar 数（maslope1440 需要 2880，留余量）
BAR_DELAY_MS = 2_000      # bar close 后等待数据就绪
WARM_BARS = 6_000         # 预热最少行数（>2880 即可出特征，越接近 8000 越稳）


def log(msg: str) -> None:
    print(f"[{dt.datetime.now(dt.timezone.utc).strftime('%m-%d %H:%M:%S')}] {msg}",
          flush=True)


def fetch_klines(base_url: str, path: str, symbol: str, end_ms, limit: int) -> list:
    params = dict(symbol=symbol, interval="1m", limit=limit)
    if end_ms is not None:
        params["endTime"] = end_ms
    q = urllib.parse.urlencode(params)
    with urllib.request.urlopen(f"{base_url}{path}?{q}", timeout=20) as r:
        return json.loads(r.read().decode())


def to_row(um: list, sp: list) -> tuple | None:
    """REST 原始行 → featport.feed 的 7 元组（close_time 归一化 = open+60000）。"""
    open_time = int(um[0])
    return (open_time + MS_MIN, float(um[4]), float(sp[4]),
            float(um[9]), float(um[5]) - float(um[9]),
            float(sp[9]), float(sp[5]) - float(sp[9]))


_BAR_CACHE: dict = {}             # symbol -> (fetch_ms, um_rows, sp_rows)
_BAR_LOCK = threading.Lock()
BAR_TTL_MS = 30_000               # 同一 symbol 每分钟只拉一次（多 runner 共享）


def fetch_recent_bars(symbol: str):
    """最近 3 根 1m K 线原始行（um + spot）；30s 窗口内同 symbol 共享一次请求。"""
    now = int(time.time() * 1000)
    with _BAR_LOCK:
        hit = _BAR_CACHE.get(symbol)
        if hit and now - hit[0] < BAR_TTL_MS:
            return hit[1], hit[2]
    um = fetch_klines(FAPI, "/fapi/v1/klines", symbol, None, 3)
    sp = fetch_klines(SPOT_API, "/api/v3/klines", symbol, None, 3)
    with _BAR_LOCK:
        _BAR_CACHE[symbol] = (now, um, sp)
    return um, sp


def _recompute_stats(state: dict, cfg_id: str):
    """由 state 里的 history 重算统计行与滚动胜率曲线（Engine 与 _Runner 共用）。"""
    st = state["configs"][cfg_id]
    hist = st["history"]
    total = len(hist)
    wins = sum(1 for h in hist if h["win"])
    st["stats"] = {
        "total": total,
        "long": sum(1 for h in hist if h["dir"] == 1),
        "short": sum(1 for h in hist if h["dir"] == 0),
        "wins": wins,
        "winrate": (wins / total) if total else None,
    }
    # 滚动 20 单胜率曲线
    W = 20
    roll = []
    for i in range(1, total + 1):
        seg = hist[max(0, i - W):i]
        roll.append({"i": i, "wr": sum(1 for x in seg if x["win"]) / len(seg)})
    st["roll"] = roll[-300:]


class Config:
    """一个格子 = 一个 Config（一期只有 h15wd，后续从 Kaggle 导出新模型再挂）。"""

    def __init__(self, cfg_id: str, symbol: str, models_dir: Path,
                 days_mode: str | None = None, slots: int = 10, cooldown_min: int = 15,
                 live: bool = True):
        self.live = live          # 是否启用盘中 WS 实时预测预览
        self.id = cfg_id
        self.symbol = symbol
        # 交易日过滤：all / workday / weekend（缺省读 meta.days_mode，兼容旧 workday_only）
        meta_days = None
        try:
            meta_days = self._peek_days_mode(models_dir)
        except Exception:
            pass
        self.days_mode = days_mode or meta_days or "workday"
        self.slots = slots
        self.cooldown_min = cooldown_min
        self.meta = json.loads((models_dir / "meta.json").read_text(encoding="utf-8"))
        self.thr = float(self.meta["thr"])
        self.horizon = int(self.meta["horizon"])
        self.payout = float(self.meta["payout"])
        self.valid_until = int(self.meta["valid_until_ms"])
        self.feats = self.meta["feats"]
        self.kind = ("ob" if self.feats and str(self.feats[0]).startswith("ob_")
                     else "kline")
        files = [models_dir / "models" / f"m{i}.txt"
                 for i in range(len(self.meta["seeds"]))]
        self.ensemble = Ensemble([str(f) for f in files])

    @staticmethod
    def _peek_days_mode(models_dir: Path) -> str | None:
        meta = json.loads((models_dir / "meta.json").read_text(encoding="utf-8"))
        if "days_mode" in meta:
            return meta["days_mode"]
        return "workday" if meta.get("workday_only") else "all"


class Engine:
    def __init__(self, configs: list[Config], state: dict, lock: threading.Lock,
                 log_dir: Path):
        self.cfgs = configs
        self.state = state
        self.lock = lock
        self.log_dir = log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        self.started = time.time() * 1000
        for c in configs:
            self._init_config_state(c)
        open_restore = self._load_history()
        self.runners: dict[str, _Runner] = {}
        for c in configs:
            cls = ObRunner if getattr(c, "kind", "kline") == "ob" else _Runner
            r = cls(c, state, lock, log_dir,
                    open_pos=open_restore.get(c.id, []))
            self.runners[c.id] = r
            threading.Thread(target=r.run, name=f"runner-{c.id}", daemon=True).start()
        threading.Thread(target=self._price_loop, name="prices", daemon=True).start()

    # ---------- state ----------
    def _init_config_state(self, c: Config):
        with self.lock:
            self.state.setdefault("configs", {})[c.id] = {
                "id": c.id, "symbol": c.symbol,
                "days_mode": c.days_mode,
                "label": f"{c.symbol.replace('USDT', '')} 1m→{c.horizon}m"
                         + {"workday": "（工作日）", "weekend": "（周末）",
                            "all": "（全周）"}[c.days_mode],
                "thr": c.thr, "payout": c.payout, "horizon": c.horizon,
                "status": "starting", "p": None, "dir": None,
                "signal": False, "last_bar_close_ms": None,
                "valid_until": c.valid_until,
                "open": [], "history": [], "roll": [],
                "stats": {"total": 0, "long": 0, "short": 0, "wins": 0, "winrate": None},
            }

    def _load_history(self) -> dict[str, list[dict]]:
        """从 JSONL 恢复历史与未结算持仓（跨重启保留战绩）。"""
        open_restore: dict[str, list[dict]] = {}
        for c in self.cfgs:
            path = self.log_dir / f"entries_{c.id}.jsonl"
            entries: dict[int, dict] = {}
            settled: set[int] = set()
            hist: list[dict] = []
            if path.exists():
                for line in path.read_text(encoding="utf-8").splitlines():
                    try:
                        rec = json.loads(line)
                    except Exception:
                        continue
                    if rec.get("type") == "entry":
                        entries[rec["bar_close_ms"]] = rec
                    elif rec.get("type") == "settle":
                        if rec["bar_close_ms"] in settled:
                            continue   # 历史遗留的重复 settle 记录，去重
                        settled.add(rec["bar_close_ms"])
                        e = entries.get(rec["bar_close_ms"], {})
                        hist.append({
                            "open_ms": rec["bar_close_ms"], "dir": rec["dir"],
                            "p": rec.get("p", e.get("p")), "thr": rec.get("thr", e.get("thr")),
                            "anchor": rec["anchor"], "settle_ms": rec["settle_ms"],
                            "settle_close": rec["settle_close"], "win": rec["win"],
                        })
            # 未结算的 entry → 恢复为持仓（逾期单由 runner 首轮循环补结算）
            open_pos = [entries[k] for k in sorted(entries) if k not in settled]
            hist.sort(key=lambda x: x["settle_ms"])
            st = self.state["configs"][c.id]
            with self.lock:
                st["history"] = hist[-200:]
                st["open"] = [{k: v for k, v in q.items() if k != "index_close"}
                              for q in open_pos]
                self._recompute_stats(c.id)
            open_restore[c.id] = open_pos
        return open_restore

    def _recompute_stats(self, cfg_id: str):
        _recompute_stats(self.state, cfg_id)

    # ---------- 价格轮询 ----------
    def _price_loop(self):
        while True:
            try:
                sp = json.loads(urllib.request.urlopen(
                    SPOT_API + "/api/v3/ticker/price?symbols="
                    + urllib.parse.quote('["BTCUSDT","ETHUSDT"]'), timeout=10).read())
                fu = json.loads(urllib.request.urlopen(
                    FAPI + "/fapi/v1/ticker/price?symbols="
                    + urllib.parse.quote('["BTCUSDT","ETHUSDT"]'), timeout=10).read())
                spot = {x["symbol"]: float(x["price"]) for x in sp}
                fut = {x["symbol"]: float(x["price"]) for x in fu}
                with self.lock:
                    self.state["prices"] = {
                        "btc_spot": spot.get("BTCUSDT"), "btc_fut": fut.get("BTCUSDT"),
                        "eth_spot": spot.get("ETHUSDT"), "eth_fut": fut.get("ETHUSDT"),
                        "ts": int(time.time() * 1000),
                    }
            except Exception as e:
                log(f"价格轮询异常: {e!r}")
            time.sleep(5)


class _Runner:
    """单配置执行循环（结构对齐 paper_runner.main）。"""

    def __init__(self, c: Config, state: dict, lock: threading.Lock, log_dir: Path,
                 open_pos: list[dict] | None = None):
        self.c = c
        self.state = state
        self.lock = lock
        self.log_path = log_dir / f"entries_{c.id}.jsonl"
        self.eng: FeatureEngine | None = None
        self.live_eng = FeatureEngine()      # 实时预览引擎（同一套已收盘数据）
        self._fed_live: set[int] = set()
        self.live_thread = None
        self.raw_um: list = []
        self.raw_sp: list = []
        self.open_pos: list[dict] = list(open_pos or [])
        self.last_entry_ms = max([q["bar_close_ms"] for q in self.open_pos] + [0])
        self.seen: set[int] = set()
        self._fed_cts: set[int] = set()   # 已喂入特征引擎的 close_time（防重复喂）
        self.settle_lock = threading.Lock()   # settle_due 同时被 cb / 看门狗调用
        self._last_expired_log = 0            # 过期日志节流（1 小时一条）

    # ---------- state helpers ----------
    def st(self) -> dict:
        return self.state["configs"][self.c.id]

    def put(self, **kw):
        with self.lock:
            self.st().update(kw)

    def jlog(self, rec: dict):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _gate_reason(self, ct: int, p: float) -> str | None:
        """开单闸门（kline / ob 共用，口径单一来源）：返回拒绝原因，None = 通过。

        顺序：交易日过滤 → 有效期 → 阈值 → 冷却 → 槽位。"""
        c = self.c
        wd = dt.datetime.fromtimestamp(ct / 1000, dt.timezone.utc).weekday() + 1
        if c.days_mode == "workday" and wd > 5:
            return "day_filter"
        if c.days_mode == "weekend" and wd < 6:
            return "day_filter"
        if int(time.time() * 1000) >= c.valid_until:
            return "expired"
        if abs(p - 0.5) < c.thr:
            return "below_thr"
        if ct - self.last_entry_ms < c.cooldown_min * MS_MIN:
            return "cooldown"
        if len(self.open_pos) >= c.slots:
            return "no_slot"
        return None

    # ---------- 数据 ----------
    def warm_up(self):
        log(f"[{self.c.id}] 预热拉取 {ROLL_BARS} 根 1m K 线（um + spot）……")
        um = fetch_klines(FAPI, "/fapi/v1/klines", self.c.symbol, None, 1500)
        while len(um) < ROLL_BARS:
            older = fetch_klines(FAPI, "/fapi/v1/klines", self.c.symbol, um[0][0] - 1, 1500)
            if not older:
                break
            um = older + um
        sp = fetch_klines(SPOT_API, "/api/v3/klines", self.c.symbol, None, 1000)
        while len(sp) < ROLL_BARS:
            older = fetch_klines(SPOT_API, "/api/v3/klines", self.c.symbol, sp[0][0] - 1, 1000)
            if not older:
                break
            sp = older + sp
        self.raw_um, self.raw_sp = um[-ROLL_BARS:], sp[-ROLL_BARS:]
        self.eng = FeatureEngine()
        fed = 0
        boundary = (int(time.time() * 1000) // MS_MIN) * MS_MIN  # 最近完整 bar 的 close_time
        sp_map = {int(r[0]): r for r in self.raw_sp}
        for u in self.raw_um:
            s = sp_map.get(int(u[0]))
            if s is None:
                continue
            row = to_row(u, s)
            if row[0] > boundary:   # forming bar 不入缓冲区
                continue
            self.eng.feed(*row)
            self._fed_cts.add(row[0])
            if self.c.live:
                self.live_eng.feed(*row)
                self._fed_live.add(row[0])
            fed += 1
        log(f"[{self.c.id}] 预热完成 um={len(um)} spot={len(sp)} fed={fed}")
        # 盘中实时预测线程（websockets 缺失时降级为仅 REST）
        if self.c.live and self.live_thread is None:
            try:
                from .live_ws import LivePredictor
                self.live_thread = LivePredictor(self.c, self.live_eng,
                                                 self.state, self.lock, self.c.symbol)
                self.live_thread.start()
                log(f"[{self.c.id}] WS 实时预测已启动")
            except ImportError:
                log(f"[{self.c.id}] websockets 未安装，实时预览禁用"
                    f"（pip install --user websockets）")

    def append_bar(self, bar_close_ms: int):
        """增量拉 bar 并喂入特征引擎。只喂 close_time <= bar_close_ms 的完整 bar，
        forming bar 绝不入缓冲区（会污染滚动窗口）。"""
        um_rows, sp_rows = fetch_recent_bars(self.c.symbol)   # 同 symbol 多 runner 共享
        self.raw_um += um_rows
        self.raw_sp += sp_rows
        self.raw_um = self.raw_um[-ROLL_BARS:]
        self.raw_sp = self.raw_sp[-ROLL_BARS:]
        sp_map = {int(r[0]): r for r in self.raw_sp[-10:]}
        for u in self.raw_um[-10:]:
            s = sp_map.get(int(u[0]))
            if s is None:
                continue
            row = to_row(u, s)
            if row[0] <= bar_close_ms and row[0] not in self._fed_cts:
                self.eng.feed(*row)
                self._fed_cts.add(row[0])
                if self.c.live:
                    self.live_eng.feed(*row)
                    self._fed_live.add(row[0])

    # ---------- 主循环 ----------
    def run(self):
        c = self.c
        while True:
            try:
                if self.eng is None:
                    try:
                        self.warm_up()
                        self.put(status="running")
                    except Exception as e:
                        log(f"[{c.id}] 预热失败: {e!r}，60s 重试")
                        self.put(status="error")
                        time.sleep(60)
                        continue

                now_ms = int(time.time() * 1000)

                # 1) 结算到期持仓
                self.settle_due(now_ms)

                # 2) 定位最近一根已收盘的 bar（close_time = open + 60000）
                bar_close_ms = (now_ms // MS_MIN) * MS_MIN
                self.put(next_bar_close_ms=bar_close_ms + MS_MIN)  # 前端倒计时 = forming bar 收盘
                wake = bar_close_ms + BAR_DELAY_MS
                if now_ms < wake:
                    time.sleep(min(wake - now_ms, 30_000) / 1000)
                    continue
                if bar_close_ms in self.seen:
                    # 本分钟已处理过，睡到下一根 close+2s（分片睡眠，便于及时退出）
                    sleep_s = ((bar_close_ms + MS_MIN + BAR_DELAY_MS) - now_ms) / 1000
                    time.sleep(min(max(sleep_s, 0.1), 30.0))
                    continue

                # 3) 增量拉 bar（最多重试 5 次，避免因数据迟滞丢信号）
                ready = False
                for attempt in range(5):
                    self.append_bar(bar_close_ms)
                    if self.eng.ready and self.eng.ct[-1] == bar_close_ms:
                        ready = True
                        break
                    log(f"[{c.id}] bar {bar_close_ms} 数据未就绪（attempt {attempt + 1}），5s 重试")
                    time.sleep(5)
                if not ready:
                    log(f"[{c.id}] bar {bar_close_ms} 放弃（数据 25s 未就绪）")
                    self.seen.add(bar_close_ms)
                    continue
                t_data = int(time.time() * 1000)

                # 4) 特征 + 推理
                feats = self.eng.last_features()
                t_feat = int(time.time() * 1000)
                x = {i: feats[name] for i, name in enumerate(c.feats)}
                p = c.ensemble.predict(x)
                direction = int(p > 0.5)
                t_pred = int(time.time() * 1000)
                self.seen.add(bar_close_ms)
                self.put(last_bar_close_ms=bar_close_ms, p=p, dir=direction,
                         signal=abs(p - 0.5) >= c.thr, status="running")

                # 5) 闸门（交易日/有效期/阈值/冷却/槽位，与 ObRunner 共用 _gate_reason）
                reason = self._gate_reason(bar_close_ms, p)
                if reason == "expired":
                    self.put(status="expired")
                    if now_ms - self._last_expired_log > 3_600_000:
                        self._last_expired_log = now_ms
                        log(f"[{c.id}] 模型过有效期（{c.valid_until}），拒绝开新单")
                    continue        # 不再 sleep(300)，保证循环顶部结算不被拖延
                if reason in ("cooldown", "no_slot"):
                    self.jlog({"type": "reject", "bar_close_ms": bar_close_ms, "p": p,
                               "reason": reason})
                if reason:
                    continue

                # 6) paper 开单：锚价优先用 WS 推流的 K 线收盘价（毫秒级，真实可成交价），
                #    WS 断线/未收到收盘事件时才退回 REST 喂进引擎的 close
                anchor = self.eng.close[-1]
                anchor_src = "rest"
                ws_c = getattr(self.live_thread, "closed_um", None) if self.live_thread else None
                if ws_c and ws_c["ct"] == bar_close_ms:
                    anchor = ws_c["close"]
                    anchor_src = "ws"
                try:
                    idx = json.loads(urllib.request.urlopen(
                        f"{FAPI}/fapi/v1/indexPriceKlines?symbol={c.symbol}"
                        f"&interval=1m&limit=1", timeout=10).read())
                    idx_close = float(idx[0][4])
                except Exception:
                    idx_close = float("nan")
                t_submit = int(time.time() * 1000)
                pos = dict(bar_close_ms=bar_close_ms, anchor=anchor, anchor_src=anchor_src,
                           index_close=idx_close,
                           dir=direction, p=p, thr=c.thr, symbol=c.symbol,
                           submit_ms=t_submit, latency_ms=t_submit - bar_close_ms,
                           ms_data=t_data - bar_close_ms, ms_feat=t_feat - t_data,
                           ms_pred=t_pred - t_feat,
                           settle_due_ms=bar_close_ms + c.horizon * MS_MIN + BAR_DELAY_MS)
                self.open_pos.append(pos)
                self.last_entry_ms = bar_close_ms
                self.jlog({"type": "entry", **pos})
                with self.lock:
                    self.st()["open"] = [{k: v for k, v in q.items() if k != "index_close"}
                                         for q in self.open_pos]
                log(f"[{c.id}] ENTRY dir={direction} p={p:.4f} anchor={anchor:.2f} "
                    f"latency={pos['latency_ms']}ms")
            except Exception as e:
                log(f"[{c.id}] 循环异常: {e!r}，60s 后重试")
                time.sleep(60)

    # ---------- 结算 ----------
    def _closed_map(self) -> dict:
        """WS 收盘K线表：kline runner 来自 live 线程，ob runner 来自 ob 管线。"""
        src = getattr(self, "feed", None) or getattr(self, "live_thread", None)
        return getattr(src, "closed_map", None) or {}

    def _settle_watchdog(self):
        """独立结算轮询（30s）：不依赖各自的数据事件，WS 断线时持仓也能按期结算。"""
        while True:
            time.sleep(30)
            try:
                self.settle_due(int(time.time() * 1000))
            except Exception as e:
                log(f"[{self.c.id}] 结算看门狗异常: {e!r}")

    def settle_due(self, now_ms: int, rest_fallback: bool = True) -> None:
        """结算到期持仓。rest_fallback=False 时只走 WS 表（cb 路径防阻塞），
        REST 兜底交给看门狗线程。同一时刻只允许一个线程在结算。"""
        if not self.settle_lock.acquire(blocking=False):
            return                      # 已有线程在结算（cb / 看门狗），本轮跳过
        try:
            self._settle_due(now_ms, rest_fallback)
        finally:
            self.settle_lock.release()

    def _settle_due(self, now_ms: int, rest_fallback: bool) -> None:
        c = self.c
        cm = self._closed_map()
        for pos in [q for q in self.open_pos if now_ms >= q["settle_due_ms"]]:
            # 回测口径 close[t]→close[t+H]。结算价优先用 WS K 线收盘推送（毫秒级），
            # 锚定 bar 的收盘价同样从 WS 表取；REST 仅在重启后 WS 表无该 bar 时兜底。
            settle_ct = pos["bar_close_ms"] + c.horizon * MS_MIN
            sc = cm.get(settle_ct)
            ac = cm.get(pos["bar_close_ms"])
            if sc is not None:
                if ac is not None and pos["anchor"] != ac:
                    pos["anchor_raw"] = pos["anchor"]
                    pos["anchor"] = ac
                settle_close = float(sc)
                pos["win"] = ((settle_close > pos["anchor"]) if pos["dir"] == 1
                              else (settle_close < pos["anchor"]))
                pos["settle_ms"] = int(time.time() * 1000)
                pos["settle_close"] = settle_close
                rec = {"type": "settle", "src": "ws", **{k: pos[k] for k in (
                    "bar_close_ms", "anchor", "dir", "p", "thr", "submit_ms",
                    "latency_ms", "settle_ms", "settle_close", "win")}}
                if "anchor_raw" in pos:
                    rec["anchor_raw"] = pos["anchor_raw"]
                self.jlog(rec)
                with self.lock:
                    self.st()["history"].append({
                        "open_ms": pos["bar_close_ms"], "dir": pos["dir"], "p": pos["p"],
                        "thr": pos["thr"], "anchor": pos["anchor"],
                        "settle_ms": pos["settle_ms"], "settle_close": settle_close,
                        "win": pos["win"]})
                    self.st()["open"] = [{k: v for k, v in q.items() if k != "index_close"}
                                         for q in self.open_pos if q is not pos]
                    _recompute_stats(self.state, c.id)
                log(f"[{c.id}] SETTLE(ws) dir={pos['dir']} anchor={pos['anchor']:.2f} "
                    f"settle={settle_close:.2f} → {'WIN' if pos['win'] else 'LOSS'}")
                self.open_pos.remove(pos)
                continue
            # ---- REST 兜底（WS 表里没有该 bar：一般是重启后） ----
            if not rest_fallback:
                continue        # cb 路径不做 REST（防阻塞 WS 循环），交给看门狗线程
            settle_open = settle_ct - MS_MIN                    # 结算 bar 的 open_time
            anchor_open = pos["bar_close_ms"] - MS_MIN          # 锚定 bar 的 open_time
            rows = fetch_klines(FAPI, "/fapi/v1/klines", c.symbol, settle_open, c.horizon + 1)
            if rows and rows[-1][0] == settle_open and rows[0][0] == anchor_open:
                anchor_final = float(rows[0][4])
                # WS 锚价（真实成交口径）不被 REST 覆盖；REST 临时锚才按最终价修正
                if pos.get("anchor_src") != "ws" and pos["anchor"] != anchor_final:
                    pos["anchor_raw"] = pos["anchor"]   # 开单时刻的临时价，留档
                    pos["anchor"] = anchor_final
                settle_close = float(rows[-1][4])
                pos["win"] = ((settle_close > pos["anchor"]) if pos["dir"] == 1
                              else (settle_close < pos["anchor"]))
                pos["settle_ms"] = int(time.time() * 1000)
                pos["settle_close"] = settle_close
                rec = {"type": "settle", **{k: pos[k] for k in (
                    "bar_close_ms", "anchor", "dir", "p", "thr", "submit_ms",
                    "latency_ms", "settle_ms", "settle_close", "win")}}
                if "anchor_raw" in pos:
                    rec["anchor_raw"] = pos["anchor_raw"]
                self.jlog(rec)
                with self.lock:
                    self.st()["history"].append({
                        "open_ms": pos["bar_close_ms"], "dir": pos["dir"], "p": pos["p"],
                        "thr": pos["thr"], "anchor": pos["anchor"],
                        "settle_ms": pos["settle_ms"], "settle_close": settle_close,
                        "win": pos["win"]})
                    self.st()["open"] = [{k: v for k, v in q.items() if k != "index_close"}
                                         for q in self.open_pos if q is not pos]
                    _recompute_stats(self.state, c.id)
                log(f"[{c.id}] SETTLE(rest) dir={pos['dir']} anchor={pos['anchor']:.2f} "
                    f"settle={settle_close:.2f} → {'WIN' if pos['win'] else 'LOSS'}")
                self.open_pos.remove(pos)
            else:
                got = (f"{len(rows)}根" + (f" {rows[0][0]}..{rows[-1][0]}" if rows else "空"))
                log(f"[{c.id}] 结算重试 bar={pos['bar_close_ms']} 取数{got}（30s后再试）")
                pos["settle_due_ms"] += 30_000


class ObRunner(_Runner):
    """订单簿模型 runner（h3ob）：ob_live 特征管线驱动，复用结算/账本/闸门。

    开单锚价 = um K 线 WS 收盘价（与特征同一事件，毫秒级真实成交价）；
    结算 WS 优先（closed_map），REST 兜底走独立看门狗线程（30s 轮询）。
    """

    def run(self):
        c = self.c
        self.put(status="running")
        # 结算看门狗：独立线程 30s 轮询（持仓结算不再依赖 kline WS 收盘事件；
        # REST 兜底也只在这里做，避免阻塞 WS 事件循环）
        threading.Thread(target=self._settle_watchdog, name=f"settle-{c.id}",
                         daemon=True).start()
        try:
            import websockets  # noqa: F401
        except ImportError:
            self.put(status="error",
                     note="websockets 未安装，订单簿管线不可用")
            log(f"[{c.id}] websockets 未安装，订单簿管线停用（结算看门狗仍运行）")
            while True:
                time.sleep(300)

        def cb(ct, vec, ws_close):
            try:
                now_ms = int(time.time() * 1000)
                self.settle_due(now_ms, rest_fallback=False)   # WS 快结算，REST 交看门狗
                if vec.get("ob_f_mid") is None:
                    return                       # 合约盘口未就绪，不发预测不开单
                # None（空桶 vwap 等）→ NaN：与训练侧 polars null→NaN 一致，树按默认方向走
                x = {i: (math.nan if vec.get(name) is None else vec.get(name))
                     for i, name in enumerate(c.feats)}
                p = c.ensemble.predict(x)
                direction = int(p > 0.5)
                self.put(last_bar_close_ms=ct, p=p, dir=direction,
                         signal=abs(p - 0.5) >= c.thr, status="running")
                with self.lock:
                    # 前端「实时」行读 st.live（与 kline 的 live_ws 同字段）
                    self.st()["live"] = {"p": p, "dir": direction,
                                         "signal": abs(p - 0.5) >= c.thr,
                                         "px": ws_close, "ct": ct}
                # 闸门（与 kline runner 共用 _gate_reason，口径单一来源）
                reason = self._gate_reason(ct, p)
                if reason == "expired":
                    self.put(status="expired")
                    if now_ms - self._last_expired_log > 3_600_000:
                        self._last_expired_log = now_ms
                        log(f"[{c.id}] 模型过有效期，拒绝开新单")
                    return
                if reason in ("cooldown", "no_slot"):
                    self.jlog({"type": "reject", "bar_close_ms": ct, "p": p,
                               "reason": reason})
                if reason:
                    return
                t_submit = int(time.time() * 1000)
                pos = dict(bar_close_ms=ct, anchor=ws_close, anchor_src="ws",
                           dir=direction, p=p, thr=c.thr, symbol=c.symbol,
                           submit_ms=t_submit, latency_ms=t_submit - ct,
                           settle_due_ms=ct + c.horizon * MS_MIN + BAR_DELAY_MS)
                self.open_pos.append(pos)
                self.last_entry_ms = ct
                self.jlog({"type": "entry", **pos})
                with self.lock:
                    self.st()["open"] = [{k: v for k, v in q.items() if k != "index_close"}
                                         for q in self.open_pos]
                log(f"[{c.id}] ENTRY dir={direction} p={p:.4f} anchor={ws_close:.2f} "
                    f"latency={pos['latency_ms']}ms")
            except Exception as e:
                log(f"[{c.id}] ob 回调异常: {e!r}")

        feed = ObFeed(cb)
        log(f"[{c.id}] 订单簿特征管线已启动")
        feed.run_forever()
