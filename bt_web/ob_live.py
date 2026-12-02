#!/usr/bin/env python3
"""实时订单簿特征引擎（h3ob 三期）：WS diff-depth 双市场订单簿 → 184 列特征。

口径逐列对齐 bn_hisdata（features/ob_features.py + ob_rolling.py + build_ob_dataset.py）：
- 每分钟边界取盘口快照（bucket=t = 第 t 分钟收盘时刻的盘口），±0.3% band，
  距离 bps / 当期 σ（vol8：1/2/4/8σ 五桶）聚合出 L1 截面
- 滚动层：ret_1m、差分(1m/5m)、5m/15m **日历窗** mean/std（跳过缺失分钟）、
  z-score、波动档（7d/60m |1m收益| 中位数，7d 版 shift(1) 严格因果）
- 跨所 4 列：basis / depth_ratio / spread_ratio / lead_f_s
- 缺分钟：ob_missing=1，该行 L1 全 null，滚动窗口按日历时间跳过
- 热身：seed/mids.csv（bn_hisdata 近 8 天 mid 序列）回填 σ 与波动中位数基准

开单：um K 线 WS 收盘事件（毫秒级）→ 立即快照两所盘口 → 特征 → 集成预测。
锚价 = WS 收盘价（真实可成交价）。结算 WS 优先（closed_map），REST 兜底在
engine 的结算看门狗线程（30s 轮询）里做，不阻塞 WS 事件循环。
"""
import asyncio
import csv
import json
import math
import statistics
import threading
import time
from pathlib import Path

MS_MIN = 60_000
BIN_EDGES = (1.0, 2.0, 4.0, 8.0)      # vol8：距离/σ 的倍数边界（v0..v4）
BIN_NAMES = ("v0", "v1", "v2", "v3", "v4")
NEAR = ("v0", "v1")                   # 近层 = v0+v1
UPTO = ("v0", "v1", "v2")             # 冲击口径 = ≤4σ
FAR = ("v3", "v4")
SIGMA_WINDOW = 30
SIGMA_FLOOR = 0.5
VOL_MULTS = (0.8, 1.0, 1.25, 1.6, 2.0)
BAND_FRAC = 0.003                     # ±0.3% band，与训练 band 一致
KEEP_DAYS = 8                         # 滚动历史保留天数
SEED_CSV = Path(__file__).resolve().parent.parent / "seed" / "mids.csv"
PERSIST_PATH = Path(__file__).resolve().parent.parent / "seed" / "mids_live.json"
PERSIST_EVERY_S = 1800                # mids 周期落盘（重启后 σ/波动中位数不冷启动）

FUT_DEPTH_REST = "https://fapi.binance.com/fapi/v1/depth?symbol=BTCUSDT&limit=1000"
FUT_DEPTH_WS = "wss://fstream.binance.com/public/ws/btcusdt@depth@100ms"
SPOT_DEPTH_REST = "https://api.binance.com/api/v3/depth?symbol=BTCUSDT&limit=1000"
SPOT_DEPTH_WS = "wss://stream.binance.com:9443/ws/btcusdt@depth@100ms"
UM_KLINE_WS = "wss://fstream.binance.com/market/ws/btcusdt@kline_1m"


LOG_ROTATE_BYTES = 10 * 1024 * 1024


def log(msg):
    print(f"[ob_live] {msg}", flush=True)
    try:
        p = Path(__file__).resolve().parent.parent / "logs" / "ob_live.log"
        p.parent.mkdir(parents=True, exist_ok=True)
        if p.exists() and p.stat().st_size > LOG_ROTATE_BYTES:
            p.replace(p.with_name(p.name + ".1"))     # 超 10MB 轮转，防无限增长
        with open(p, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%m-%d %H:%M:%S', time.gmtime())} {msg}\n")
    except Exception:
        pass


# ---------------- 订单簿维护 ----------------
class Book:
    """diff-depth 增量维护的本地订单簿（全价位）。"""

    def __init__(self, name, rest_url, ws_url):
        self.name = name
        self.rest_url = rest_url
        self.ws_url = ws_url
        self.bids = {}
        self.asks = {}
        self.last_u = None
        self.ready = False
        self.chain_ok = False        # 快照后是否已建立严格增量链
        self.buf = []                # 未同步期间缓冲的事件（快照成功后回放）
        self.last_sync_try = 0.0
        # 锚定模式（PARITY 重放专用）：mid/spread 不从盘口最优价重算，
        # 而是用历史 mid 表的权威值（训练口径）。实时路径不设置，保持现状。
        self.anchor_mid = None
        self.anchor_spread_bps = None
        self.anchor_agg_mid = None    # PARITY 重放专用：band 行自带 mid（见 snapshot）

    def try_sync(self):
        """REST 快照同步（60s 退避，418/429 退 10 分钟）。成功后回放缓冲事件。"""
        if time.time() - self.last_sync_try < 60:
            return
        self.last_sync_try = time.time()
        try:
            import requests          # 延迟导入：缺 requests 只影响本所盘口，不拖垮进程
        except ImportError:
            log(f"[{self.name}] requests 未安装，depth 快照同步不可用")
            self.last_sync_try = time.time() + 300
            return
        try:
            r = requests.get(self.rest_url, timeout=10)
            if r.status_code in (418, 429):
                log(f"[{self.name}] REST 限频 {r.status_code}，10 分钟后重试")
                self.last_sync_try = time.time() + 540
                return
            d = r.json()
            self.bids, self.asks = {}, {}
            for px, q in d["bids"]:
                self.bids[float(px)] = float(q)
            for px, q in d["asks"]:
                self.asks[float(px)] = float(q)
            self.last_u = int(d["lastUpdateId"])
            self.ready = True
            self.chain_ok = False
            log(f"[{self.name}] depth 同步 ok last_u={self.last_u}，回放缓冲 {len(self.buf)}")
            for ev in list(self.buf):
                if not self.ready:
                    break
                self._apply_ev(ev)
            self.buf = []
        except Exception as e:
            log(f"[{self.name}] depth 同步失败: {e}")

    def apply(self, ev):
        """未同步 → 缓冲+按退避同步；已同步 → 应用事件。断档返回 False。"""
        if not self.ready:
            self.buf.append(ev)
            if len(self.buf) > 20000:
                del self.buf[:10000]
            self.try_sync()
            return False
        if not self._apply_ev(ev):
            self.buf = []
            return False
        return True

    def _apply_ev(self, ev):
        """币安标准同步算法：过时事件跳过；快照后首条允许跨越重叠；之后严格链校验。"""
        u = int(ev["u"])
        if u <= self.last_u:
            return True                          # 整条已包含在快照里，跳过
        U = int(ev.get("U", 0))
        if self.chain_ok:
            pu = ev.get("pu")
            if pu is not None and pu != self.last_u:
                self.ready = False
                log(f"[{self.name}] pu 链断档（{pu} != {self.last_u}），重新同步")
                return False
            if pu is None and U != self.last_u + 1:
                self.ready = False
                log(f"[{self.name}] U 断档，重新同步")
                return False
        else:
            # 快照后的第一条：允许与快照重叠，但不允许缺口
            if U > self.last_u + 1:
                self.ready = False
                log(f"[{self.name}] 快照后缺口（首事件 U={U} > {self.last_u + 1}），重新同步")
                return False
        for px, q in ev.get("b", []):
            px, q = float(px), float(q)
            if q > 0:
                self.bids[px] = q
            else:
                self.bids.pop(px, None)
        for px, q in ev.get("a", []):
            px, q = float(px), float(q)
            if q > 0:
                self.asks[px] = q
            else:
                self.asks.pop(px, None)
        self.last_u = u
        self.chain_ok = True
        return True

    def snapshot(self):
        """当前盘口 → (mid, agg_mid, spread_bps, bid_rows, ask_rows)；未就绪 None。

        agg_mid：聚合专用 mid。训练侧 vwap/d_bps/band 过滤用的是 band 行自带的
        mid 列（f32 存储），与 mid 表的 f64 ob_mid 有 ~1e-7 相对差；PARITY 重放
        时注入 anchor_agg_mid 逐位对齐，真实 live 无锚定时 agg_mid = mid。"""
        if not self.ready or not self.bids or not self.asks:
            return None
        bb, ba = max(self.bids), min(self.asks)
        if self.anchor_mid is not None:
            mid = self.anchor_mid
            spread_bps = self.anchor_spread_bps
        else:
            mid = (bb + ba) / 2
            if mid <= 0:
                return None
            spread_bps = (ba - bb) / mid * 1e4
        agg_mid = self.anchor_agg_mid if self.anchor_agg_mid is not None else mid
        lo, hi = agg_mid * (1 - BAND_FRAC), agg_mid * (1 + BAND_FRAC)
        bids = [(p, q) for p, q in self.bids.items() if lo <= p <= hi and q > 0]
        asks = [(p, q) for p, q in self.asks.items() if lo <= p <= hi and q > 0]
        if not bids or not asks:
            return None
        return mid, agg_mid, spread_bps, bids, asks


# ---------------- L1 截面（对齐 ob_features.py） ----------------
def _bin(scal):
    for i, e in enumerate(BIN_EDGES):
        if scal < e:
            return i
    return 4


def l1_row(book, sigma):
    """盘口快照 → L1 特征 dict（无前缀）；book 未就绪返回 None。"""
    snap = book.snapshot()
    if snap is None:
        return None
    mid, agg_mid, spread_bps, bids, asks = snap
    rows = [(0, px, q) for px, q in bids] + [(1, px, q) for px, q in asks]
    agg = {}                                 # (side,b) -> [q_sum,n,qx,q_max,q2,d_at_maxq]
    for sc, px, q in rows:
        d_bps = abs(px - agg_mid) / agg_mid * 1e4
        b = _bin(d_bps / sigma)
        a = agg.setdefault((sc, b), [0.0, 0, 0.0, 0.0, 0.0, None])
        a[0] += q
        a[1] += 1
        a[2] += q * px
        if q > a[3]:
            a[3] = q
            a[5] = d_bps
        a[4] += q * q
    def g(sc, b, i):
        a = agg.get((sc, b))
        return a[i] if a else None
    out = {"mid": mid, "sigma_bps": sigma, "missing": 0}
    for s, sc in (("bid", 0), ("ask", 1)):
        for b, bn in enumerate(BIN_NAMES):
            a = agg.get((sc, b))
            out[f"q_{s}_{bn}"] = a[0] if a else 0.0
            out[f"n_{s}_{bn}"] = a[1] if a else 0
            out[f"vwap_{s}_{bn}_bps"] = ((a[2] / a[0] - agg_mid) / agg_mid * 1e4) if a else None
    def qsum(s, bins):
        return sum(out[f"q_{s}_{b}"] for b in bins)
    qx_tot = {}
    for s, sc in (("bid", 0), ("ask", 1)):
        q_t = qsum(s, BIN_NAMES)
        n_t = sum(out[f"n_{s}_{b}"] for b in BIN_NAMES)
        qx = sum((agg[(sc, b)][2] for b in range(5) if (sc, b) in agg), 0.0)
        qx_tot[s] = qx
        q2 = sum((agg[(sc, b)][4] for b in range(5) if (sc, b) in agg), 0.0)
        qmax = max((agg[(sc, b)][3] for b in range(5) if (sc, b) in agg), default=0.0)
        dm = None
        best = None
        for b in range(5):
            a = agg.get((sc, b))
            if a and (best is None or a[3] > best[0]):
                best = (a[3], a[5])
        if best and best[1] is not None:
            dm = best[1]
        out[f"q_{s}"] = q_t
        out[f"n_{s}"] = n_t
        out[f"qmax_{s}"] = qmax
        out[f"qmax_dist_bps_{s}"] = dm
        out[f"qmean_{s}"] = q_t / n_t if n_t else None
        out[f"hhi_{s}"] = q2 / q_t ** 2 if q_t else None
        out[f"qmax_ratio_{s}"] = qmax * n_t / q_t if q_t else None
        m_ = q_t / n_t if n_t else None
        var = q2 / n_t - (q_t / n_t) ** 2 if n_t else None
        out[f"qcv_{s}"] = math.sqrt(var) / m_ if var is not None and m_ and var >= 0 else None
    qb, qa = out["q_bid"], out["q_ask"]
    nb, na = out["n_bid"], out["n_ask"]
    def obi(b, a):
        return (b - a) / (b + a) if (b + a) else None
    out["spread_bps"] = spread_bps
    out["obi_total"] = obi(qb, qa)
    out["obi_v0"] = obi(out["q_bid_v0"], out["q_ask_v0"])
    out["obi_near"] = obi(qsum("bid", NEAR), qsum("ask", NEAR))
    out["obi_far"] = obi(qsum("bid", FAR), qsum("ask", FAR))
    # wmid 用「全带」两侧 VWAP（对齐训练侧 _qx_{side} 侧总量口径，不是 v0 桶）
    out["wmid_bps"] = (((qx_tot["ask"] / qa) * qb + (qx_tot["bid"] / qb) * qa)
                       / (qb + qa) - agg_mid) / agg_mid * 1e4 if (qb and qa) else None
    ib = 10.0 / qsum("bid", UPTO) if qsum("bid", UPTO) else None
    ia = 10.0 / qsum("ask", UPTO) if qsum("ask", UPTO) else None
    out["impact_bid_bps_per_btc"] = ib
    out["impact_ask_bps_per_btc"] = ia
    out["depth_conc_bid"] = qsum("bid", NEAR) / qb if qb else None
    out["depth_conc_ask"] = qsum("ask", NEAR) / qa if qa else None
    out["levels_ratio"] = nb / na if na else None
    out["obi_tilt"] = (out["obi_far"] - out["obi_near"]
                       if out["obi_far"] is not None and out["obi_near"] is not None else None)
    out["impact_imb"] = ((ib - ia) / (ib + ia)
                         if ib is not None and ia is not None and (ib + ia) else None)
    return out


# ---------------- 滚动层（对齐 ob_rolling.py） ----------------
class Roller:
    """单市场滚动状态：mid 序列 + 每分钟 L1 行，窗口按日历时间。"""

    def __init__(self, name):
        self.name = name
        self.mids = {}          # ct -> mid（仅 L1 存在的分钟）
        self.rows = {}          # ct -> L1 dict（缺失分钟存 {"missing":1}）
        self.sigma_hist = []    # 已算出的 sigma（用于空窗兜底中位数）
        self.mid_seq = []       # [(ct, mid)] 升序（行窗口 σ 取「之前最近 31 个」用）

    def store(self, ct, row):
        self.rows[ct] = row
        if row.get("mid") is not None:
            if ct not in self.mids:
                self.mid_seq.append((ct, row["mid"]))
            self.mids[ct] = row["mid"]
        cutoff = ct - KEEP_DAYS * 86_400_000
        for old in [k for k in self.rows if k < cutoff]:
            del self.rows[old]
        for old in [k for k in self.mids if k < cutoff]:
            del self.mids[old]
        while self.mid_seq and self.mid_seq[0][0] < cutoff:
            self.mid_seq.pop(0)

    def ret(self, ct):
        """1m 收益（pct_change 口径，bps）；本分钟或上一分钟缺 L1 → None。

        公式 (a-b)/b 与 polars pct_change 逐位一致（a/b-1 在末位 ulp 上不同）。"""
        a = self.mids.get(ct)
        b = self.mids.get(ct - MS_MIN)
        if a is None or b is None:
            return None
        return (a - b) / b * 1e4

    def sigma(self, ct):
        """σ = 之前最近 31 个存在的 mid 的 30 个对数收益样本 std（行窗口口径）。

        对齐训练侧 ob_features._sigma_from_mid：rolling_std(30).shift(1) 是
        **行窗口**（跨缺口的相邻存在行照算收益，当前行 mid 不参与，防前视）；
        序列开头不足 31 个 mid 时用 sigma_hist 中位数兜底（参照端填全月中位数，
        仅影响启动段，PARITY 报告单独量化）。"""
        prev = []
        for j in range(len(self.mid_seq) - 1, -1, -1):
            c, m = self.mid_seq[j]
            if c >= ct:
                continue
            prev.append(m)
            if len(prev) >= SIGMA_WINDOW + 1:
                break
        prev.reverse()
        if len(prev) >= SIGMA_WINDOW + 1:
            rs = [math.log(prev[i + 1] / prev[i]) * 1e4
                  for i in range(SIGMA_WINDOW)]
            s = statistics.stdev(rs)
        else:
            s = (statistics.median(self.sigma_hist[-500:])
                 if self.sigma_hist else None)
        if s is None or s < SIGMA_FLOOR:
            s = SIGMA_FLOOR
        self.sigma_hist.append(s)
        if len(self.sigma_hist) > 2000:
            del self.sigma_hist[:1000]
        return s

    def _win(self, ct, minutes):
        """(ct - minutes, ct] 内各分钟的行（含本分钟，缺失分钟被跳过）。"""
        for i in range(minutes):
            r = self.rows.get(ct - i * MS_MIN)
            if r is not None and not r.get("missing"):
                yield ct - i * MS_MIN, r

    def l2(self, ct, row):
        """在 L1 行上补差分/滚动/z/波动档特征（键名无前缀，与 ob_f_/ob_s_ 拼接）。"""
        ret = self.ret(ct)
        row["ret_1m_bps"] = ret
        # 当前行提前入 rows：_win 的窗口 (t-w, t] 必须含本分钟
        # （对齐 polars rolling(period) 的右闭窗口；此前 rows[ct] 在 store 时才
        #   写入，导致 rv/obi_mean/std/spread_std/impact_mean 全部漏掉当前行）
        self.rows[ct] = row
        prev = self.rows.get(ct - MS_MIN) or {}
        prev5 = self.rows.get(ct - 5 * MS_MIN) or {}
        if row.get("missing"):
            for k in ("dobi_1m", "dobi_5m", "ddepth_bid_1m", "ddepth_ask_1m",
                      "ddepth_bid_5m", "dwmid_1m", "dspread_1m", "rv_5m_bps",
                      "obi_mean_5m", "obi_std_5m", "spread_mean_5m", "spread_std_5m",
                      "impact_mean_5m", "rv_15m_bps", "obi_mean_15m", "obi_std_15m",
                      "spread_mean_15m", "spread_std_15m", "impact_mean_15m",
                      "obi_z_5m", "obi_z_15m", "spread_z_15m", "vol_med_7d_bps",
                      "vol_med_60m_bps", "vol_ratio", "vol_bucket", "ret_vol_norm"):
                row[k] = None
            return row
        row["dobi_1m"] = (row["obi_total"] - prev["obi_total"]
                          if prev.get("obi_total") is not None else None)
        row["dobi_5m"] = (row["obi_total"] - prev5["obi_total"]
                          if prev5.get("obi_total") is not None else None)
        for k, kk in (("ddepth_bid_1m", "q_bid"), ("ddepth_ask_1m", "q_ask")):
            row[k] = (row[kk] - prev[kk]
                      if prev.get(kk) is not None and row.get(kk) is not None else None)
        p5 = self.rows.get(ct - 5 * MS_MIN) or {}
        row["ddepth_bid_5m"] = (row["q_bid"] - p5["q_bid"]
                                if p5.get("q_bid") is not None and row.get("q_bid") is not None
                                else None)
        row["dwmid_1m"] = (row["wmid_bps"] - prev["wmid_bps"]
                           if prev.get("wmid_bps") is not None
                           and row.get("wmid_bps") is not None else None)
        row["dspread_1m"] = (row["spread_bps"] - prev["spread_bps"]
                             if prev.get("spread_bps") is not None
                             and row.get("spread_bps") is not None else None)

        def win_stat(minutes, key, fn, min_n=2):
            vals = [r[key] for _, r in self._win(ct, minutes) if r.get(key) is not None]
            return fn(vals) if len(vals) >= min_n else None

        mean = lambda v: sum(v) / len(v)
        def std(v):
            if len(v) < 2:
                return None
            m = sum(v) / len(v)
            return math.sqrt(sum((x - m) ** 2 for x in v) / (len(v) - 1))
        for lbl, minutes in (("5m", 5), ("15m", 15)):
            row[f"rv_{lbl}_bps"] = win_stat(minutes, "ret_1m_bps", std)
            row[f"obi_mean_{lbl}"] = win_stat(minutes, "obi_total", mean, 1)
            row[f"obi_std_{lbl}"] = win_stat(minutes, "obi_total", std)
            row[f"spread_mean_{lbl}"] = win_stat(minutes, "spread_bps", mean, 1)
            row[f"spread_std_{lbl}"] = win_stat(minutes, "spread_bps", std)
        # impact 均值（_impact = 两边 impact 的均值，L1 行内现算）
        imp = ((row["impact_bid_bps_per_btc"] + row["impact_ask_bps_per_btc"]) / 2
               if row.get("impact_bid_bps_per_btc") is not None
               and row.get("impact_ask_bps_per_btc") is not None else None)
        for lbl, minutes in (("5m", 5), ("15m", 15)):
            vals = [((r["impact_bid_bps_per_btc"] + r["impact_ask_bps_per_btc"]) / 2)
                    for _, r in self._win(ct, minutes)
                    if r.get("impact_bid_bps_per_btc") is not None
                    and r.get("impact_ask_bps_per_btc") is not None]
            row[f"impact_mean_{lbl}"] = mean(vals) if len(vals) >= 1 else None
        row["obi_z_5m"] = ((row["obi_total"] - row["obi_mean_5m"]) / row["obi_std_5m"]
                           if row.get("obi_std_5m") else None)
        row["obi_z_15m"] = ((row["obi_total"] - row["obi_mean_15m"]) / row["obi_std_15m"]
                            if row.get("obi_std_15m") else None)
        row["spread_z_15m"] = ((row["spread_bps"] - row["spread_mean_15m"])
                               / row["spread_std_15m"]
                               if row.get("spread_std_15m") else None)
        # 波动档（窗口闭合语义对齐 polars rolling 默认 (t-period, t]：含当前行）
        def med_absret(minutes, start=0):
            vals = []
            i = start
            while i * MS_MIN <= minutes * MS_MIN:
                r = self.ret(ct - i * MS_MIN)
                if r is not None:
                    vals.append(abs(r))
                i += 1
            return statistics.median(vals) if vals else None
        m7 = med_absret(7 * 1440, start=1)   # shift(1)：窗口 (t-1-7d, t-1]
        # 训练侧 period="7d" = 10080 分钟；KEEP_DAYS=8 只是留存上限，窗口必须 7d
        m60 = med_absret(59)                          # (t-60m, t] 含本分钟 ret
        row["vol_med_7d_bps"] = m7
        row["vol_med_60m_bps"] = m60
        row["vol_ratio"] = (m60 / m7 if (m7 and m60) else None)
        ratio = row["vol_ratio"]
        if ratio is None:
            row["vol_bucket"] = None
        else:
            bkt = len(VOL_MULTS)
            for i in range(len(VOL_MULTS) - 1, -1, -1):
                if ratio < VOL_MULTS[i]:
                    bkt = i
            row["vol_bucket"] = bkt
        row["ret_vol_norm"] = (ret / m7 if (ret is not None and m7) else None)
        return row


# ---------------- 特征装配 + WS 管线 ----------------
class ObFeed:
    """双市场盘口 WS + um K 线 WS；K 线收盘事件驱动特征生成。

    callback(ct, feat_dict, ws_close) 在 WS 线程内调用（feat_dict 全量 185+ 列，
    含 ob_f_/ob_s_ 前缀与跨所列；调用方按模型 feats 顺序取列）。
    """

    def __init__(self, cb, seed_csv: Path | None = SEED_CSV):
        self.cb = cb
        self.books = {
            "f": Book("fut", FUT_DEPTH_REST, FUT_DEPTH_WS),
            "s": Book("spot", SPOT_DEPTH_REST, SPOT_DEPTH_WS),
        }
        self.roll = {"f": Roller("f"), "s": Roller("s")}
        self.last_vec = None
        self.last_ct = None
        self.ws_close = None
        self.closed_map = {}                 # ct -> close（近期收盘K线，供 WS 结算）
        self._last_persist = 0.0
        if seed_csv and seed_csv.exists():
            try:
                self._seed(seed_csv)
            except Exception as e:
                log(f"seed 失败（忽略，滚动特征将冷启动）: {e}")
        if PERSIST_PATH.exists():
            try:
                self._load_persist()      # 上次运行的 mids 快照（比 seed 新）
            except Exception as e:
                log(f"mids_live.json 加载失败（忽略）: {e}")

    def _seed(self, path):
        n = 0
        filled = 0
        with open(path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                ct = int(r["close_time"])
                for p, k in (("f", "ob_f_mid"), ("s", "ob_s_mid")):
                    v = float(r[k]) if r.get(k) else None
                    if v:
                        self.roll[p].mids[ct] = v
                        filled += 1
                n += 1
        for roll in self.roll.values():
            roll.mid_seq = sorted(roll.mids.items())
        log(f"seed mids: {n} 分钟，实际回填 {filled} 条（σ/波动中位数基准）")

    def _load_persist(self):
        """恢复上次落盘的 mids 快照：重启后 σ / vol_med_7d 立即有近期数据。"""
        d = json.loads(PERSIST_PATH.read_text(encoding="utf-8"))
        n = 0
        for k, ms in d.get("mids", {}).items():
            roll = self.roll.get(k)
            if roll is None:
                continue
            for ct, v in ms.items():
                roll.mids[int(ct)] = float(v)
                n += 1
        log(f"mids_live 恢复 {n} 条（落盘时刻 {d.get('saved_ms')}）")
        for roll in self.roll.values():
            roll.mid_seq = sorted(roll.mids.items())

    def _persist(self):
        cutoff = time.time() * 1000 - KEEP_DAYS * 86_400_000
        mids = {k: {str(ct): v for ct, v in roll.mids.items() if ct >= cutoff}
                for k, roll in self.roll.items()}
        tmp = PERSIST_PATH.with_name(PERSIST_PATH.name + ".tmp")
        tmp.write_text(json.dumps({"saved_ms": int(time.time() * 1000), "mids": mids}),
                       encoding="utf-8")
        tmp.replace(PERSIST_PATH)       # 原子替换，避免写一半被读坏

    # ---- 特征装配 ----
    def _snapshot_row(self, key, ct, sigma=None):
        book = self.books[key]
        roll = self.roll[key]
        if sigma is None:
            sigma = roll.sigma(ct)      # σ 先算（当前行 mid 不参与，对齐 shift(1)）
        row = l1_row(book, sigma)
        if row is None:
            row = {"missing": 1}
        else:
            # 本分钟 mid 提前入库：l2 的 ret(ct) 与 m60 需要它
            # （与训练侧 reindex 后 pct_change 语义一致；σ 已算完，无前视）
            roll.mids[ct] = row["mid"]
        row = roll.l2(ct, row)
        roll.store(ct, row)
        return row

    def build(self, ct, sigma_map=None):
        fr = self._snapshot_row(
            "f", ct, sigma_map.get(("f", ct)) if sigma_map else None)
        sr = self._snapshot_row(
            "s", ct, sigma_map.get(("s", ct)) if sigma_map else None)
        vec = {}
        for pref, row in (("ob_f_", fr), ("ob_s_", sr)):
            for k, v in row.items():
                vec[pref + k] = v
        fm = vec.get("ob_f_mid")
        sm = vec.get("ob_s_mid")
        vec["ob_basis_bps"] = ((fm - sm) / sm * 1e4
                               if fm is not None and sm else None)
        fq = vec.get("ob_f_q_bid")
        fa = vec.get("ob_f_q_ask")
        sq = vec.get("ob_s_q_bid")
        sa = vec.get("ob_s_q_ask")
        vec["ob_depth_ratio_f_s"] = ((fq + fa) / (sq + sa)
                                     if None not in (fq, fa, sq, sa) and (sq + sa) else None)
        fs = vec.get("ob_f_spread_bps")
        ss = vec.get("ob_s_spread_bps")
        vec["ob_spread_ratio_f_s"] = (fs / ss if (fs is not None and ss) else None)
        fre = vec.get("ob_f_ret_1m_bps")
        sre = vec.get("ob_s_ret_1m_bps")
        vec["ob_lead_f_s_bps"] = (fre - sre
                                  if fre is not None and sre is not None else None)
        return vec

    # ---- asyncio 管线 ----
    def start(self):
        threading.Thread(target=self.run_forever, name="ob-feed", daemon=True).start()

    def run_forever(self):
        while True:
            try:
                asyncio.run(self._main())
            except Exception as e:
                log(f"ws loop 退出重启: {e}")
                time.sleep(5)

    async def _main(self):
        loop = asyncio.get_event_loop()
        import websockets
        async def reader(url, on_msg):
            while True:
                try:
                    async with websockets.connect(url, max_size=2 ** 24,
                                                  ping_interval=20) as ws:
                        log(f"ws 已连接: {url.split('/ws/')[-1]}")
                        async for raw in ws:
                            on_msg(json.loads(raw))
                except Exception as e:
                    log(f"ws 断开重连: {e}")
                    await asyncio.sleep(3)
        def depth_msg(key):
            def h(m):
                ev = m.get("data", m)
                if ev.get("e") == "depthUpdate" or "b" in ev:
                    self.books[key].apply(ev)
            return h
        def kline_msg(m):
            d = m.get("data", m)
            k = d.get("k")
            if k and k.get("x"):
                try:
                    self._on_close(k)
                except Exception as e:
                    log(f"特征生成异常: {e}")
        await asyncio.gather(
            reader(self.books["f"].ws_url, depth_msg("f")),
            reader(self.books["s"].ws_url, depth_msg("s")),
            reader(UM_KLINE_WS, kline_msg),
        )

    def _on_close(self, k):
        ct = int(k["t"]) + MS_MIN
        self.closed_map[ct] = float(k["c"])
        if len(self.closed_map) > 240:
            for old in sorted(self.closed_map)[:-120]:
                del self.closed_map[old]
        if self.last_ct == ct:
            return                     # 同一根的重复收盘推送
        t0 = time.time()
        vec = self.build(ct)
        self.last_ct = ct
        self.last_vec = vec
        self.ws_close = float(k["c"])
        dt_ms = (time.time() - t0) * 1000
        if (ct // 1000) % 30 == 0:
            log(f"bar {ct} 特征 {dt_ms:.0f}ms "
                f"mid_f={vec.get('ob_f_mid')} mid_s={vec.get('ob_s_mid')}")
        try:
            self.cb(ct, vec, self.ws_close)
        except Exception as e:
            log(f"callback 异常: {e}")
        if time.time() - self._last_persist >= PERSIST_EVERY_S:
            self._last_persist = time.time()
            try:
                self._persist()          # mids 定期落盘（重启不冷启动）
            except Exception as e:
                log(f"mids 持久化失败: {e}")
