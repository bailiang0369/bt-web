#!/usr/bin/env python3
"""49 列 K 线特征的纯 Python 增量计算（polars 版 kl.build + add_flow 的移植）。

口径来源（必须逐位对齐，改任何一行都要先对照）：
  - morph/kline_long.py::build   —— lg_ret/madev/maslope/rv/pos/er/季节/basis/zret/rvr
  - morph/h10_signal.py::add_flow —— lg_flow_um/spot/div + 15/60min 滚动
  - live_sim/paper_runner.py::to_df —— 输入列语义（close_time = open_time + 60000）

训练数据无 volume 列（pick() 返回 None），因此 volz/volratio/volprice/taker 系列
不在 meta.feats 里，本模块不实现。所需输入每根 bar 仅 7 个字段：
  close_time, close, spot_close, um_buy_vol, um_sell_vol, spot_buy_vol, spot_sell_vol

滚动统计均为「含当前行的完整窗口」，与 polars rolling_* 一致；ddof=1（样本标准差）。
推理时缓冲区始终 ≥ ROLL_DAYS*1440 行，min_samples 条件天然满足，无需处理 null。
"""
from __future__ import annotations

import math
import threading
from collections import deque

TWO_PI = 2.0 * math.pi
MS_MIN = 60_000

RET_KS = (5, 15, 30, 60, 120, 240, 480, 1440)
MA_NS = (15, 60, 240, 1440)
RV_NS = (15, 60, 240, 1440)
POS_NS = (60, 240, 1440)
ER_NS = (60, 240)
FLOW_NS = (15, 60)
RVR_PAIRS = ((15, 60), (60, 240), (240, 1440))
ZRET_NS = (15, 60, 240, 1440)

MAX_WINDOW = 1440
KEEP = MAX_WINDOW + 8          # r1/basis/div 等派生序列保留长度（滚动窗最大 1440）
KEEP_CLOSE = 2 * MAX_WINDOW + 16  # close/ct 需保留 maslope1440 的 t-1440 处 MA 窗口

# close 的滚动统计窗口（madev/maslope 用 MA_NS；rv 用 r1 的 RV_NS；pos 用 POS_NS）
CLOSE_WINDOWS = sorted(set(MA_NS) | set(POS_NS))


def _mean(seq) -> float:
    return math.fsum(seq) / len(seq)


def _std1(seq, m: float) -> float:
    """样本标准差（ddof=1）。等价 polars rolling_std 默认。"""
    s2 = math.fsum(x * x for x in seq)
    n = len(seq)
    var = (s2 - n * m * m) / (n - 1)
    return math.sqrt(var) if var > 0 else 0.0


class FeatureEngine:
    """逐根 bar 喂入，喂完调用 last_features() 取最新一根的 49 列特征。

    初始化时先 feed 全量预热历史（≥3000 行，推荐 5 天 7200 行），
    之后每分钟 feed 一根新 bar 即可，全部增量维护。
    """

    def __init__(self):
        # 所有序列统一 maxlen：close 需要 KEEP_CLOSE（maslope1440 的 t-1440 处 MA），
        # 派生序列跟随同一长度以保证 t 索引全局一致
        self.ct: deque = deque(maxlen=KEEP_CLOSE)          # close_time (ms, 归一化口径)
        self.close: deque = deque(maxlen=KEEP_CLOSE)
        self.spot_close: deque = deque(maxlen=KEEP_CLOSE)
        self.ub: deque = deque(maxlen=KEEP_CLOSE)          # um_buy_vol
        self.us: deque = deque(maxlen=KEEP_CLOSE)          # um_sell_vol
        self.sb: deque = deque(maxlen=KEEP_CLOSE)          # spot_buy_vol
        self.ss: deque = deque(maxlen=KEEP_CLOSE)          # spot_sell_vol
        self.r1: deque = deque(maxlen=KEEP_CLOSE)          # log 收益 bps
        self.basis: deque = deque(maxlen=KEEP_CLOSE)       # 期现基差 bps
        self.um: deque = deque(maxlen=KEEP_CLOSE)          # um 主动失衡
        self.div: deque = deque(maxlen=KEEP_CLOSE)         # um-spot 失衡差
        self.n = 0
        self.mu = threading.RLock()     # runner 线程与 live_ws 线程并发访问保护
        self._prov = False                                  # 是否有未提交的临时行
        self._prov_ct: int | None = None                    # 临时行 ct（防误删提交行）

    def feed(self, ct: int, close: float, spot_close: float,
             um_buy: float, um_sell: float, spot_buy: float, spot_sell: float) -> None:
        with self.mu:
            self._feed_locked(ct, close, spot_close, um_buy, um_sell,
                              spot_buy, spot_sell)

    def _feed_locked(self, ct: int, close: float, spot_close: float,
                     um_buy: float, um_sell: float, spot_buy: float,
                     spot_sell: float) -> None:
        prev_close = self.close[-1] if self.close else None
        if prev_close:
            self.r1.append(math.log(close / prev_close) * 1e4)
        elif self.n == 0:
            self.r1.append(0.0)  # 首行占位（与 polars shift 产生的 null 不同，但窗口外）
        b = (close / spot_close - 1.0) * 1e4 if spot_close else float("nan")
        self.basis.append(b)
        umi = (um_buy - um_sell) / (um_buy + um_sell + 1e-9)
        spi = (spot_buy - spot_sell) / (spot_buy + spot_sell + 1e-9)
        self.um.append(umi)
        self.div.append(umi - spi)
        self.ct.append(ct)
        self.close.append(close)
        self.spot_close.append(spot_close)
        self.ub.append(um_buy)
        self.us.append(um_sell)
        self.sb.append(spot_buy)
        self.ss.append(spot_sell)
        self.n += 1

    @property
    def ready(self) -> bool:
        return self.n >= 3000

    # ---------- 临时行（forming bar 实时预测用） ----------
    # set_provisional 反复替换当前未收盘 bar；commit 收盘后保留；discard 丢弃。
    # 临时行与正式行占用同样的 deque 槽位，last_features 直接对其计算。

    def set_provisional(self, ct: int, close: float, spot_close: float,
                        um_buy: float, um_sell: float, spot_buy: float,
                        spot_sell: float) -> None:
        with self.mu:
            # 仅当最后一行确实是本临时行时才弹出；REST 已提交本 bar 时保留提交行
            if self._prov and self.ct and self.ct[-1] == self._prov_ct:
                self._discard_locked()
            self._prov = True
            self._prov_ct = ct
            self._feed_locked(ct, close, spot_close, um_buy, um_sell,
                              spot_buy, spot_sell)

    def discard_provisional(self) -> None:
        with self.mu:
            self._discard_locked()

    def _discard_locked(self) -> None:
        if not self._prov:
            return
        if not self.ct or self.ct[-1] != self._prov_ct:
            self._prov = False      # 临时行位置已被提交行覆盖，无需弹出
            return
        for d in (self.ct, self.close, self.spot_close, self.ub, self.us,
                  self.sb, self.ss, self.r1, self.basis, self.um, self.div):
            d.pop()
        self.n -= 1
        self._prov = False

    def commit_provisional(self) -> None:
        """bar 收盘：临时行转正。"""
        self._prov = False

    def last_features(self) -> dict:
        """返回最新一根 bar 的全部 49 列特征（键 = meta.feats 名，跨线程安全）。"""
        with self.mu:
            return self._last_features()

    def _last_features(self) -> dict:
        t = len(self.close) - 1
        c = self.close[t]
        r1 = self.r1
        r1l = list(r1)
        cl = list(self.close)
        f: dict = {}

        # 1) 多尺度动量 lg_ret{k}（close/close.shift(k) 的 log）
        for k in RET_KS:
            f[f"lg_ret{k}"] = math.log(c / self.close[t - k]) * 1e4

        # 2) 均线结构（ma 含当前行；slope 用 t-n 处的 ma）
        ma_cache: dict[int, float] = {}
        for w in MA_NS:
            ma = _mean(cl[t - w + 1: t + 1])
            ma_cache[w] = ma
            f[f"lg_madev{w}"] = (c / ma - 1.0) * 1e4
            ma_prev = _mean(cl[t - w - w + 1: t - w + 1])
            f[f"lg_maslope{w}"] = (ma / ma_prev - 1.0) * 1e4

        # 3) 波动结构 lg_rv{n}（r1 的滚动样本标准差，窗口含当前行）
        rv_cache: dict[int, float] = {}
        for w in RV_NS:
            win = r1l[-w:]
            m = _mean(win)
            rv_cache[w] = _std1(win, m)
            f[f"lg_rv{w}"] = rv_cache[w]

        # 4) 位置 lg_pos{n}
        for w in POS_NS:
            win = cl[-w:]
            lo, hi = min(win), max(win)
            f[f"lg_pos{w}"] = (c - lo) / (hi - lo + 1e-9)

        # 5) 效率比 lg_er{n}
        for w in ER_NS:
            win = r1l[-w:]
            s = math.fsum(win)
            sa = math.fsum(abs(x) for x in win)
            f[f"lg_er{w}"] = abs(s) / (sa + 1e-9)

        # 6) 季节性
        ct = self.ct[t]
        hour = (ct // 3_600_000) % 24
        dow = (ct // 86_400_000) % 7
        f["lg_hour_sin"] = math.sin(hour * TWO_PI / 24)
        f["lg_hour_cos"] = math.cos(hour * TWO_PI / 24)
        f["lg_dow_sin"] = math.sin(dow * TWO_PI / 7)
        f["lg_dow_cos"] = math.cos(dow * TWO_PI / 7)
        f["lg_funding_phase"] = float((ct // MS_MIN) % 1440 % 480)

        # 7) 基差
        b = self.basis[t]
        f["lg_basis"] = b
        f["lg_basis_chg60"] = b - self.basis[t - 60]
        f["lg_basis_ma60"] = _mean(list(self.basis)[-60:])

        # 8) zret / rvr
        for w in ZRET_NS:
            f[f"lg_zret{w}"] = f[f"lg_ret{w}"] / (rv_cache[w] + 1e-9)
        for a, bb in RVR_PAIRS:
            f[f"lg_rvr{a}_{bb}"] = rv_cache[a] / (rv_cache[bb] + 1e-9)

        # 9) flow（add_flow）
        um, div = self.um, self.div
        f["lg_flow_um"] = um[t]
        f["lg_flow_spot"] = (self.sb[t] - self.ss[t]) / (self.sb[t] + self.ss[t] + 1e-9)
        f["lg_flow_div"] = div[t]
        for w in FLOW_NS:
            uml, divl = list(um), list(div)
            f[f"lg_flow_um{w}"] = _mean(uml[-w:])
            win = divl[-w:]
            f[f"lg_flow_div{w}"] = _mean(win)
            m = _mean(win)
            f[f"lg_flow_divstd{w}"] = _std1(win, m)

        return f
