#!/usr/bin/env python3
"""bt_web.ob_live 订单簿特征管线的逐位校验（上线验收关卡，Kaggle CPU 跑）。

窗口：2026-11 最后 4 天（close_time ∈ [11-27 00:00, 12-01 00:00)，5760 分钟）。

对比内容
--------
B) 参照复现（harness 自检）：ob-features-vol8 发布的 L1 → _reindex/build_l2/_cross
   vs ob-dataset-vol8 发布的最终 185 列。应逐位为 0 差异（同代码同输入），
   差异非 0 说明 harness 的参照装配与生产不一致，先修 harness。
A) 特征重放（主门禁）：data-2026-11 日包 band+mid（fut+spot）→ bt_web.ob_live
   （Book/l1_row/Roller/build）逐分钟重放 vs 发布最终 185 列。
   - Mode A：σ 用参照 _sigma_from_mid(f64) 注入 —— 隔离 L1 聚合逻辑差异；
   - Mode B：σ 用 live Roller 自产（行窗口口径）—— 量化剩余差异。
   发布端特征为 float32，理论下限 ~1e-7 相对差；判据放宽到 1e-5。
C) 端到端：两套特征分别喂 h3ob 5 seeds（bt_web.lgb_txt）→ Δp 分布 +
   阈值闸门翻单数（模型层的业务影响）。

已知不对齐项（只影响缺分钟行自身，live 从不在缺分钟行上出预测）：
  缺失分钟行的滚动列参照端有值（rolling 跳过 null 邻行）、live 端为 None——
  对比时跳过 ob_f_mid 为 null 的行。

运行：bn_bt/kaggle_launcher.py --project obparity
（bootstrap 克隆 bn_bt + bt_web + bn_hisdata；~520MB 下载 + 约 20 分钟重放推理）
"""
from __future__ import annotations

import json
import math
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

T0 = time.time()

ROOT_BN = "/tmp/bn_bt"
ROOT_WEB = "/tmp/bt-web"
ROOT_HIS = "/tmp/bn_hisdata"
for p in (ROOT_BN, ROOT_WEB, ROOT_HIS):
    sys.path.insert(0, p)
sys.path.insert(0, ROOT_HIS + "/features")   # 参照模块按 features/ 目录平铺导入

DL = "https://github.com/bailiang0369/bn_hisdata/releases/download"
MONTH = "2026-11"
DAYS = [f"2026-11-{d:02d}" for d in range(26, 31)]       # band 日包（对比窗 + 热身）
ALL_DAYS = [f"2026-11-{d:02d}" for d in range(1, 31)]    # mid 日包（σ 全月）
DATA = Path("/tmp/obp")
MS_MIN = 60_000
COMPARE_MS = 4 * 86_400_000
MONTH_END = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp() * 1000)
T0C = MONTH_END - COMPARE_MS            # 对比窗口起点（close_time）
REPLAY_FROM = T0C - 16 * MS_MIN         # 重放起点（15m 窗口 + 1 分钟余量）
REL_TOL = 1e-5

MODELS = Path(ROOT_BN) / "paper_models" / "h3ob"


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


def download(url: str, dest: Path) -> Path:
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dest)
    return dest


def fetch_data():
    """下载并解压日包（全部 30 天取 mid，最后 5 天再取 band）+ 3 个参照 parquet。"""
    jobs = []
    for d in ALL_DAYS:
        jobs.append((f"{DL}/data-{MONTH}/{d}.zip", DATA / "zip" / f"{d}.zip"))
    for ex in ("binance_futures", "binance_spot"):
        jobs.append((f"{DL}/ob-features-vol8/ob_features_{ex}_{MONTH}.parquet",
                     DATA / f"ob_features_{ex}_{MONTH}.parquet"))
    jobs.append((f"{DL}/ob-dataset-vol8/ob_BTCUSDT_{MONTH}.parquet",
                 DATA / f"ob_BTCUSDT_{MONTH}.parquet"))

    def _one(job):
        url, dest = job
        if not dest.exists():
            download(url, dest)
        return dest.name

    with ThreadPoolExecutor(max_workers=8) as pool:
        for name in pool.map(_one, jobs):
            log(f"downloaded {name}")

    for d in ALL_DAYS:
        zp = DATA / "zip" / f"{d}.zip"
        out = DATA / "day" / d
        if (out / "binance_futures_minute_band_mid.parquet").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zp) as z:
            if d in DAYS:                      # 对比窗：band + mid 全解
                z.extractall(out)
            else:                              # 其余天：只要 mid
                for m in z.namelist():
                    if m.endswith("minute_band_mid.parquet"):
                        z.extract(m, out)
        log(f"extracted {d}")


def main() -> None:
    import polars as pl
    from ob_features import build_l1, _sigma_from_mid
    from ob_rolling import build_l2, _reindex
    from build_ob_dataset import _cross, _prefix
    from bt_web.ob_live import ObFeed, Book
    from bt_web.lgb_txt import Ensemble

    fetch_data()

    day_dir = lambda d: DATA / "day" / d
    band_fut = [str(day_dir(d) / "binance_futures_minute_band.parquet") for d in DAYS]
    band_spot = [str(day_dir(d) / "binance_spot_minute_band.parquet") for d in DAYS]
    mid_fut = [str(day_dir(d) / "binance_futures_minute_band_mid.parquet")
               for d in ALL_DAYS]
    mid_spot = [str(day_dir(d) / "binance_spot_minute_band_mid.parquet")
                for d in ALL_DAYS]
    l1_fut_p = DATA / f"ob_features_binance_futures_{MONTH}.parquet"
    l1_spot_p = DATA / f"ob_features_binance_spot_{MONTH}.parquet"
    final_p = DATA / f"ob_BTCUSDT_{MONTH}.parquet"

    # ---------- B) 参照复现：released L1 → L2/cross vs released final ----------
    log("== B) 参照复现 ==")
    l1_f = pl.read_parquet(l1_fut_p).sort("close_time").unique(
        subset=["close_time"], keep="last")
    l1_s = pl.read_parquet(l1_spot_p).sort("close_time").unique(
        subset=["close_time"], keep="last")
    fut_df = _prefix(build_l2(_reindex(l1_f)), "ob_f_")
    spot_df = _prefix(build_l2(_reindex(l1_s)), "ob_s_")
    cross = _cross(fut_df, spot_df).filter(
        (pl.col("close_time") >= T0C) & (pl.col("close_time") < MONTH_END))
    final = pl.read_parquet(final_p).filter(
        (pl.col("close_time") >= T0C) & (pl.col("close_time") < MONTH_END))
    b_max, b_cols = compare_frames(cross, final, "复现")
    log(f"复现: {b_cols}/{len(final.columns) - 1} 列存在差异, max_rel={b_max:.3e}")

    # ---------- A) live 重放 ----------
    log("== A) live 重放 ==")
    # σ（f64，全月 mid 表，参照公式）——Mode A 注入
    mid_f = (pl.concat([pl.read_parquet(p) for p in mid_fut])
             .unique(subset=["bucket"], keep="any").sort("bucket"))
    mid_s = (pl.concat([pl.read_parquet(p) for p in mid_spot])
             .unique(subset=["bucket"], keep="any").sort("bucket"))
    sig_f = {int(r["bucket"]) + MS_MIN: float(r["sigma"])
             for r in _sigma_from_mid(mid_f).iter_rows(named=True)}
    sig_s = {int(r["bucket"]) + MS_MIN: float(r["sigma"])
             for r in _sigma_from_mid(mid_s).iter_rows(named=True)}
    sigma_map = {}
    for ct, v in sig_f.items():
        sigma_map[("f", ct)] = v
    for ct, v in sig_s.items():
        sigma_map[("s", ct)] = v

    # mid/spread 锚定表（训练口径的权威值来自 mid 表；book 最优价重算在
    # 少数重建伪影分钟上与 mid 表不一致 —— 实测 2026-11-30 futures 5/1464 分钟，
    # mid 差最大 4.95、spread 差 1.64bps）。live 实时路径的盘口最优价即真实
    # 最优价，锚定仅用于重放对齐。
    mid_map = {}
    for key, ms in (("f", mid_f), ("s", mid_s)):
        for r in ms.iter_rows(named=True):
            m, sp = float(r["mid"]), float(r["spread"])
            mid_map[(key, int(r["bucket"]) + MS_MIN)] = (m, sp / m * 1e4)

    # mids 热身（released L1 的 ob_mid，f64）：REPLAY_FROM 之前的整月
    mids_f = {int(r["close_time"]): float(r["ob_mid"])
              for r in l1_f.iter_rows(named=True) if r["ob_mid"] is not None}
    mids_s = {int(r["close_time"]): float(r["ob_mid"])
              for r in l1_s.iter_rows(named=True) if r["ob_mid"] is not None}

    def make_feed():
        feed = ObFeed(lambda *a: None, seed_csv=None)
        feed.books = {"f": Book("fut", "", ""), "s": Book("spot", "", "")}
        for key, ms in (("f", mids_f), ("s", mids_s)):
            roll = feed.roll[key]
            roll.mids.update({ct: m for ct, m in ms.items() if ct < REPLAY_FROM})
            roll.mid_seq = sorted(roll.mids.items())
        return feed

    feedA = make_feed()      # Mode A：σ 注入
    feedB = make_feed()      # Mode B：live 自产 σ

    vecA: dict = {}
    vecB: dict = {}
    t_replay = time.time()
    warm: dict = {}          # 跨日 warmup：bucket → 行（生产按 [D, D+1) 切天，
                             # 前一天 23:59 的桶归属前一天文件，恰好作次日首分钟输入）
    for di, d in enumerate(DAYS):
        day_lo = int(datetime.strptime(d, "%Y-%m-%d").replace(
            tzinfo=timezone.utc).timestamp() * 1000)
        day_hi = day_lo + 86_400_000
        lo_ct = max(day_lo, REPLAY_FROM)
        # band → 每分钟 bid/ask 字典（按 (bucket, side, px) 去重，对齐 _scan_band；
        # 只加载归属当天的桶 [day_lo, day_hi)，与生产切天逻辑一致）
        band = {}
        for ex, key in (("futures", "f"), ("spot", "s")):
            b = (pl.scan_parquet(str(day_dir(d) /
                    f"binance_{ex}_minute_band.parquet"))
                 .filter((pl.col("bucket") >= day_lo) & (pl.col("bucket") < day_hi))
                 .unique(subset=["bucket", "side", "px"], keep="any")
                 .collect())
            for r in b.iter_rows(named=True):
                bucket = int(r["bucket"])
                d1 = band.setdefault(bucket, {"f": None, "s": None})
                if d1[key] is None:
                    d1[key] = ({}, {})
                px, q = float(r["px"]), float(r["q"])
                (d1[key][0] if r["side"] == "bid" else d1[key][1])[px] = q
        warm[day_hi - MS_MIN] = band.get(day_hi - MS_MIN)
        for ct in range(lo_ct, min(day_hi, MONTH_END), MS_MIN):
            bucket = ct - MS_MIN
            snap = band.get(bucket) or warm.get(bucket)
            for key in ("f", "s"):
                rows = (snap or {}).get(key)
                am = mid_map.get((key, ct))
                for fd in (feedA, feedB):
                    book = fd.books[key]
                    if rows:
                        book.bids, book.asks, book.ready = rows[0], rows[1], True
                    else:
                        book.bids, book.asks, book.ready = {}, {}, False
                    book.anchor_mid, book.anchor_spread_bps = \
                        am if am else (None, None)
            vecA[ct] = feedA.build(ct, sigma_map=sigma_map)
            vecB[ct] = feedB.build(ct)
        log(f"replayed {d} ({time.time() - t_replay:.0f}s)")
        del band

    # ---------- A) 对比 ----------
    log("== A) 对比（跳过 ob_f_mid 为 null 的缺分钟行）==")
    ref_rows = {int(r["close_time"]): r
                for r in final.iter_rows(named=True) if r["ob_f_mid"] is not None}
    cols = [c for c in final.columns if c != "close_time"]
    # z 三族列剔除出主门禁：z = (x - mean) / std，std 可为任意小正数，
    # 参照端 float32 与 live float64 的累积噪声经小分母放大后 rel 不可用；
    # 其分子/分母组件列（obi_total/obi_mean/obi_std/spread_bps/spread_mean/
    # spread_std）均在主门禁逐位对比中，z 单独报告绝对差分布。
    Z_COLS = sorted({f"ob_{p}_{n}" for p in ("f_", "s_")
                     for n in ("obi_z_5m", "obi_z_15m", "spread_z_15m")})
    main_cols = [c for c in cols if c not in Z_COLS]
    a_max, a_bad = compare_map(vecA, ref_rows, main_cols, "ModeA")
    log(f"ModeA(σ=参照): {a_bad}/{len(main_cols)} 列超阈, max_rel={a_max:.3e}")
    zrep(vecA, ref_rows, Z_COLS, "ModeA")
    b2_max, b2_bad = compare_map(vecB, ref_rows, main_cols, "ModeB")
    log(f"ModeB(σ=live): {b2_bad}/{len(main_cols)} 列超阈, max_rel={b2_max:.3e}")
    zrep(vecB, ref_rows, Z_COLS, "ModeB")

    # ---------- C) 端到端 p ----------
    log("== C) h3ob 端到端 ==")
    meta = json.loads((MODELS / "meta.json").read_text(encoding="utf-8"))
    feats = meta["feats"]
    thr = float(meta["thr"])
    ens = Ensemble([str(MODELS / "models" / f"m{i}.txt")
                    for i in range(len(meta["seeds"]))])

    def predict_all(vec_map):
        out = {}
        for ct, v in vec_map.items():
            if v.get("ob_f_mid") is None:
                continue
            x = {i: (math.nan if v.get(n) is None else v.get(n))
                 for i, n in enumerate(feats)}
            out[ct] = ens.predict(x)
        return out

    pA = predict_all(vecA)
    pB = predict_all(vecB)
    common = sorted(set(pA) & set(pB))
    dp = [abs(pA[c] - pB[c]) for c in common]
    flips = sum(1 for c in common
                if (abs(pA[c] - 0.5) >= thr) != (abs(pB[c] - 0.5) >= thr))
    log(f"Δp(A vs B): n={len(common)} max={max(dp):.3e} "
        f"mean={sum(dp) / max(1, len(dp)):.3e} 闸门翻单={flips}")

    # ---------- 结论 ----------
    log("=" * 60)
    log("PARITY_OK" if a_bad == 0 else
        f"PARITY_FAIL (ModeA {a_bad} 列超阈 {REL_TOL:g}; "
        f"复现差异 {b_max:.1e} — 复现非 0 先查 harness)")
    log("=" * 60)


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(1.0, abs(a))


def compare_frames(lf, ref, tag):
    """B) 复现检查：两个 polars DataFrame 按 close_time 对齐逐列比。"""
    import polars as pl
    cols = [c for c in ref.columns if c != "close_time"]
    a = {int(r["close_time"]): r for r in lf.to_dicts()}
    b = {int(r["close_time"]): r for r in ref.to_dicts()}
    common = sorted(set(a) & set(b))
    worst, bad = 0.0, []
    for col in cols:
        m = 0.0
        for ct in common:
            va, vb = a[ct].get(col), b[ct].get(col)
            na = va is None or (isinstance(va, float) and math.isnan(va))
            nb = vb is None or (isinstance(vb, float) and math.isnan(vb))
            if na or nb:
                if na != nb:
                    m = max(m, 1.0)
                continue
            m = max(m, _rel(float(va), float(vb)))
        if m > 0:
            bad.append((col, m))
        worst = max(worst, m)
    for col, m in sorted(bad, key=lambda x: -x[1])[:12]:
        log(f"  [{tag}] {col}: max_rel={m:.3e}")
    return worst, len(bad)


def zrep(vec_map, ref_rows, z_cols, tag):
    """z 列绝对差分布（主门禁外，仅报告）。"""
    for col in z_cols:
        ds = []
        for ct, row in ref_rows.items():
            v = vec_map.get(ct)
            if v is None:
                continue
            va, vb = row.get(col), v.get(col)
            if va is None or vb is None:
                ds.append(1.0)
                continue
            ds.append(abs(float(va) - float(vb)))
        ds.sort()
        n = len(ds)
        p999 = ds[min(n - 1, int(n * 0.999))] if ds else 0.0
        log(f"  [{tag}] {col}: |Δz| max={ds[-1] if ds else 0:.3e} "
            f"p99.9={p999:.3e}")


def compare_map(vec_map, ref_rows, cols, tag):
    """A) live 特征 dict vs 参照行 dict，逐列统计。"""
    worst, bad = 0.0, []
    stats = []
    for col in cols:
        m, nan_diff, n = 0.0, 0, 0
        for ct, row in ref_rows.items():
            v = vec_map.get(ct)
            if v is None:
                continue
            va, vb = row.get(col), v.get(col)
            na = va is None or (isinstance(va, float) and math.isnan(va))
            nb = vb is None or (isinstance(vb, float) and math.isnan(vb))
            n += 1
            if na or nb:
                if na != nb:
                    nan_diff += 1
                    m = max(m, 1.0)
                continue
            m = max(m, _rel(float(va), float(vb)))
        if nan_diff:
            m = max(m, float("inf"))
        stats.append((col, m, nan_diff, n))
        if m > REL_TOL or math.isinf(m):
            bad.append((col, m, nan_diff))
        worst = max(worst, m if not math.isinf(m) else 1.0)
    for col, m, nd in sorted(bad, key=lambda x: (-math.isinf(x[1]), -x[1]))[:20]:
        log(f"  [{tag}] {col}: max_rel={m:.3e} nan_diff={nd}")
    log(f"  [{tag}] 对比行数={len(ref_rows)} 列数={len(cols)}")
    return worst, len(bad)


if __name__ == "__main__":
    main()
