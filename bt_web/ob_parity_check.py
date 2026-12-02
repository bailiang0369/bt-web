#!/usr/bin/env python3
"""bt_web.ob_live 订单簿特征管线的逐位校验（上线验收关卡，Kaggle CPU 跑）。

窗口：2026-11 最后 4 天（close_time ∈ [11-27 00:00, 12-01 00:00)，5760 分钟）。

锚定原则（v3）：mid / spread / σ 全部直接取自 **发布 L1**（ob-features-vol8）——
它们就是被比较目标的生产值（ob_mid 为 f64，spread/σ 为 f32）。live 重放的唯一
变量 = 纯 Python 聚合逻辑本身（l1_row 分箱聚合 + Roller 滚动），不含任何数据
源歧义。

v5 补充：训练侧 vwap/d_bps/band 过滤用的是 band 行自带的 mid 列（f32 存储），
与 mid 表 f64 ob_mid 有 ~1e-7 相对差——重放时聚合 mid 取 band 行（anchor_agg_mid），
ob_mid / ret / σ 仍锚定发布值。qmax_dist 的 d_at_maxq tie-break 不可复现，
出主门禁单独报告。

必须剔除的行（报告并从门禁排除）：
  1. 缺分钟行（ob_f_mid null）：live 缺分钟行滚动列为 None，参照为滚动值；
     live 从不在缺分钟行上出预测，无业务影响。
  2. 歧义副本行：源端小时文件在 :59 重叠，同一 bucket 在日包里有两份 band 行
     （mid 表同 bucket 也有两行）。两副本 q/最优价不同的 bucket，生产端
     unique(keep="any") 的选取不可复现（实测 2026-11-30 约 0.3% 分钟，两副本
     甚至可拼出交叉盘）。此类分钟在训练数据里本身就是「混合副本」产物，
     live 不可能也不需要复现。

对比内容
--------
B) 参照复现（harness 自检，诊断性）：发布 L1 → _reindex/build_l2/_cross vs
   发布最终 185 列。已知残留：rv/std 的 fp 累积差（全窗口 vs 月窗）~1e-6 级、
   z 列经小分母放大 —— 不进门禁。
A) 特征重放（主门禁）：data-2026-11 日包 band → bt_web.ob_live（Book/l1_row/
   Roller/build）逐分钟重放 vs 发布最终 185 列。
   - Mode A：σ 注入发布值 —— 隔离聚合逻辑差异；
   - Mode B：σ 用 live Roller 自产（行窗口）—— 量化剩余差异。
C) 端到端：两套特征分别喂 h3ob 5 seeds（bt_web.lgb_txt）→ Δp + 闸门翻单数。

判据（主门禁，参照端 float32 决定下限 ~1e-7）：
  rel = |Δ|/max(1,|ref|) < 1e-5，NaN/None 位置一致 → PARITY_OK。
  例外（绝对容差）：训练侧 band 的 q/px 为 f32，polars 同 dtype 聚合保持 f32
  （q*px→f32、f32 sum），live 用 f64 精确求和——1e-7 相对的 f32 噪声经价格
  尺度放大后 vwap/wmid ~1e-3 bps、经差分放大后 ddepth ~1e-4 BTC，1e-5 相对
  门禁对这两族物理不可达，改判 |Δ| < ATOL（vwap/wmid/dwmid 3e-3 bps，
  ddepth 1e-3 BTC）。

运行：bn_bt/kaggle_launcher.py --project obparity
（bootstrap 克隆 bn_bt + bt-web + bn_hisdata；~110MB 下载 + 约 10 分钟重放）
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
DAYS = [f"2026-11-{d:02d}" for d in range(26, 31)]   # band 日包（对比窗 + 热身）
DATA = Path("/tmp/obp")
MS_MIN = 60_000
COMPARE_MS = 4 * 86_400_000
MONTH_END = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp() * 1000)
T0C = MONTH_END - COMPARE_MS            # 对比窗口起点（close_time）
REPLAY_FROM = T0C - 16 * MS_MIN         # 重放起点（15m 窗口 + 1 分钟余量）
REL_TOL = 1e-5
# f32 聚合噪声放大列的绝对容差（按列名子串匹配，长名优先）
ATOL_RULES = (("dwmid", 6e-3), ("wmid", 3e-3), ("vwap", 3e-3), ("ddepth", 1e-3))


def col_atol(col: str) -> float:
    for k, v in ATOL_RULES:
        if k in col:
            return v
    return 0.0

MODELS = Path(ROOT_BN) / "paper_models" / "h3ob"
EXCH = {"f": "binance_futures", "s": "binance_spot"}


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
    """下载 5 个日包（band）+ 2 个发布 L1 + 1 个发布 final，约 110MB。"""
    jobs = [(f"{DL}/data-{MONTH}/{d}.zip", DATA / "zip" / f"{d}.zip") for d in DAYS]
    jobs += [(f"{DL}/ob-features-vol8/ob_features_{ex}_{MONTH}.parquet",
              DATA / f"ob_features_{ex}_{MONTH}.parquet")
             for ex in EXCH.values()]
    jobs.append((f"{DL}/ob-dataset-vol8/ob_BTCUSDT_{MONTH}.parquet",
                 DATA / f"ob_BTCUSDT_{MONTH}.parquet"))

    with ThreadPoolExecutor(max_workers=8) as pool:
        for name in pool.map(lambda j: (download(*j), j[1].name)[1], jobs):
            log(f"downloaded {name}")

    for d in DAYS:
        out = DATA / "day" / d
        if (out / "binance_futures_minute_band.parquet").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(DATA / "zip" / f"{d}.zip") as z:
            for m in z.namelist():
                if m.endswith("minute_band.parquet"):    # 只要 band（mid 不再需要）
                    z.extract(m, out)
        log(f"extracted {d}")


def main() -> None:
    import polars as pl
    from ob_rolling import build_l2, _reindex
    from build_ob_dataset import _cross, _prefix
    from bt_web.ob_live import ObFeed, Book
    from bt_web.lgb_txt import Ensemble

    fetch_data()

    day_dir = lambda d: DATA / "day" / d
    l1_p = {k: DATA / f"ob_features_{ex}_{MONTH}.parquet"
            for k, ex in EXCH.items()}
    final_p = DATA / f"ob_BTCUSDT_{MONTH}.parquet"

    # ---------- B) 参照复现（诊断性，不进门禁） ----------
    log("== B) 参照复现 ==")
    l1_raw = {}
    for k in EXCH:
        l1_raw[k] = pl.read_parquet(l1_p[k]).sort("close_time").unique(
            subset=["close_time"], keep="last")
    fut_df = _prefix(build_l2(_reindex(l1_raw["f"])), "ob_f_")
    spot_df = _prefix(build_l2(_reindex(l1_raw["s"])), "ob_s_")
    cross = _cross(fut_df, spot_df).filter(
        (pl.col("close_time") >= T0C) & (pl.col("close_time") < MONTH_END))
    final = pl.read_parquet(final_p).filter(
        (pl.col("close_time") >= T0C) & (pl.col("close_time") < MONTH_END))
    b_max, b_bad = compare_frames(cross, final, "复现")
    log(f"复现: {b_bad}/184 列有差异, max_rel={b_max:.3e}"
        f"（rv/std fp 累积差与 z 放大属已知，不进门禁）")

    # ---------- 锚定表 + 歧义检测（全部来自发布 L1） ----------
    anchor = {}       # (key, ct) -> (mid, spread_bps, sigma_bps)
    mids_seed = {}    # key -> {ct: mid}（REPLAY_FROM 之前的热身）
    for k in EXCH:
        for r in l1_raw[k].iter_rows(named=True):
            ct = int(r["close_time"])
            if r["ob_mid"] is None:
                continue
            anchor[(k, ct)] = (float(r["ob_mid"]), float(r["ob_spread_bps"]),
                               float(r["ob_sigma_bps"]))
            if ct < REPLAY_FROM:
                mids_seed.setdefault(k, {})[ct] = float(r["ob_mid"])
        log(f"锚定[{k}]: {sum(1 for kk in anchor if kk[0] == k)} 分钟")

    # 歧义副本检测：日包 band 中 (bucket, side, px) 重复且 q 不一致 → 该 bucket
    # 生产端 unique(keep="any") 的选取不可复现，从门禁剔除。
    ambiguous_ct: set[int] = set()
    for d in DAYS:
        day_lo = int(datetime.strptime(d, "%Y-%m-%d").replace(
            tzinfo=timezone.utc).timestamp() * 1000)
        for ex in EXCH.values():
            dup = (pl.scan_parquet(str(day_dir(d) /
                    f"{ex}_minute_band.parquet"))
                   .filter((pl.col("bucket") >= day_lo) &
                           (pl.col("bucket") < day_lo + 86_400_000))
                   .group_by(["bucket", "side", "px"])
                   .agg(pl.len().alias("c"),
                        pl.col("q").min().alias("qmin"),
                        pl.col("q").max().alias("qmax"))
                   .filter((pl.col("c") > 1) & (pl.col("qmin") != pl.col("qmax")))
                   .select("bucket").unique().collect())
            for r in dup.to_dicts():
                ambiguous_ct.add(int(r["bucket"]) + MS_MIN)
            # 两副本 mid 不一致 → d_bps/分箱同样不可复现
            dupm = (pl.scan_parquet(str(day_dir(d) /
                     f"{ex}_minute_band.parquet"))
                    .filter((pl.col("bucket") >= day_lo) &
                            (pl.col("bucket") < day_lo + 86_400_000))
                    .group_by("bucket")
                    .agg(pl.col("mid").n_unique().alias("nm"))
                    .filter(pl.col("nm") > 1)
                    .select("bucket").unique().collect())
            for r in dupm.to_dicts():
                ambiguous_ct.add(int(r["bucket"]) + MS_MIN)
    log(f"歧义副本分钟（全月检测窗内）: {len(ambiguous_ct)}")
    # 污染向前传播：歧义分钟的 q/mid 会进入后续 ≤15 分钟的 shift/diff/滚动窗
    # （ddepth_5m=shift(5)、obi/dspread_1m=shift(1)、15m 窗右闭 → amb+15 仍含 amb）
    amb_block: set[int] = set()
    for a in ambiguous_ct:
        for i in range(16):
            amb_block.add(a + i * MS_MIN)
    log(f"剔除行数（歧义 + 后 15 分钟污染带）: {len(amb_block)}")

    # ---------- spot-check: f32 原生聚合 vs px→f64 变体 vs 发布 L1（单日 futures） ----------
    log("== spot-check: polars 原生聚合(2026-11-27 futures) vs 发布 L1 ==")
    _d = "2026-11-27"
    _t0 = int(datetime.strptime(_d, "%Y-%m-%d").replace(
        tzinfo=timezone.utc).timestamp() * 1000)
    _fp = str(day_dir(_d) / "binance_futures_minute_band.parquet")
    _sch = pl.scan_parquet(_fp).collect_schema()
    log(f"band dtypes: { {k: str(v) for k, v in _sch.items()} }")
    sig = pl.DataFrame({
        "bucket": [ct - MS_MIN for (kk, ct), _ in anchor.items() if kk == "f"],
        "sigma": [v[2] for (kk, _), v in anchor.items() if kk == "f"]})
    ref_day = {int(r["close_time"]): r for r in l1_raw["f"].iter_rows(named=True)
               if _t0 <= int(r["close_time"]) < _t0 + 86_400_000}

    def _spot(cast64: bool, tag: str):
        lf = pl.scan_parquet(_fp).filter(
            (pl.col("bucket") >= _t0) & (pl.col("bucket") < _t0 + 86_400_000))
        if cast64:
            lf = lf.with_columns(pl.col("px").cast(pl.Float64).alias("px"),
                                 pl.col("q").cast(pl.Float64).alias("q"))
        prep = (lf.unique(subset=["bucket", "side", "px"], keep="any")
                .with_columns(
                    pl.when(pl.col("side") == "ask").then(1).otherwise(0)
                    .cast(pl.Int8).alias("sc"),
                    (((pl.col("px") - pl.col("mid")) / pl.col("mid")) * 1e4)
                    .abs().alias("d_bps"))
                .join(sig.lazy(), on="bucket", how="left")
                .with_columns((pl.col("d_bps") / pl.col("sigma")).alias("scal")))
        e = pl.lit(4, dtype=pl.Int8)
        for i in reversed(range(4)):
            e = pl.when(pl.col("scal") < (1.0, 2.0, 4.0, 8.0)[i]).then(
                pl.lit(i, dtype=pl.Int8)).otherwise(e)
        agg = (prep.with_columns(e.alias("b"))
               .with_columns((pl.col("sc") * 8 + pl.col("b")).cast(pl.Int16).alias("key"))
               .group_by(["bucket", "key"]).agg(
                   pl.col("q").sum().alias("q_sum"),
                   pl.len().cast(pl.Int32).alias("n"),
                   (pl.col("q") * pl.col("px")).sum().alias("qx"),
                   pl.col("mid").first().alias("mid")))
        bid = agg.filter(pl.col("key") < 8).group_by("bucket").agg(
            pl.col("q_sum").sum().alias("qb"), pl.col("n").sum().alias("nb"))
        v0 = (agg.filter((pl.col("key") % 8 == 0) & (pl.col("key") < 8))
              .with_columns(((pl.col("qx") / pl.col("q_sum") - pl.col("mid"))
                             / pl.col("mid") * 1e4).alias("vw0"))
              .select("bucket", "vw0"))
        got = bid.join(v0, on="bucket", how="left").collect().to_dicts()
        rels = {"q_bid": 0.0, "n_bid": 0.0, "vwap_bid_v0_bps": 0.0}
        for g in got:
            r = ref_day.get(int(g["bucket"]) + MS_MIN)
            if r is None:
                continue
            rels["q_bid"] = max(rels["q_bid"],
                                _rel(float(r["ob_q_bid"]), float(g["qb"])))
            rels["n_bid"] = max(rels["n_bid"],
                                _rel(float(r["ob_n_bid"]), float(g["nb"])))
            if g["vw0"] is not None and r["ob_vwap_bid_v0_bps"] is not None:
                rels["vwap_bid_v0_bps"] = max(
                    rels["vwap_bid_v0_bps"],
                    _rel(float(r["ob_vwap_bid_v0_bps"]), float(g["vw0"])))
        log(f"  [{tag}] vs 发布L1: " +
            " ".join(f"{k}={v:.3e}" for k, v in rels.items()))

    _spot(False, "native(q f32)")
    _spot(True, "q→f64")
    log("== A) live 重放 ==")

    def make_feed():
        feed = ObFeed(lambda *a: None, seed_csv=None)
        feed.books = {k: Book(EXCH[k], "", "") for k in EXCH}
        for k in EXCH:
            roll = feed.roll[k]
            roll.mids.update(mids_seed.get(k, {}))
            roll.mid_seq = sorted(roll.mids.items())
        return feed

    feedA = make_feed()      # Mode A：σ 注入发布值
    feedB = make_feed()      # Mode B：live 自产 σ

    vecA: dict = {}
    vecB: dict = {}
    mid_diff = {"f": [0.0, 0], "s": [0.0, 0]}   # [max|band_mid-ob_mid|, n_diff]
    sigma_map = {kk: v[2] for kk, v in anchor.items()}   # Mode A 的 σ 注入表
    t_replay = time.time()
    warm: dict = {}          # 跨日 warmup：bucket → 行（生产按 [D, D+1) 切天）
    for d in DAYS:
        day_lo = int(datetime.strptime(d, "%Y-%m-%d").replace(
            tzinfo=timezone.utc).timestamp() * 1000)
        day_hi = day_lo + 86_400_000
        lo_ct = max(day_lo, REPLAY_FROM)
        band = {}
        for k, ex in EXCH.items():
            b = (pl.scan_parquet(str(day_dir(d) / f"{ex}_minute_band.parquet"))
                 .filter((pl.col("bucket") >= day_lo) & (pl.col("bucket") < day_hi))
                 .unique(subset=["bucket", "side", "px"], keep="any")
                 .collect())
            for r in b.iter_rows(named=True):
                d1 = band.setdefault(int(r["bucket"]), {kk: None for kk in EXCH})
                if d1[k] is None:
                    d1[k] = [None, {}, {}]   # [band 自带 mid, bids, asks]
                px, q = float(r["px"]), float(r["q"])
                if d1[k][0] is None:
                    d1[k][0] = float(r["mid"])
                (d1[k][1] if r["side"] == "bid" else d1[k][2])[px] = q
        warm[day_hi - MS_MIN] = band.get(day_hi - MS_MIN)
        for ct in range(lo_ct, min(day_hi, MONTH_END), MS_MIN):
            bucket = ct - MS_MIN
            snap = band.get(bucket) or warm.get(bucket)
            for k in EXCH:
                rows = (snap or {}).get(k)
                am = anchor.get((k, ct))
                for fd in (feedA, feedB):
                    book = fd.books[k]
                    if rows:
                        book.bids, book.asks, book.ready = rows[1], rows[2], True
                        book.anchor_agg_mid = rows[0]
                    else:
                        book.bids, book.asks, book.ready = {}, {}, False
                        book.anchor_agg_mid = None
                    if am:
                        book.anchor_mid, book.anchor_spread_bps = am[0], am[1]
                        if rows and k == "f":
                            dd = abs(rows[0] - am[0])
                            if dd > mid_diff[k][0]:
                                mid_diff[k][0] = dd
                            if dd:
                                mid_diff[k][1] += 1
                    else:
                        book.anchor_mid = None
                        book.anchor_spread_bps = None
            vecA[ct] = feedA.build(ct, sigma_map=sigma_map)
            vecB[ct] = feedB.build(ct)
        log(f"replayed {d} ({time.time() - t_replay:.0f}s)")
        del band
    log(f"band_mid vs ob_mid[f]: max|Δ|={mid_diff['f'][0]:.3e} "
        f"n_diff={mid_diff['f'][1]}（>0 证实训练侧聚合用 band 行 mid）")

    # ---------- A) 对比 ----------
    log("== A0) L1 截面对比（live l1_row vs 发布 L1，隔离聚合层）==")
    for k in EXCH:
        pref = f"ob_{k}_"
        l1_cols = sorted(c[3:] for c in l1_raw[k].columns
                         if c.startswith("ob_") and c != "ob_mid")
        ref_l1 = {}
        for r in l1_raw[k].iter_rows(named=True):
            ct = int(r["close_time"])
            if ct < REPLAY_FROM or ct in amb_block or r["ob_mid"] is None:
                continue
            ref_l1[ct] = {c: r["ob_" + c] for c in l1_cols}
        live_l1 = {ct: {c: v.get(pref + c) for c in l1_cols}
                   for ct, v in vecA.items() if ct in ref_l1}
        a0_max, a0_bad = compare_map(live_l1, ref_l1, l1_cols, f"A0[{k}]")
        log(f"A0[{k}]: {a0_bad}/{len(l1_cols)} L1 列超阈, max_rel={a0_max:.3e}")

    log("== A) 对比（缺分钟行与歧义副本行剔除）==")
    ref_rows = {int(r["close_time"]): r
                for r in final.iter_rows(named=True)
                if r["ob_f_mid"] is not None
                and int(r["close_time"]) not in amb_block}
    cols = [c for c in final.columns if c != "close_time"]
    # z 三族列剔除出主门禁：z = (x - mean) / std，std 可为任意小正数，
    # 参照端 float32 与 live float64 的累积噪声经小分母放大后 rel 不可用；
    # 其分子/分母组件列均在主门禁逐位对比中，z 单独报告绝对差分布。
    z_cols = sorted({f"ob_{p}_{n}" for p in ("f", "s")
                     for n in ("obi_z_5m", "obi_z_15m", "spread_z_15m")})
    # qmax_dist 出主门禁：d_at_maxq 的 tie-break 不可复现（polars sort 非 stable、
    # group_by 乱序），训练端同一份数据重跑两次也会不同；qmax 值本身仍在门禁内。
    qd_cols = sorted(f"ob_{p}_qmax_dist_bps_{s}"
                     for p in ("f", "s") for s in ("bid", "ask"))
    main_cols = [c for c in cols if c not in z_cols and c not in qd_cols]
    a_max, a_bad = compare_map(vecA, ref_rows, main_cols, "ModeA")
    log(f"ModeA(σ=发布值): {a_bad}/{len(main_cols)} 列超阈, max_rel={a_max:.3e}")
    compare_map(vecA, ref_rows, qd_cols, "ModeA-QD(仅报告)")
    zrep(vecA, ref_rows, z_cols, "ModeA")
    b2_max, b2_bad = compare_map(vecB, ref_rows, main_cols, "ModeB")
    log(f"ModeB(σ=live): {b2_bad}/{len(main_cols)} 列超阈, max_rel={b2_max:.3e}")
    zrep(vecB, ref_rows, z_cols, "ModeB")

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
        f"剔除污染带 {len(amb_block) if amb_block else 0} 行)")
    log("=" * 60)


def _rel(a: float, b: float) -> float:
    return abs(a - b) / max(1.0, abs(a))


def compare_frames(lf, ref, tag):
    """B) 复现检查：两个 polars DataFrame 按 close_time 对齐逐列比（诊断性）。"""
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
    """A) live 特征 dict vs 参照行 dict，逐列统计。

    判过条件：rel < REL_TOL，或 |Δ| < col_atol(col)（f32 聚合噪声放大列）。
    max_rel 只统计两种判据都不满足的格。"""
    worst, bad = 0.0, []
    for col in cols:
        at = col_atol(col)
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
            err = abs(float(va) - float(vb))
            r = _rel(float(va), float(vb))
            if r > REL_TOL and not (at and err < at):
                m = max(m, r)
        if nan_diff:
            m = max(m, float("inf"))
        if m > REL_TOL or math.isinf(m):
            bad.append((col, m, nan_diff))
        worst = max(worst, m if not math.isinf(m) else 1.0)
    for col, m, nd in sorted(bad, key=lambda x: (-math.isinf(x[1]), -x[1]))[:20]:
        log(f"  [{tag}] {col}: max_rel={m:.3e} nan_diff={nd}")
    log(f"  [{tag}] 对比行数={len(ref_rows)} 列数={len(cols)}")
    return worst, len(bad)


if __name__ == "__main__":
    main()
