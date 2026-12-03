#!/usr/bin/env python3
"""serv00 纯 Python 移植的逐位校验（上线前验收关卡，必须全对才部署）。

对比三条线：
  A) 特征：morph.kline_long.build + h10_signal.add_flow（polars，训练口径）
     vs bt_web.featport.FeatureEngine（纯 Python，serv00 用）
  B) 模型：lightgbm Booster.predict vs bt_web.lgb_txt.Booster（明文 txt 解析器）
  C) 端到端：polars 特征 → lightgbm 5seed 平均 vs featport 特征 → lgb_txt 5seed 平均

数据：vision-base GitHub Release 的 BTCUSDT 1m parquet 尾部 8000 根
（Kaggle 出口是 US，币安 REST 451 地理封锁，与训练管线同走 ok.fetch 通道）。
模型：bn_bt 仓库 paper_models/h15wd/（meta.json + models/m0~4.txt）。
判据：特征 max_rel_diff < 1e-9 且概率 max|Δp| < 1e-6 → 打印 PARITY_OK。

运行：kaggle-tools/launch.py --slug ... --entry bt_web.parity_check --repos bt-web,bn_bt
（kernel 会克隆两个仓库：bt-web 提供本包，bn_bt 提供 morph 参照实现与模型。）
"""
from __future__ import annotations

import json
import math
import os
import sys
import time

T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.1f}s] {msg}", flush=True)


ROOT_WEB = os.environ.get("PARITY_ROOT_WEB", "/tmp/bt-web")
ROOT_BN = os.environ.get("PARITY_ROOT_BN", "/tmp/bn_bt")
sys.path.insert(0, ROOT_WEB)
sys.path.insert(0, ROOT_BN)

ROLL_BARS = int(os.environ.get("ROLL_BARS", "8000"))
COMPARE_N = int(os.environ.get("COMPARE_N", "300"))
CT_FROM = os.environ.get("CT_FROM", "")      # 非空：只对比 close_time >= 该值的 bar
MODEL = os.environ.get("MODEL", "h15wd")
SYMBOL = os.environ.get("SYMBOL", "BTCUSDT")
KLINE_FILES = [f"{SYMBOL}_1m_klines_2026.parquet", f"{SYMBOL}_1m_klines_2025.parquet"]
NEEDED = ["close_time", "close", "spot_close", "um_buy_vol", "um_sell_vol",
          "spot_buy_vol", "spot_sell_vol"]
META_PATH = os.path.join(ROOT_BN, "paper_models", MODEL, "meta.json")


def load_bars(pl):
    """拉 BTCUSDT 1m parquet，取尾部 ROLL_BARS 根（只留 NEEDED 列）。"""
    from morph import ob_kline as ok
    for name in KLINE_FILES:
        try:
            p = ok.fetch(ok.KLINE_TAG, name)
        except Exception as e:
            log(f"{name} 下载失败: {e!r}")
            continue
        df = (pl.read_parquet(p)
              .unique(subset=["close_time"], keep="last")
              .sort("close_time"))
        if df.height >= ROLL_BARS:
            sel = df.tail(ROLL_BARS).select(NEEDED)
            log(f"{name}: 全量 {df.height:,} 行，取尾部 {sel.height:,} 行 "
                f"(close_time {sel['close_time'][0]} ~ {sel['close_time'][-1]})")
            return sel
        log(f"{name}: 仅 {df.height} 行，不足 {ROLL_BARS}")
    raise SystemExit("没有足够行的 K 线文件")


def compare_cts(pl, feat_pl):
    """返回参与对比的 close_time 列表（CT_FROM 过滤 + 末尾 COMPARE_N 根）。"""
    import datetime as dt
    import numpy as np
    cts = feat_pl["close_time"].to_numpy()
    if CT_FROM:
        lo = int(dt.datetime.fromisoformat(CT_FROM).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
        idx = np.searchsorted(cts, lo)
        cts = cts[idx:]
        log(f"CT_FROM={CT_FROM} 过滤后剩 {len(cts)} 根")
    return cts[-COMPARE_N:]


def main():
    import numpy as np
    import polars as pl
    import lightgbm as lgb
    from morph import kline_long as kl
    from morph import h10_signal as hs
    from bt_web.featport import FeatureEngine
    from bt_web.lgb_txt import Ensemble

    # ---------- 模型 ----------
    meta = json.loads(open(META_PATH, encoding="utf-8").read())
    base = os.path.dirname(META_PATH)
    model_files = [os.path.join(base, "models", f"m{i}.txt")
                   for i in range(len(meta["seeds"]))]
    FEATS = meta["feats"]
    log(f"模型: {base} | {len(model_files)} seeds | thr={meta['thr']:.5f} | H={meta['horizon']}")

    # ---------- 数据 ----------
    df = load_bars(pl)
    rows = df.to_dicts()
    log(f"对齐后 bar 数={len(rows)}")

    # ---------- A) polars 口径特征（训练同源） ----------
    feat_pl, _ = kl.build(df)
    feat_pl, _ = hs.add_flow(feat_pl, [])
    log(f"polars 特征完成 rows={feat_pl.height} cols={len(feat_pl.columns)}")

    # ---------- featport 逐行特征 ----------
    cmp_cts = compare_cts(pl, feat_pl)
    cset = set(int(x) for x in cmp_cts)
    eng = FeatureEngine()
    port_rows = {}
    for r in rows:
        ct = int(r["close_time"])
        eng.feed(ct, float(r["close"]), float(r["spot_close"]),
                 float(r["um_buy_vol"]), float(r["um_sell_vol"]),
                 float(r["spot_buy_vol"]), float(r["spot_sell_vol"]))
        if ct in cset:
            port_rows[ct] = eng.last_features()
    log(f"featport 逐行特征完成（对比 {len(cset)} 根）")

    # ---------- 对比 A：特征 ----------
    pl_df_tail = feat_pl.filter(pl.col("close_time").is_in(list(cset))).sort("close_time")
    max_diff_feat = 0.0
    worst = ("", 0.0)
    nan_cnt = 0
    for row_pl, ct in zip(pl_df_tail.iter_rows(named=True), pl_df_tail["close_time"]):
        pf = port_rows[int(ct)]
        for name in FEATS:
            a = float(row_pl[name]) if row_pl[name] is not None else float("nan")
            b = float(pf[name])
            if math.isnan(a) and math.isnan(b):
                nan_cnt += 1
                continue
            d = abs(a - b)
            rel = d / max(1.0, abs(a))
            if rel > max_diff_feat:
                max_diff_feat = rel
                worst = (name, d)
    log(f"特征对比: max_rel_diff={max_diff_feat:.3e} (worst={worst[0]} abs={worst[1]:.3e}) "
        f"双NaN={nan_cnt}")

    # ---------- B+C) 模型推理对比 ----------
    lgb_boosters = [lgb.Booster(model_file=f) for f in model_files]
    my_ens = Ensemble(model_files)
    max_diff_pred = 0.0
    worst_pred = None
    n_pred = 0
    for row_pl, ct in zip(pl_df_tail.iter_rows(named=True), pl_df_tail["close_time"]):
        x_pl = np.array([[np.float32(row_pl[c]) for c in FEATS]], dtype=np.float32)
        p_ref = float(np.mean([b.predict(x_pl)[0] for b in lgb_boosters]))
        pf = port_rows[int(ct)]
        p_my = my_ens.predict({i: pf[c] for i, c in enumerate(FEATS)})
        d = abs(p_ref - p_my)
        if d > max_diff_pred:
            max_diff_pred = d
            worst_pred = int(ct)
        n_pred += 1
    log(f"推理对比: n={n_pred} max|Δp|={max_diff_pred:.3e} (worst ct={worst_pred})")

    ok = max_diff_feat < 1e-9 and max_diff_pred < 1e-6
    log("=" * 50)
    log("PARITY_OK" if ok else "PARITY_FAIL")
    log("=" * 50)


if __name__ == "__main__":
    main()
