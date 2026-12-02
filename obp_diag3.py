# -*- coding: utf-8 -*-
"""轻量实验：确认 polars rolling 时间窗闭合语义 + pct_change 公式。"""
import math
import polars as pl
from datetime import datetime, timezone

# 分钟网格 10 行，t0 = 2026-11-27 00:00
t0 = int(datetime(2026, 11, 27, tzinfo=timezone.utc).timestamp() * 1000)
df = pl.DataFrame({
    "close_time": [t0 + i * 60_000 for i in range(10)],
    "x": [float(i) for i in range(10)],
})
d = df.with_columns(pl.from_epoch("close_time", time_unit="ms").alias("_ts"))

for period in ("5m", "60m"):
    out = d.rolling(index_column="_ts", period=period).agg(
        pl.col("x").count().alias("n"), pl.col("x").min().alias("mn"))
    print(f"period={period} 行号->(窗口行数, 窗口最小x):")
    for r in out.to_dicts():
        dt = int(r["_ts"].timestamp() * 1000)
        print(f"  t+{int((dt - t0) / 60000)}m: n={r['n']} min={r['mn']}")
    print()

# pct_change 公式：逐位对比两种实现
mids = [100.0, 100.5, 99.9, 101.3]
mf = pl.DataFrame({"m": mids})
pc = mf.with_columns(pl.col("m").pct_change().mul(1e4).alias("pc"))
manual_ab = [None] + [(mids[i] - mids[i - 1]) / mids[i - 1] * 1e4 for i in range(1, 4)]
manual_div = [None] + [(mids[i] / mids[i - 1] - 1) * 1e4 for i in range(1, 4)]
print("polars pct_change*1e4:", pc["pc"].to_list())
print("(a-b)/b *1e4        :", manual_ab)
print("a/b - 1 *1e4        :", manual_div)
for i in range(1, 4):
    print(f"  i={i}: polars==ab? {pc['pc'][i] == manual_ab[i]}  polars==div? {pc['pc'][i] == manual_div[i]}")

# rolling_std(30).shift(1) 已验证；这里顺便看 rolling count 对 null 的处理
dn = pl.DataFrame({"close_time": [t0 + i * 60_000 for i in range(8)],
                   "x": [0.0, 1.0, None, 3.0, None, 5.0, 6.0, 7.0]}).with_columns(
    pl.from_epoch("close_time", time_unit="ms").alias("_ts"))
out = dn.rolling(index_column="_ts", period="5m").agg(pl.col("x").count().alias("n"))
print("含 null 网格 period=5m 窗口非空行数:", out["n"].to_list())
