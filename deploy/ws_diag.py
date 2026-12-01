import asyncio, json
import websockets

URLS = [
    ("spot-combined", "wss://stream.binance.com:9443/stream?streams=btcusdt@kline_1m"),
    ("spot-raw",      "wss://stream.binance.com:9443/ws/btcusdt@kline_1m"),
    ("fut-raw",       "wss://fstream.binance.com/ws/btcusdt@kline_1m"),
    ("fut-combined",  "wss://fstream.binance.com/stream?streams=btcusdt@kline_1m"),
]

async def probe(tag, url):
    try:
        async with websockets.connect(url, ping_interval=20) as ws:
            n = 0
            try:
                while n < 2:
                    raw = await asyncio.wait_for(ws.recv(), timeout=10)
                    m = json.loads(raw)
                    d = m.get("data", m)
                    print(tag, "MSG keys:", sorted(m.keys())[:4],
                          "e:", d.get("e"), "c:", (d.get("k") or {}).get("c"), flush=True)
                    n += 1
                print(tag, "OK", flush=True)
            except asyncio.TimeoutError:
                print(tag, "NO_MESSAGE_IN_10S", flush=True)
    except Exception as e:
        print(tag, "CONN_FAIL", repr(e)[:120], flush=True)

async def main():
    await asyncio.gather(*[probe(t, u) for t, u in URLS])

asyncio.run(main())
