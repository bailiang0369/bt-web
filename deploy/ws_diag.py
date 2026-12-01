import asyncio, json
import websockets

async def probe(tag, url):
    try:
        async with websockets.connect(url, ping_interval=20) as ws:
            for i in range(3):
                raw = await asyncio.wait_for(ws.recv(), timeout=10)
                m = json.loads(raw)
                d = m.get("data", m)
                k = d.get("k") or {}
                print(f"{tag}: e={d.get('e')} c={k.get('c')} V={k.get('V')}", flush=True)
        print(f"{tag}: OK", flush=True)
    except Exception as e:
        print(f"{tag}: FAIL {repr(e)[:100]}", flush=True)

async def main():
    await probe("fut-market-path", "wss://fstream.binance.com/market/ws/btcusdt@kline_1m")
    await probe("spot-legacy", "wss://stream.binance.com:9443/ws/btcusdt@kline_1m")

asyncio.run(main())
