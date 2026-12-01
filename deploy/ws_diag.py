import asyncio, json
import websockets

async def main():
    url = "wss://fstream.binance.com/ws"
    async with websockets.connect(url, ping_interval=20) as ws:
        await ws.send(json.dumps({"method": "SUBSCRIBE",
                                  "params": ["btcusdt@kline_1m"], "id": 1}))
        got = 0
        while got < 5:
            raw = await asyncio.wait_for(ws.recv(), timeout=20)
            m = json.loads(raw)
            k = m.get("k")
            print(f"msg{got}: keys={sorted(m.keys())[:5]} "
                  f"e={m.get('e')} c={k and k.get('c')} V={k and k.get('V')}", flush=True)
            if k:
                got += 1
    print("DONE: kline data flows via SUBSCRIBE")

asyncio.run(main())
