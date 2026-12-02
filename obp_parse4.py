# -*- coding: utf-8 -*-
import json

with open(r"C:\Users\Administrator\AppData\Local\Temp\obp_out4\btweb-ob-parity.log",
          encoding="utf-8") as f:
    raw = json.load(f)
for ev in raw:
    d = ev.get("data", "")
    if any(t in d for t in ("A0", "ModeA", "ModeB(", "歧义", "剔除", "PARITY", "锚定",
                            "A)", "==", "PARITY_OK", "PARITY_FAIL", "对比行数",
                            "replayed")):
        print(d.rstrip())
