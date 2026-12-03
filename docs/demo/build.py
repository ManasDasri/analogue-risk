"""Build the web demo's data from the real package, and check the demo is faithful.

    .venv/bin/python docs/demo/build.py

1. Loads the pinned S&P 500 daily series (the paper's data, SHA-256 checked) and runs the paper's
   walk-forward for the 5-day horizon (vol.DAILY_W), exactly as experiments.e2 does.
2. Checks the out-of-sample QLIKE of every model against results/e2_volatility.csv.
3. Writes sp500.bin + sp500.json: the embedding, targets and regime the engine works on, plus
   prices, realised variance and the paper's out-of-sample forecasts.
4. Runs parity.mjs (needs Node): the JavaScript port of the engine (engine.js) must reproduce
   the Rust engine's forecasts and analogue sets on sampled bars, for several settings.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from analogue_risk import _core as core
from analogue_risk import data as D
from analogue_risk import experiments as E
from analogue_risk import model as M
from analogue_risk import vol as V

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]

df = D.yahoo("^GSPC", start="1927-12-30")
vc = V.DAILY_W
mkt = M.Market(df)
d = V.VolData(mkt, vc)
cal, bounds = E.split(mkt.n, vc.warmup)
F, _ = V.walk_forward(d, bounds)

# 2. the walk-forward must match the published table
ok = E.valid_rows(d, cal)
for f in F.values():
    ok &= np.isfinite(f)
pub = pd.read_csv(ROOT / "results/e2_volatility.csv")
pub = pub[pub.series == "S&P 500 (h=5)"].set_index("model")["QLIKE"]
gaps = {k: abs(V.qlike(d.realised[ok], f[ok]).mean() / pub[k] - 1) for k, f in F.items()}
# 1e-6: GARCH's Nelder-Mead fit (xatol 1e-6) differs in the last digits across machines
assert max(gaps.values()) < 1e-6, gaps
print("QLIKE vs results/e2_volatility.csv, relative gap:", {k: f"{g:.0e}" for k, g in gaps.items()})

# 3. export
y0 = d.target - np.log(d.long)  # the engine's target: log future variance vs the long-run level
cols = [
    ("date", (df.index.normalize() - pd.Timestamp("1970-01-01")).days.to_numpy(), np.int32),
    ("state", d.state, np.uint8),
    ("emb", d.emb.ravel(), np.float64),
    ("y", y0, np.float64),
    ("loglong", np.log(d.long), np.float64),
    ("close", mkt.c, np.float32),
    ("realised", d.realised, np.float32),
] + [(f"f_{k}", F[k], np.float32) for k in ("HAR", "Analogue", "Analogue+HAR", "GARCH")]
blob, layout = bytearray(), []
for name, arr, dt in cols:
    blob += b"\0" * (-len(blob) % 8)  # keep every column 8-byte aligned for typed arrays
    layout.append(dict(name=name, type=np.dtype(dt).name, offset=len(blob), length=len(arr)))
    blob += np.ascontiguousarray(arr, dt).tobytes()
(OUT / "sp500.bin").write_bytes(bytes(blob))
params = dict(
    w=vc.m * vc.seg, delay=vc.h, h=vc.h, lookback=vc.lookback, k=vc.k, kMin=vc.k_min, excl=vc.h,
    regime=vc.regime, warmup=vc.warmup, bandwidth=0.0, kernelBlock=0,
)  # fmt: skip
meta = dict(
    series="S&P 500 (^GSPC), daily", source="Yahoo Finance, pinned snapshot", n=len(df), m=vc.m,
    seg=vc.seg, h=vc.h, min_hist=vc.min_hist, cal=int(cal), folds=[list(map(int, b)) for b in bounds], params=params,
    first=str(df.index[0].date()), last=str(df.index[-1].date()), columns=layout,
)  # fmt: skip
(OUT / "sp500.json").write_text(json.dumps(meta, indent=1))
print(f"wrote sp500.bin ({len(blob) / 1e6:.1f} MB), {len(df)} bars {meta['first']}..{meta['last']}")

# 4. parity of the JavaScript engine with Rust
y2 = np.ascontiguousarray(np.column_stack([y0, d.tail]))  # exactly what vol.analogue passes
settings = [
    {},
    dict(k=10, regime=False),
    dict(k=40, excl=10),
    dict(bandwidth=0.6, kernelBlock=vc.h),
    dict(bandwidth=0.3, kernelBlock=0, regime=False),
]
rng = np.random.default_rng(1)
cases = []
for over in settings:
    p = params | over
    Fr = core.forecast(
        d.emb, d.state, y2, p["w"], p["delay"], p["h"], p["lookback"], p["k"], p["kMin"], p["excl"],
        p["regime"], p["warmup"], p["bandwidth"], p["kernelBlock"],
    )  # fmt: skip
    ts = np.sort(rng.choice(np.arange(vc.warmup - 5, len(df)), 250, replace=False))
    row = lambda t: [int(t)] + [None if np.isnan(v) else float(v) for v in Fr[t, [0, 2, 4, 5]]]  # noqa: E731
    case = dict(params=p, rows=[row(t) for t in ts])
    if p["bandwidth"] == 0:
        idx, _ = core.neighbours(
            d.emb, d.state, y2, p["w"], p["delay"], p["h"], p["lookback"], p["k"], p["kMin"],
            p["excl"], p["regime"], p["warmup"],
        )  # fmt: skip
        case["neighbours"] = [[int(t), [int(i) for i in idx[t] if i >= 0]] for t in ts]
    cases.append(case)
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
    json.dump(cases, fh)
sys.exit(subprocess.call(["node", str(OUT / "parity.mjs"), fh.name]))
