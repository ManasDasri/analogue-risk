"""Input validation at the Python/Rust boundary and the data/API fixes from the 2026-12 audit."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from analogue_risk import Analogue, volatility_forecast  # noqa: E402
from analogue_risk import _core as core  # noqa: E402
from analogue_risk import data as D  # noqa: E402
from analogue_risk import vol as V  # noqa: E402

rng = np.random.default_rng(0)
N = 3000
EMB, Y = rng.normal(size=(N, 2)), rng.normal(size=N)
ONES = np.ones(20)


@pytest.mark.parametrize(
    "call",
    [
        lambda: core.features(ONES, ONES[:-1], ONES, 50.0, 14, 100),
        lambda: core.features(ONES, ONES, ONES, 50.0, 0, 100),
        lambda: core.embed(np.zeros(50), np.ones(50), 10, 3, True),
        lambda: core.embed(np.zeros(50), np.ones(49), 10, 2, True),
        lambda: core.backtest(
            *(ONES,) * 4, np.ones(5, np.int8), ONES, ONES, 1.5, 5, 0.0, True, False, True, 1.0
        ),
        lambda: core.legacy_v1(ONES, ONES, ONES[:-1]),
        lambda: core.forecast(EMB, np.full(N, 2, np.uint8), Y[:, None], 0, 5, 5, 10**9, 20, 5, 5, True, 500),
        lambda: core.neighbours(
            EMB, np.zeros(N - 1, np.uint8), Y[:, None], 0, 5, 5, 10**9, 20, 5, 5, True, 500
        ),
    ],
)
def test_bad_shapes_raise_value_error_not_panic(call):
    with pytest.raises(ValueError):
        call()


def test_analogue_rejects_non_binary_state_and_binding_exclusion():
    model = Analogue(horizon=5, min_history=1000)
    with pytest.raises(ValueError, match="state"):
        model.forecast(EMB, Y, state=rng.integers(0, 3, N))
    with pytest.raises(ValueError, match="state"):
        model.forecast(EMB, Y, state=np.r_[np.nan, np.ones(N - 1)])
    with pytest.raises(ValueError, match="history"):
        Analogue(horizon=50, k=200, min_history=500)
    Analogue(horizon=50, k=200, min_history=500, bandwidth=0.5)  # kernel mode has no exclusion zone


def test_rolling_tail_skips_nan_like_numpy():
    r = np.r_[np.nan, np.arange(1.0, 30)]
    q, _ = core.rolling_tail(r, 10, 0.1)
    assert q[-1] == pytest.approx(np.quantile(r[-10:], 0.1))
    q2, _ = core.rolling_tail(r[1:], 10, 0.1)  # unchanged for finite input
    assert np.array_equal(q[1:][9:], q2[9:])


def test_cache_dir_is_created_with_parents_and_start_is_applied(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "DATA", tmp_path / "no" / "such" / "dir")
    idx = pd.date_range("2020-01-01", periods=48, freq="h")
    frame = pd.DataFrame({k: 1.0 for k in D.COLS}, index=idx)
    monkeypatch.setattr(D, "_binance_api", lambda *a: frame)
    df = D.binance("TESTUSDT", "1h", start="2020-01-02")
    assert (D.DATA / "binance_TESTUSDT_1h.csv.gz").exists()
    assert df.index[0] == pd.Timestamp("2020-01-02")


def test_k_min_override_reaches_the_engine():
    d = V.VolData(_market(), V.VolConfig(h=5, min_hist=1000, regime_len=500, long_halflife=250))
    _, _, base = V.analogue(d)
    _, _, strict = V.analogue(d, k_min=10**6)  # no regime group can qualify
    assert np.isfinite(base[:, 0]).any() and not np.isfinite(strict[:, 0]).any()


def test_volatility_forecast_preset_follows_bar_size(monkeypatch):
    seen = []

    def fake(d, cfg):
        seen.append(cfg)
        n = len(d.r)
        return np.zeros(n), np.zeros(n), np.zeros((n, 6))

    monkeypatch.setattr(V, "analogue", fake)
    daily = _market(freq="D").df
    volatility_forecast(daily, horizon=24)
    volatility_forecast(daily, horizon=22)
    volatility_forecast(_market(freq="h").df, horizon=12)
    assert [c.har for c in seen] == [V.DAILY_W.har, V.DAILY_M.har, V.HOURLY.har]
    assert [c.h for c in seen] == [24, 22, 12] and seen[1].k == V.DAILY_M.k


def _market(n=4000, freq="D"):
    from analogue_risk.model import Market

    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n)))
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame(
        dict(open=o, high=np.maximum(o, c) * 1.001, low=np.minimum(o, c) * 0.999, close=c, volume=1.0),
        index=pd.date_range("2000", periods=n, freq=freq),
    )
    return Market(df)
