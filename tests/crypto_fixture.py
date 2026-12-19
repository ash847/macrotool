"""SYNTHETIC BTCUSD / ETHUSD market data for tests only — not market data, never for pricing.

The real entries are in data/market_snapshot.json (Deribit, 16 Dec 2026). These made-up levels stay so the
currency tests don't move each time the snapshot is refreshed; they only need to be shaped like a crypto
market (high vol, contango basis, two-way skew).
The USD discount curve is the snapshot's own (copied from USDJPY), as a real entry would carry.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from data.schema import CurrencySnapshot, MarketSnapshot
from data.snapshot_loader import _DEFAULT_SNAPSHOT_PATH, load_snapshot

_TENORS = (("1W", 7), ("1M", 30), ("2M", 60), ("3M", 91), ("6M", 182), ("1Y", 365))
_DELTAS = ("10DP", "25DP", "ATM", "25DC", "10DC")

# spot, annual basis (contango), ATM vol by tenor, smile offsets by delta (vol points)
_SPECS = {
    "BTCUSD": (100_000.0, 0.06, (0.48, 0.50, 0.52, 0.53, 0.55, 0.57), (0.06, 0.025, 0.0, 0.015, 0.04)),
    "ETHUSD": (3_500.0, 0.07, (0.62, 0.65, 0.67, 0.68, 0.70, 0.72), (0.07, 0.03, 0.0, 0.02, 0.05)),
}


def crypto_currency(pair: str) -> CurrencySnapshot:
    spot, basis, atm, smile = _SPECS[pair]
    base = load_snapshot()
    usd_curve = base.get("USDJPY").usd_df_curve
    forwards = []
    for tenor, days in _TENORS:
        if tenor in ("1W", "2M"):
            continue  # snapshot forwards carry 1M/3M/6M/1Y like the FX entries
        outright = spot * math.exp(basis * days / 365)
        forwards.append({"tenor": tenor, "points": outright - spot, "outright": outright})
    vols = [{"tenor": tenor, "delta": d, "vol": atm[i] + smile[j]}
            for i, (tenor, _) in enumerate(_TENORS) for j, d in enumerate(_DELTAS)]
    return CurrencySnapshot.model_validate({
        "pair": pair, "instrument_type": "Cash-settled", "spot": spot, "as_of": str(base.snapshot_date),
        "forwards": forwards, "vol_surface": vols,
        "usd_df_curve": [d.model_dump() for d in usd_curve],
    })


def snapshot_with_crypto() -> MarketSnapshot:
    snap = load_snapshot()
    currencies = dict(snap.currencies)
    for pair in _SPECS:
        currencies[pair] = crypto_currency(pair)
    return snap.model_copy(update={"currencies": currencies})


def write_snapshot_with_crypto(path: Path) -> Path:
    """The real snapshot file plus the synthetic crypto entries, for loaders that read a file."""
    raw = json.loads(Path(_DEFAULT_SNAPSHOT_PATH).read_text())
    for pair in _SPECS:
        raw["currencies"][pair] = json.loads(crypto_currency(pair).model_dump_json())
    path.write_text(json.dumps(raw))
    return path
