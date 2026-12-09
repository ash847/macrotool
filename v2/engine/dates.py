"""The three dates of an analysis, kept apart (founder, 2026-12-09).

* **Today** — the trade date. A tenor ("6m") is counted from today, and the option's time to
  expiry is today → expiry. Comes from the service clock, never from the market data.
* **Expiry** — an absolute date, stored on the view, so a saved trade means the same thing later.
* **Market data date** — the date the snapshot is from. The snapshot stands in for today's market
  (it is illustrative); its date is reported, never used to count time.

Tenors use calendar months: 6m from 9 Dec 2026 is 9 Jun 2027 (a month-end clamps: 31 Aug + 6m =
28 Feb). A date that lands on a weekend rolls to the next Monday. No holiday calendar.
"""

from __future__ import annotations

import calendar
import re
from datetime import date, timedelta

_UNITS = {
    "d": "d", "day": "d", "days": "d",
    "w": "w", "wk": "w", "wks": "w", "week": "w", "weeks": "w",
    "m": "m", "mo": "m", "mos": "m", "mth": "m", "mths": "m", "month": "m", "months": "m",
    "y": "y", "yr": "y", "yrs": "y", "year": "y", "years": "y",
}
_TENOR = re.compile(r"^\s*(\d+)\s*([a-z]+)\s*$", re.I)


def parse_tenor(text: str) -> tuple[int, str]:
    """'6m', '6 months', '2w', '1y', '45d' → (count, unit). Raises ValueError otherwise."""
    m = _TENOR.match(text or "")
    unit = _UNITS.get(m.group(2).lower()) if m else None
    if not m or unit is None or int(m.group(1)) <= 0:
        raise ValueError(f"not a tenor: {text!r}; use a number and d, w, m or y, e.g. '6m', '2w', '1y'")
    return int(m.group(1)), unit


def normalise_tenor(text: str) -> str:
    n, unit = parse_tenor(text)
    return f"{n}{unit}"


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def roll_weekend(d: date) -> date:
    """Saturday or Sunday → the following Monday."""
    return d + timedelta(days=(7 - d.weekday()) % 7) if d.weekday() >= 5 else d


def expiry_from_tenor(today: date, tenor: str) -> tuple[date, bool]:
    """→ (expiry, rolled): the tenor counted from today, rolled off a weekend."""
    n, unit = parse_tenor(tenor)
    raw = {"d": lambda: today + timedelta(days=n), "w": lambda: today + timedelta(weeks=n),
           "m": lambda: _add_months(today, n), "y": lambda: _add_months(today, 12 * n)}[unit]()
    out = roll_weekend(raw)
    return out, out != raw
