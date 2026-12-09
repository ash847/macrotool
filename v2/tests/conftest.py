"""Pin "today" for the V2 suite.

Since 2026-12-09 time to expiry counts from today (``v2.engine.dates``), so a test that let the service
read the real date would price differently every day, and its fixed expiries would one day lie in the past.
Every service built without its own clock gets today = the market data date (16 Sep 2026), the date the
expected figures were written against. Session-scoped so module fixtures that build results are pinned too.
Tests of the date handling pass their own clock.
"""

from datetime import datetime, timezone

import pytest

PINNED_TODAY = datetime(2026, 9, 16, tzinfo=timezone.utc)


@pytest.fixture(autouse=True, scope="session")
def _pinned_today():
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("v2.service.service.wall_clock", lambda: PINNED_TODAY)
        yield
