"""
Exact forward-delta inversion, in either market convention.

* **Unadjusted** forward delta, ``N(d1)`` for a call: the convention when the premium is paid in the
  quote currency (EURUSD, GBPUSD, crypto paid in USD).
* **Premium-adjusted** forward delta, ``(K/F)·N(d2)`` for a call and ``(K/F)·N(−d2)`` for a put: the
  convention when the premium is paid in the base currency (USD/EM, USDJPY, EURPLN). The hedge
  is reduced by the premium, which is itself an exposure to the base currency. A 25Δ call is
  nearer the money than its unadjusted namesake, and a 25Δ put further out.

The premium-adjusted call delta is not monotonic in strike: it rises from 0 (K→0), peaks, and falls back
to 0 (K→∞), so a given delta has two strikes. The market takes the higher, out-of-the-money one, which
is the side resolved here; a delta above the peak has no strike and is refused.

Each pair's convention is ``options.premium_included_in_delta`` in its facts file
(``premium_adjusted_for_pair``). ATM-forward is a separate anchor (K=F), not a synonym for 50-delta.
"""

from __future__ import annotations

import math
from statistics import NormalDist

from scipy.optimize import brentq
from scipy.special import log_ndtr

# Public request grammar range; the exact mathematical resolver accepts (0, 1).
# ATMF remains K=F, distinct from a 50-delta strike.
MIN_DELTA, MAX_DELTA = 0.10, 0.50

def _strike(fwd: float, vol: float, T: float, delta: float, is_call: bool) -> float:
    if not all(math.isfinite(x) for x in (fwd, vol, T, delta)):
        raise ValueError("Strike inputs must be finite")
    if fwd <= 0 or vol <= 0 or T <= 0 or not 0 < delta < 1:
        raise ValueError("Forward, vol and tenor must be positive; delta must be in (0, 1)")
    z = NormalDist().inv_cdf(delta)
    sign = -1.0 if is_call else 1.0
    return fwd * math.exp(0.5 * vol * vol * T + sign * z * vol * math.sqrt(T))


def otm_call_strike(fwd: float, vol: float, T: float, delta: float) -> float:
    """Strike at the given call forward delta; historical function name retained."""
    return _strike(fwd, vol, T, delta, True)


def otm_put_strike(fwd: float, vol: float, T: float, delta: float) -> float:
    """Strike at the given absolute put forward delta (not necessarily below F)."""
    return _strike(fwd, vol, T, delta, False)


# ---------------------------------------------------------------------------
# Premium-adjusted forward delta
# ---------------------------------------------------------------------------

_D_BOUND = 30.0
_LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)


def premium_adjusted_for_pair(pair: str) -> bool:
    """True when the pair's facts say its deltas include the premium (premium paid in the base currency)."""
    from knowledge_engine.loader import load_convention_facts

    try:
        facts = load_convention_facts(pair)
    except Exception:  # noqa: BLE001 - a pair with no facts file keeps the unadjusted convention
        return False
    return bool(facts.get("options", {}).get("premium_included_in_delta", False))


def atm_is_forward_for_pair(pair: str) -> bool:
    """True when the pair's ATM vol is quoted at the forward (K = F) rather than the delta-neutral straddle."""
    from knowledge_engine.loader import load_convention_facts

    try:
        facts = load_convention_facts(pair)
    except Exception:  # noqa: BLE001
        return False
    return str(facts.get("options", {}).get("atm_convention", "DNS")).upper() == "ATMF"


def _log_pa(d2: float, s: float, is_call: bool) -> float:
    """log of the premium-adjusted delta (unsigned) at d2, with s = σ√T: K/F = exp(−d2·s − s²/2)."""
    return -d2 * s - 0.5 * s * s + float(log_ndtr(d2 if is_call else -d2))


def _call_peak_d2(s: float) -> float:
    """d2 where the premium-adjusted call delta peaks: n(d2) = s·N(d2)."""
    return brentq(lambda d: -0.5 * d * d - _LOG_SQRT_2PI - float(log_ndtr(d)) - math.log(s),
                  -_D_BOUND, _D_BOUND, xtol=1e-14)


def max_premium_adjusted_call_delta(vol: float, T: float) -> float:
    """The largest premium-adjusted call delta any strike has at this vol and tenor."""
    s = vol * math.sqrt(T)
    return math.exp(_log_pa(_call_peak_d2(s), s, True))


def premium_adjusted_d2(delta: float, s: float, is_call: bool) -> float:
    """d2 at which the premium-adjusted forward delta (unsigned, in (0, 1)) equals ``delta``, with s = σ√T.

    Calls take the out-of-the-money root (above the peak strike); raises ValueError when ``delta`` is
    above the peak, i.e. no call strike has it."""
    if not 0 < delta < 1 or s <= 0:
        raise ValueError("delta must be in (0, 1) and σ√T positive")
    target = math.log(delta)
    if is_call:
        peak = _call_peak_d2(s)
        if _log_pa(peak, s, True) < target:
            raise ValueError(
                f"No strike has a premium-adjusted call delta of {delta:.0%} at this vol and tenor "
                f"(the most any call has is {math.exp(_log_pa(peak, s, True)):.0%}).")
        return brentq(lambda d: _log_pa(d, s, True) - target, -_D_BOUND, peak, xtol=1e-14)
    return brentq(lambda d: _log_pa(d, s, False) - target, -_D_BOUND, _D_BOUND, xtol=1e-14)


def strike_from_delta(fwd: float, vol: float, T: float, delta: float, is_call: bool, *,
                      premium_adjusted: bool = False) -> float:
    """Strike at the given unsigned forward delta, in the pair's convention."""
    if not premium_adjusted:
        return _strike(fwd, vol, T, delta, is_call)
    if not all(math.isfinite(x) for x in (fwd, vol, T, delta)):
        raise ValueError("Strike inputs must be finite")
    if fwd <= 0 or vol <= 0 or T <= 0 or not 0 < delta < 1:
        raise ValueError("Forward, vol and tenor must be positive; delta must be in (0, 1)")
    s = vol * math.sqrt(T)
    d2 = premium_adjusted_d2(delta, s, is_call)
    return fwd * math.exp(-d2 * s - 0.5 * s * s)


def delta_at_strike(K: float, fwd: float, T: float, vol: float, is_call: bool, *,
                    premium_adjusted: bool = False) -> float:
    """Unsigned forward delta of one option at strike K, in the pair's convention."""
    s = vol * math.sqrt(T)
    d1 = (math.log(fwd / K) + 0.5 * s * s) / s
    nd = NormalDist()
    if not premium_adjusted:
        return nd.cdf(d1) if is_call else 1.0 - nd.cdf(d1)
    d2 = d1 - s
    return K / fwd * (nd.cdf(d2) if is_call else nd.cdf(-d2))
