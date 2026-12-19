"""
Smile interpolation across the vol surface.

Architecture
------------
The market snapshot stores vols at 5 fixed delta pillars × 6 tenors:

  Pillars (call-equivalent delta): 10DC=0.10, 25DC=0.25, ATM≈0.50, 25DP→0.75, 10DP→0.90
  Tenors: 1W, 1M, 2M, 3M, 6M, 1Y

SmileInterpolator builds a per-tenor natural cubic spline in call-equivalent
delta space, then interpolates across time using total-variance (σ²T linear in T)
at each delta query.

Spline coordinate: unadjusted forward call delta x = N(d1) (put x = 1 + put delta).

Quote convention: the pair's facts say whether its broker deltas include the premium
(``options.premium_included_in_delta``; analytics/strike_resolver.py). Unadjusted pairs
place the pillars at x = 0.10 / 0.25 / 0.50 / 0.75 / 0.90 exactly as before. Premium-adjusted
pairs first solve each pillar's strike in that convention at the pillar's own vol (ATM is the
premium-adjusted delta-neutral straddle, K = F·e^(−σ²T/2), i.e. x = N(σ√T)) and fit the spline
at those x, so the nodes differ by tenor. ``vol_at_delta`` then reads a delta in the pair's
convention, and ``atm_vol`` is the ATM pillar whichever convention applies.

ATM pillar: the delta-neutral straddle by default (FX). A pair whose facts set
``options.atm_convention`` to ``"ATMF"`` (crypto: Deribit quotes ATM at the forward) places
it at K = F, i.e. x = N(σ√T/2), in either delta convention.

vol_at_delta(delta, horizon_days):
  - Accepts call delta (positive) or put delta (negative).
  - Interpolates smile at each bracketing tenor, then total-variance across time.

vol_at_strike(K, F, T, horizon_days):
  - Iterative: start with ATM vol, compute call_delta, look up smile vol,
    recompute delta. Converges in 2–3 steps for typical smile shapes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.stats import norm

from data.schema import CurrencySnapshot

# Pillar labels and their call-equivalent delta values.
# 10DP / 25DP are OTM puts; by put-call parity (forward delta, no premium):
#   call_delta = 1 + put_delta   →   25DP (put Δ = -0.25) → call Δ = 0.75
_PILLARS: list[str]  = ["10DC", "25DC", "ATM", "25DP", "10DP"]
_CALL_DELTAS: list[float] = [0.10,   0.25,   0.50,  0.75,   0.90]

_TENOR_DAYS: dict[str, int] = {
    "1W": 7, "1M": 30, "2M": 60, "3M": 91, "6M": 182, "9M": 273, "1Y": 365,
}


# ---------------------------------------------------------------------------
# Pluggable surface interface
# ---------------------------------------------------------------------------

@runtime_checkable
class VolSurface(Protocol):
    """Stable interface every vanilla pricing site depends on.

    Implementations decide HOW the vol is built (cubic-spline smile today, SABR
    later); call sites only ever ask for a vol at a strike or a delta. Swapping
    the build method, the pillar resolution, or the interpolation scheme is a
    change behind this interface, never at the call site.

    ``vol_at_delta`` takes a *signed* delta: a positive call delta in (0,1) or a
    negative put delta in (-1,0), matching ``black_scholes`` delta conventions.
    """

    def vol_at_strike(self, K: float, F: float, horizon_days: int) -> float: ...

    def vol_at_delta(self, delta: float, horizon_days: int) -> float: ...

    def atm_vol(self, horizon_days: int) -> float: ...


class FlatSurface:
    """Degenerate surface: returns one ATM vol for every strike and delta.

    This is the flat-smile approximation expressed as a first-class surface, so
    every pricing site can hold a ``VolSurface`` unconditionally instead of
    branching on ``smile is None``. Pricing against a ``FlatSurface(atm_vol)`` is
    byte-for-byte identical to the legacy scalar-vol path.
    """

    __slots__ = ("_v", "premium_adjusted")

    def __init__(self, atm_vol: float, premium_adjusted: bool = False) -> None:
        self._v = float(atm_vol)
        self.premium_adjusted = premium_adjusted

    def vol_at_strike(self, K: float, F: float, horizon_days: int) -> float:
        return self._v

    def vol_at_delta(self, delta: float, horizon_days: int) -> float:
        return self._v

    def atm_vol(self, horizon_days: int) -> float:
        return self._v


def build_vol_surface(
    ccy: CurrencySnapshot,
    *,
    method: str = "cubic_spline",
    **params,
) -> VolSurface:
    """Construct a VolSurface for a pair via the chosen build method.

    ``method`` selects the builder; ``**params`` carry resolution/interpolation
    knobs forwarded to that builder. Add a new method (e.g. ``"sabr"``) by adding
    a branch here and a class that satisfies the ``VolSurface`` protocol — no
    call site changes. Raises ``ValueError`` for an unknown method or, for
    ``cubic_spline``, an incomplete surface.
    """
    if method == "cubic_spline":
        return SmileInterpolator(ccy, **params)
    raise ValueError(f"Unknown vol surface build method: {method!r}")


def smile_skew_spread(
    surface: VolSurface | None,
    K: float,
    F: float,
    horizon_days: int,
) -> float:
    """Sticky-delta skew spread: vol_at_strike(K) minus the ATM vol at horizon.

    Used to re-anchor a scenario's ATM vol level (which carries term structure
    and any vol shock) while applying the surface's skew shape at the strike's
    delta *under the scenario forward* — i.e. sticky-delta. Returns 0.0 for a
    None or flat surface, so the caller's scalar vol is reproduced exactly.
    """
    if surface is None:
        return 0.0
    atm = surface.atm_vol(horizon_days)
    return surface.vol_at_strike(K, F, horizon_days) - atm


@dataclass(frozen=True)
class _TenorSmile:
    """Cubic spline fit for a single tenor."""
    tenor_days: int
    T: float               # tenor_days / 365
    spline: CubicSpline    # x = unadjusted call delta, y = vol
    lo: float              # outermost nodes: vol is flat beyond them
    hi: float
    x_atm: float           # where the ATM pillar sits (0.5 unadjusted; N(σ√T) premium-adjusted)

    def at(self, x):
        """Vol at unadjusted call delta x (scalar or array), flat beyond the outermost pillars."""
        return self.spline(np.clip(x, self.lo, self.hi))


class SmileInterpolator:
    """
    Interpolates vol at arbitrary (delta, horizon) from the 5-pillar surface.

    Usage:
        interp = SmileInterpolator(ccy)
        vol = interp.vol_at_delta(-0.25, horizon_days=120)   # 25-delta put at 4M
        vol = interp.vol_at_strike(5.50, F=5.897, horizon_days=120)
    """

    def __init__(
        self,
        ccy: CurrencySnapshot,
        *,
        pillars: list[str] | None = None,
        call_deltas: list[float] | None = None,
        tenor_days: dict[str, int] | None = None,
        bc_type: str = "not-a-knot",
        delta_clip: tuple[float, float] | None = None,
        premium_adjusted: bool | None = None,
    ) -> None:
        from analytics.strike_resolver import atm_is_forward_for_pair, premium_adjusted_for_pair

        self._ccy = ccy
        self.premium_adjusted = (premium_adjusted_for_pair(ccy.pair) if premium_adjusted is None
                                 else premium_adjusted)
        self.atm_at_forward = atm_is_forward_for_pair(ccy.pair)
        self._clip = delta_clip
        self._pillars = pillars or list(_PILLARS)
        self._call_deltas = call_deltas or list(_CALL_DELTAS)
        self._tenor_days = tenor_days or dict(_TENOR_DAYS)
        self._bc_type = bc_type
        self._delta_lo, self._delta_hi = delta_clip or (
            self._call_deltas[0], self._call_deltas[-1]
        )
        self._tenors: list[_TenorSmile] = self._build_tenors()
        if (self.premium_adjusted or self.atm_at_forward) and delta_clip is None:
            self._delta_lo = min(t.lo for t in self._tenors)
            self._delta_hi = max(t.hi for t in self._tenors)

    def _build_tenors(self) -> list[_TenorSmile]:
        smiles = []
        for label, days in self._tenor_days.items():
            vols = []
            for pillar in self._pillars:
                v = self._ccy.get_vol(label, pillar)  # type: ignore[arg-type]
                if v is None:
                    break
                vols.append(v)
            if len(vols) == len(self._pillars):
                T = days / 365.0
                nodes = (self._adjusted_nodes(vols, T) if self.premium_adjusted
                         else list(self._call_deltas))
                if self.atm_at_forward and 0.5 in self._call_deltas:
                    i = self._call_deltas.index(0.5)    # K = F: d1 = σ√T/2 in either delta convention
                    nodes[i] = float(norm.cdf(0.5 * vols[i] * math.sqrt(T)))
                    if any(b <= a for a, b in zip(nodes, nodes[1:])):
                        raise ValueError(f"{self._ccy.pair}: ATM-forward pillar out of order at {days} days")
                spline = CubicSpline(
                    nodes, vols,
                    bc_type=self._bc_type,
                    extrapolate=True,
                )
                lo, hi = self._clip if self._clip else (nodes[0], nodes[-1])
                x_atm = nodes[self._call_deltas.index(0.5)] if 0.5 in self._call_deltas else 0.5
                smiles.append(_TenorSmile(days, T, spline, lo, hi, x_atm))
        if not smiles:
            raise ValueError(f"No complete vol surface for {self._ccy.pair}")
        smiles.sort(key=lambda s: s.tenor_days)
        return smiles

    def _adjusted_nodes(self, vols: list[float], T: float) -> list[float]:
        """Unadjusted call delta of each pillar whose quote is a premium-adjusted delta, at its own vol."""
        from analytics.strike_resolver import premium_adjusted_d2

        nodes = []
        for x, vol in zip(self._call_deltas, vols):
            s = vol * math.sqrt(T)
            if x == 0.5:                       # premium-adjusted delta-neutral straddle: d1 = σ√T
                nodes.append(float(norm.cdf(s)))
                continue
            is_call = x < 0.5
            d2 = premium_adjusted_d2(x if is_call else 1.0 - x, s, is_call)
            nodes.append(float(norm.cdf(d2 + s)))
        if any(b <= a for a, b in zip(nodes, nodes[1:])):
            raise ValueError(f"{self._ccy.pair}: premium-adjusted pillars are out of order at {T * 365:.0f} days")
        return nodes

    def vol_at_delta(self, delta: float, horizon_days: int) -> float:
        """
        Interpolate vol at a given forward delta and horizon.

        Args:
            delta: call delta ∈ (0,1) or put delta ∈ (-1,0).
            horizon_days: horizon in calendar days.
        Returns:
            Annualised implied vol (e.g. 0.175 = 17.5%).
        """
        T = horizon_days / 365.0
        if self.premium_adjusted:
            return self._vol_at_adjusted_delta(delta, T, horizon_days)
        call_delta = _to_call_delta(delta)
        call_delta = float(np.clip(call_delta, self._delta_lo, self._delta_hi))
        return self._interp_total_variance(call_delta, T)

    def atm_vol(self, horizon_days: int) -> float:
        """The ATM pillar vol at this horizon (total-variance interpolation across tenors)."""
        return self._interp(horizon_days / 365.0, lambda t: float(t.at(t.x_atm)))

    def _vol_at_adjusted_delta(self, delta: float, T: float, horizon_days: int) -> float:
        """Vol at a premium-adjusted delta: the σ with σ = smile(x), x the unadjusted call delta of the
        strike whose premium-adjusted delta at σ is ``delta``. Solved by fixed-point iteration (the smile's
        slope in x is small), damped if it stalls."""
        from analytics.strike_resolver import premium_adjusted_d2

        is_call = delta > 0
        target = abs(delta)
        sigma = self.atm_vol(horizon_days)
        if T <= 0:
            return sigma
        for i in range(200):
            s = sigma * math.sqrt(T)
            x = float(norm.cdf(premium_adjusted_d2(target, s, is_call) + s))
            new = self._interp_total_variance(float(np.clip(x, self._delta_lo, self._delta_hi)), T)
            if abs(new - sigma) < 1e-12:
                return new
            sigma = new if i < 50 else 0.5 * (sigma + new)
        raise ValueError(f"{self._ccy.pair}: no smile vol for premium-adjusted delta {delta} at {horizon_days} days")

    def vol_at_strike(
        self,
        K: float,
        F: float,
        horizon_days: int,
        max_iter: int = 10,
        tol: float = 1e-10,
    ) -> float:
        """
        Derive smile vol for a given strike via iteration.

        Algorithm:
          1. Start with ATM vol as initial guess.
          2. Compute call_delta = N(d1) at current vol.
          3. Look up smile vol at that delta.
          4. Repeat until vol converges; if iteration stalls, solve the bounded
             call-delta fixed point. Never return an unfinished iteration.
        """
        T = horizon_days / 365.0
        sigma = self.atm_vol(horizon_days)  # ATM seed

        for _ in range(max_iter):
            if T <= 0 or sigma <= 0:
                break
            d1 = (math.log(F / K) + 0.5 * sigma ** 2 * T) / (sigma * math.sqrt(T))
            call_delta = float(norm.cdf(d1))
            call_delta = float(np.clip(call_delta, self._delta_lo, self._delta_hi))
            sigma_new = self._interp_total_variance(call_delta, T)
            if abs(sigma_new - sigma) < tol:
                return sigma_new
            sigma = sigma_new

        if T <= 0:
            return sigma

        def residual(delta):
            vol = self._interp_total_variance(delta, T)
            if not math.isfinite(vol) or vol <= 0:
                raise ValueError("Smile inversion requires finite positive volatility")
            d1 = (math.log(F / K) + 0.5 * vol ** 2 * T) / (vol * math.sqrt(T))
            implied_delta = float(np.clip(norm.cdf(d1), self._delta_lo, self._delta_hi))
            return implied_delta - delta

        root = brentq(residual, self._delta_lo, self._delta_hi, xtol=1e-13)
        return self._interp_total_variance(root, T)

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _interp_total_variance(self, call_delta: float, T: float) -> float:
        """Total-variance interpolation across tenors at a fixed call_delta."""
        return self._interp(T, lambda t: float(t.at(call_delta)))

    def _interp(self, T: float, vol_of) -> float:
        """Total-variance interpolation across tenors of ``vol_of(tenor)``."""
        tenors = self._tenors

        tvars: list[tuple[float, float]] = [
            (s.T, vol_of(s) ** 2 * s.T)
            for s in tenors
        ]

        if T <= tvars[0][0]:
            return vol_of(tenors[0])
        if T >= tvars[-1][0]:
            return vol_of(tenors[-1])

        for i in range(len(tvars) - 1):
            t0, var0 = tvars[i]
            t1, var1 = tvars[i + 1]
            if t0 <= T <= t1:
                w = (T - t0) / (t1 - t0)
                var_interp = var0 + w * (var1 - var0)
                return math.sqrt(max(var_interp / T, 0.0))

        return vol_of(tenors[-1])


def _to_call_delta(delta: float) -> float:
    """Convert put delta (-1, 0) to call-equivalent delta (0, 1). Calls pass through."""
    if delta < 0:
        return 1.0 + delta
    return delta
