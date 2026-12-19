"""Expected daily mark-to-market P&L vol over the life of a structure (pure, no IO).

The question a PM's daily vol budget asks: "if I hold this to expiry, how much
will its mark move day to day?" For a structure with base-ccy MtM ``V(t, S)`` per
unit notional, the daily P&L on business day ``k`` is
``ΔV_k = V(t_{k+1}, S_{k+1}) − V(t_k, S_k)``. The figure reported is the pooled
daily P&L vol over the life:

    daily_vol² = (1/N) Σ_k E[ΔV_k²] − ((1/N) Σ_k E[ΔV_k])²

which is what the std of every daily P&L, over every path, comes to. Each
``E[·]`` depends only on where spot can be at the start of day ``k`` and how it
can move during that day, never on the route there, so it is computed by
deterministic quadrature over (date, spot, next-day move) instead of Monte
Carlo: same inputs → same number, to the last decimal.

Grid
----
- **Dates.** ``N`` business days span the trade (weekends spread evenly, so a
  business day is ``T/N`` of its life). About 20 days are evaluated, closer
  together at both ends, the last 5 one by one; days in between are linearly
  interpolated. The last day ends at expiry, where the next-day value is the payoff.
- **Spot at the start of a day.** Lognormal at the market forward (risk-neutral
  drift ``r_d − r_f``, ATM vol). Composite Gauss–Legendre in standard-normal
  units, split at every strike / barrier and, late in the trade, at extra points
  around them: near expiry the P&L vol sits in a narrow band around each strike,
  which a coarse grid would step over.
- **The day's move.** Same composite rule over the 1-day return, again split at
  strikes / barriers, so a digital's or a kinked payoff's jump on the last days
  is integrated piece by piece rather than sampled.

Valuation mirrors ``analytics.scenario_pricer._value_variant``, vectorised: a
resolved contract's vanilla legs on the sticky-delta smile (this covers every
vanilla-leg family, any-ratio spreads included), the family code otherwise,
digital / ERKO legs on flat vol, base-ccy MtM = quote value ÷ prevailing spot.
Engine code is read, never changed (V2 rule): the array smile solve lives here.
Guards: ``v2/tests/test_pnl_vol.py`` (parity with the scalar repricer, grid
convergence, fixed-seed Monte Carlo).

Not covered yet (``None``): path-dependent barriers (rko, european_digital_rko,
both disabled). Assumes the trade is held to expiry: a stop-loss or knock-out
would lower the figure (survival weighting is a later step).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import ndtr

_RATIOS = {"1x1_spread": 1.0, "1x1.5_spread": 1.5, "1x2_spread": 2.0}
_LEG_FAMILIES = frozenset({"vanilla", "1x2x1_spread", "seagull", "ratio_spread", *_RATIOS})
SUPPORTED_STRUCTURES = _LEG_FAMILIES | {"european_digital", "european_rko"}


# ---------------------------------------------------------------------------
# What gets revalued
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Package:
    """A structure reduced to what revaluation needs. ``legs`` = vanilla legs
    ``(is_call, strike, signed quantity)`` per unit notional, priced on the smile;
    ``digital`` / ``erko`` = the European packages, priced on flat vol."""
    legs: tuple[tuple[bool, float, float], ...] = ()
    digital: tuple[float, bool] | None = None                 # (strike, is_call)
    digital_pays_quote: bool = False                          # digital pays K quote units, not 1 base unit
    erko: tuple[float, float, bool] | None = None             # (strike, barrier, is_call)

    @property
    def features(self) -> tuple[float, ...]:
        """Levels where the expiry payoff kinks or jumps: strikes and barrier."""
        out = [k for _, k, _ in self.legs]
        if self.digital:
            out.append(self.digital[0])
        if self.erko:
            out += [self.erko[0], self.erko[1]]
        return tuple(sorted(set(out)))


def package_for(family: str, variant, is_call: bool) -> Package | None:
    """The package behind an engine ``PricedVariant``; None if not covered.

    A resolved contract (fixed vanilla legs) is used whenever the variant carries
    one, exactly as ``_value_variant`` does; otherwise the family's own legs."""
    contract = getattr(variant, "resolved_contract", None)
    if contract is not None:
        from analytics.product_model import Right
        return Package(legs=tuple((leg.right == Right.CALL, float(leg.strike), float(leg.signed_notional))
                                  for leg in contract.legs))
    K = [float(k) for k in variant.strikes]
    c = is_call
    if family == "vanilla":
        return Package(legs=((c, K[0], 1.0),))
    if family in _RATIOS:
        return Package(legs=((c, K[0], 1.0), (c, K[1], -_RATIOS[family])))
    if family == "1x2x1_spread":
        return Package(legs=((c, K[0], 1.0), (c, K[1], -2.0), (c, K[2], 1.0)))
    if family == "seagull":
        return Package(legs=((c, K[0], 1.0), (c, K[1], -1.0), (not c, K[2], -(variant.wing_ratio or 0.0))))
    if family == "european_digital":
        return Package(digital=(K[0], c), digital_pays_quote=getattr(variant, "payout_ccy", "base") == "quote")
    if family == "european_rko":
        return Package(erko=(K[0], float(variant.barrier), c))
    return None


# ---------------------------------------------------------------------------
# Vectorised valuation (mirror of scenario_pricer._value_variant)
# ---------------------------------------------------------------------------

def _vanilla(S, K, tau, sig, r_d, r_f, call: bool):
    if tau <= 0:
        return np.maximum(S - K, 0.0) if call else np.maximum(K - S, 0.0)
    F = S * math.exp((r_d - r_f) * tau)
    df = math.exp(-r_d * tau)
    v = sig * math.sqrt(tau)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    d2 = d1 - v
    if call:
        return df * (F * ndtr(d1) - K * ndtr(d2))
    return df * (K * ndtr(-d2) - F * ndtr(-d1))


def _digital(S, K, tau, sig, r_d, r_f, call: bool):
    """Quote-ccy cash-or-nothing paying 1 (flat vol, as the scenario pricer)."""
    if tau <= 0:
        return (S > K).astype(float) if call else (S < K).astype(float)
    F = S * math.exp((r_d - r_f) * tau)
    df = math.exp(-r_d * tau)
    v = sig * math.sqrt(tau)
    d2 = (np.log(F / K) - 0.5 * v * v) / v
    return df * ndtr(d2) if call else df * ndtr(-d2)


def strike_vols(surface, K, F, horizon_days: float, max_iter: int = 60, tol: float = 1e-10) -> np.ndarray:
    """Strike vol over broadcast ``K`` / ``F`` arrays at one horizon: the
    self-consistent σ with ``σ = smile(call_delta(K, F, σ))`` — what
    ``SmileInterpolator.vol_at_strike`` returns, for many points at once.

    Solved by bracketed root-finding (Illinois false position) on σ; the bracket
    ``[min, max]`` of the smile over the clipped delta range always holds a root.
    Reads the interpolator's tenor splines and delta clip read-only (engine code is
    not changed from V2). Any other surface falls back to its scalar method."""
    K_arr, F_arr = np.broadcast_arrays(np.asarray(K, dtype=float), np.asarray(F, dtype=float))
    T = horizon_days / 365.0
    tenors = getattr(surface, "_tenors", None)
    if tenors is None:
        one = np.vectorize(lambda k, f: surface.vol_at_strike(float(k), float(f), horizon_days))
        return np.asarray(one(K_arr, F_arr), dtype=float)
    if T <= 0 or K_arr.size == 0:
        return np.full(K_arr.shape, surface.atm_vol(horizon_days))
    lo_d, hi_d = surface._delta_lo, surface._delta_hi

    def smile(cd):                       # total-variance interpolation across tenors, as the engine does
        if T <= tenors[0].T:
            return np.asarray(tenors[0].at(cd), dtype=float)
        if T >= tenors[-1].T:
            return np.asarray(tenors[-1].at(cd), dtype=float)
        for a, b in zip(tenors[:-1], tenors[1:]):
            if a.T <= T <= b.T:
                v0 = np.asarray(a.at(cd), dtype=float) ** 2 * a.T
                v1 = np.asarray(b.at(cd), dtype=float) ** 2 * b.T
                w = (T - a.T) / (b.T - a.T)
                return np.sqrt(np.maximum((v0 + w * (v1 - v0)) / T, 0.0))
        return np.asarray(tenors[-1].at(cd), dtype=float)

    log_fk = np.log(F_arr / K_arr)
    sqrt_t = math.sqrt(T)

    def resid(sig):
        d1 = (log_fk + 0.5 * sig * sig * T) / (sig * sqrt_t)
        return sig - smile(np.clip(ndtr(d1), lo_d, hi_d))

    probe = smile(np.linspace(lo_d, hi_d, 81))
    lo = np.full(K_arr.shape, max(float(probe.min()) - 1e-6, 1e-4))
    hi = np.full(K_arr.shape, float(probe.max()) + 1e-6)
    f_lo, f_hi = resid(lo), resid(hi)
    side = np.zeros(K_arr.shape)
    x = lo
    for _ in range(max_iter):
        x = (lo * f_hi - hi * f_lo) / (f_hi - f_lo)
        fx = resid(x)
        if np.max(np.abs(fx)) < tol:
            break
        left = np.sign(fx) == np.sign(f_lo)
        # Illinois: halve the stale end's residual when the same side is kept twice.
        hi_new, lo_new = np.where(left, hi, x), np.where(left, x, lo)
        f_hi = np.where(left, np.where(side == -1, f_hi / 2, f_hi), fx)
        f_lo = np.where(left, fx, np.where(side == 1, f_lo / 2, f_lo))
        side = np.where(left, -1, 1)
        lo, hi = lo_new, hi_new
    return x


_SMILE_TABLE_POINTS = 384  # exact smile evaluations per (strike, date) before interpolating


def _skew_spreads(surface, strikes, F, tau: float) -> dict[float, np.ndarray]:
    """Sticky-delta skew spread ``σ(K; F) − σ_ATM`` for each strike at the remaining
    horizon — array form of ``vol_surface.smile_skew_spread``, every strike solved
    in one call.

    One deliberate difference: the horizon is the exact remaining time
    (``tau·365`` days, floored at 1 day), not rounded to whole days. Rounding makes
    the smile step from one business day to the next, which shows up as spurious
    day-to-day P&L; the two agree wherever ``tau·365`` is a whole number.

    At a fixed strike and horizon the spread is a smooth function of the forward,
    so for large arrays it is evaluated exactly on ``_SMILE_TABLE_POINTS``
    log-spaced forwards spanning the array and linearly interpolated in log F —
    the grid needs tens of thousands of strike vols per structure."""
    h_days = max(tau * 365.0, 1.0)
    atm = surface.atm_vol(h_days)
    F = np.asarray(F, dtype=float)
    Ks = np.asarray(sorted(set(strikes)), dtype=float)

    def exact(f):                                   # (n_strikes, *f.shape)
        return strike_vols(surface, Ks.reshape((-1,) + (1,) * f.ndim), f[None, ...], h_days)

    lo, hi = math.log(F.min()), math.log(F.max())
    if F.size <= _SMILE_TABLE_POINTS or hi - lo < 1e-12:
        vols = exact(F)
        return {float(k): vols[i] - atm for i, k in enumerate(Ks)}
    grid = np.linspace(lo, hi, _SMILE_TABLE_POINTS)
    table = exact(np.exp(grid))
    logF = np.log(F)
    return {float(k): np.interp(logF, grid, table[i]) - atm for i, k in enumerate(Ks)}


def package_value_base(pkg: Package, S, tau: float, vol: float, r_d: float, r_f: float,
                       surface: object | None = None) -> np.ndarray:
    """Base-ccy MtM per unit notional at spot(s) ``S`` with ``tau`` years left —
    ``_value_variant(...) / S`` over an array of spots."""
    S = np.asarray(S, dtype=float)
    tau = max(float(tau), 0.0)
    raw = np.zeros_like(S)
    if pkg.legs:
        if surface is not None and tau > 0:
            spreads = _skew_spreads(surface, [k for _, k, _ in pkg.legs], S * math.exp((r_d - r_f) * tau), tau)
        for call, k, qty in pkg.legs:
            sig = np.maximum(vol + spreads[k], 0.01) if surface is not None and tau > 0 else vol
            raw = raw + qty * _vanilla(S, k, tau, sig, r_d, r_f, call)
    if pkg.digital and pkg.digital_pays_quote:
        k, c = pkg.digital                       # quote-ccy cash-or-nothing paying k
        raw = raw + k * _digital(S, k, tau, vol, r_d, r_f, c)
    elif pkg.digital:
        k, c = pkg.digital                       # base-ccy cash-or-nothing = asset-or-nothing identity
        if c:
            raw = raw + _vanilla(S, k, tau, vol, r_d, r_f, True) + k * _digital(S, k, tau, vol, r_d, r_f, True)
        else:
            raw = raw + k * _digital(S, k, tau, vol, r_d, r_f, False) - _vanilla(S, k, tau, vol, r_d, r_f, False)
    if pkg.erko:
        k, h, c = pkg.erko                       # expiry-only knock-out, flat vol
        if (c and h <= k) or (not c and h >= k):
            pass
        elif tau <= 0:
            alive = (S < h) if c else (S > h)
            raw = raw + np.where(alive, np.maximum(S - k, 0.0) if c else np.maximum(k - S, 0.0), 0.0)
        else:
            strip = abs(h - k) * _digital(S, h, tau, vol, r_d, r_f, c)
            raw = raw + np.maximum(
                _vanilla(S, k, tau, vol, r_d, r_f, c) - _vanilla(S, h, tau, vol, r_d, r_f, c) - strip, 0.0)
    return raw / S


# ---------------------------------------------------------------------------
# Quadrature grid
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GridSpec:
    """Resolution knobs. ``refined(2)`` doubles every one — the convergence test
    requires the answer to move < 1% when it does."""
    date_nodes: int = 20          # business days evaluated (all days if the trade is shorter)
    tail_days: int = 5            # final business days always evaluated one by one
    gl_points: int = 4            # Gauss–Legendre points per interval
    spot_intervals: int = 8       # base intervals across ±z_max for spot at a date (width 1.5)
    move_intervals: int = 8       # base intervals across ±z_max for the day's move (width 1.5)
    z_max: float = 6.0            # truncation in standard-normal units
    feature_offsets: tuple[float, ...] = (1.0, 3.0)  # extra splits around strikes, in local-width units
    feature_width_cutoff: float = 2.0  # add strike splits once a strike's feature is narrower than this (z units)

    def refined(self, factor: int = 2) -> "GridSpec":
        offs = tuple(sorted({*self.feature_offsets, *(o / factor for o in self.feature_offsets),
                             *(o * factor for o in self.feature_offsets)}))
        return replace(
            self,
            date_nodes=self.date_nodes * factor,
            gl_points=self.gl_points * factor,
            spot_intervals=self.spot_intervals * factor,
            move_intervals=self.move_intervals * factor,
            feature_offsets=offs,
        )


@dataclass(frozen=True)
class DailyPnlVol:
    """Daily P&L vol per unit of base-ccy notional (multiply by the structure
    notional for currency). ``profile`` = (business days to expiry at the start
    of the day, daily vol that day) at each evaluated day."""
    daily_vol_pct: float
    peak_daily_vol_pct: float
    mean_daily_pnl_pct: float
    n_business_days: int
    profile: tuple[tuple[int, float], ...]


def business_days(T: float) -> int:
    """Business days in a trade of ``T`` years (Act/365 calendar, 5/7 of days)."""
    return max(1, round(T * 365.0 * 5.0 / 7.0))


def _date_nodes(n_days: int, n_nodes: int, tail_days: int) -> tuple[np.ndarray, np.ndarray]:
    """Day indices to evaluate and the weight (in days) each carries.

    The last ``tail_days`` business days are evaluated one by one (a digital's or a
    spread's daily vol spikes there). The rest are spaced closer together at both
    ends (Chebyshev spacing): daily vol also bends sharply in the first weeks, as
    spot's spread around today's level opens up — an out-of-the-money option's
    daily vol can rise 60% in its first three weeks. Days in between are covered by
    linear interpolation of each day's moments, so the weights sum to ``n_days``."""
    if n_days <= n_nodes:
        return np.arange(n_days), np.ones(n_days)
    tail = min(tail_days, n_nodes - 2)
    last_spaced = n_days - 1 - tail
    u = np.linspace(0.0, 1.0, n_nodes - tail)
    spaced = np.round((1.0 - np.cos(np.pi * u)) / 2.0 * last_spaced).astype(int)
    days = np.unique(np.concatenate((spaced, np.arange(last_spaced, n_days))))
    weights = np.zeros(len(days))
    for j in range(len(days) - 1):
        a, b = days[j], days[j + 1]
        d = np.arange(a, b)                       # days a..b-1 (day b is counted by the next span)
        frac = (d - a) / (b - a)
        weights[j] += np.sum(1.0 - frac)
        weights[j + 1] += np.sum(frac)
    weights[-1] += 1.0                            # the final day itself
    return days, weights


def _gl(n: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.legendre.leggauss(n)
    return x, w


def _composite(breaks: np.ndarray, gl_x: np.ndarray, gl_w: np.ndarray):
    """Composite Gauss–Legendre for ``E[f(Z)]``, ``Z ~ N(0,1)``: nodes/weights
    (× the normal density) over sorted breakpoints along the last axis, row-wise
    for 2-D ``breaks``. Accurate to ~1e-5 on smooth integrands when intervals are
    ≤ 1.5 wide with 4 points; wider intervals mis-integrate the bell curve itself
    (~2% at width 3 with 3 points), hence the base-interval defaults in GridSpec.
    Weights are renormalised to sum to 1 (the ±z_max truncation is ~1e-9)."""
    a, b = breaks[..., :-1], breaks[..., 1:]
    half = (b - a) / 2.0
    mid = (a + b) / 2.0
    z = mid[..., :, None] + half[..., :, None] * gl_x
    w = half[..., :, None] * gl_w * np.exp(-0.5 * z * z)
    shape = z.shape[:-2] + (-1,)
    z, w = z.reshape(shape), w.reshape(shape)
    return z, w / w.sum(axis=-1, keepdims=True)


def _breaks(z_feat: np.ndarray, width: np.ndarray | float, spec: GridSpec, n_base: int) -> np.ndarray:
    """Breakpoints = base grid on ±z_max ∪ each feature ∪ feature ± offsets·width,
    clipped and sorted. ``z_feat`` is (..., n_features); returns (..., n_breaks)."""
    z_feat = np.atleast_1d(z_feat)
    base = np.linspace(-spec.z_max, spec.z_max, n_base + 1)
    parts = [np.broadcast_to(base, z_feat.shape[:-1] + base.shape), z_feat]
    width = np.asarray(width)
    if np.all(width < spec.feature_width_cutoff):
        for o in spec.feature_offsets:
            parts += [z_feat - o * width[..., None] if width.ndim else z_feat - o * width,
                      z_feat + o * width[..., None] if width.ndim else z_feat + o * width]
    allb = np.concatenate(parts, axis=-1)
    return np.sort(np.clip(allb, -spec.z_max, spec.z_max), axis=-1)


def expected_daily_pnl_vol(
    family: str,
    variant,
    *,
    is_call: bool,
    spot: float,
    vol: float,
    T: float,
    r_d: float,
    r_f: float,
    surface: object | None = None,
    n_business_days: int | None = None,
    mean_at_expiry: float | None = None,
    spec: GridSpec = GridSpec(),
) -> DailyPnlVol | None:
    """Expected daily MtM P&L vol of one engine ``PricedVariant`` held to expiry,
    per unit notional. ``None`` for a structure the grid does not cover.

    Spot diffuses at ``vol`` (ATM implied to expiry) around the market forward,
    or around ``mean_at_expiry`` if given (e.g. the PM's path to target)."""
    pkg = package_for(family, variant, is_call)
    if pkg is None or not pkg.features:
        return None
    return package_daily_pnl_vol(pkg, spot=spot, vol=vol, T=T, r_d=r_d, r_f=r_f, surface=surface,
                                 n_business_days=n_business_days, mean_at_expiry=mean_at_expiry, spec=spec)


def package_daily_pnl_vol(
    pkg: Package,
    *,
    spot: float,
    vol: float,
    T: float,
    r_d: float,
    r_f: float,
    surface: object | None = None,
    n_business_days: int | None = None,
    mean_at_expiry: float | None = None,
    spec: GridSpec = GridSpec(),
    pnl_basis: str = "base",
) -> DailyPnlVol:
    """``expected_daily_pnl_vol`` for a package already built (``package_for``).

    ``pnl_basis="quote"`` measures the day's P&L in the quote currency (the mark kept in quote,
    expressed at today's spot, analytics/pnl_currency.py) instead of converting each mark at its own spot."""
    N = n_business_days or business_days(T)
    dt = T / N
    mu = (r_d - r_f) if mean_at_expiry is None else math.log(mean_at_expiry / spot) / T
    sig = float(vol)
    ln_feat = np.log(np.asarray(pkg.features))
    gl_x, gl_w = _gl(spec.gl_points)

    quote = pnl_basis == "quote"

    def value(S, tau):
        v = package_value_base(pkg, S, tau, sig, r_d, r_f, surface)
        return v * (np.asarray(S, dtype=float) / spot) if quote else v

    days, counts = _date_nodes(N, spec.date_nodes, spec.tail_days)
    e1s, e2s, profile = [], [], []
    for k, w_day in zip(days, counts):
        t = k * dt
        tau0 = T - t
        tau1 = max(T - (k + 1) * dt, 0.0) if k < N - 1 else 0.0

        # Spot at the start of the day.
        if k == 0:
            S0 = np.array([spot])
            wS = np.array([1.0])
        else:
            s_t = sig * math.sqrt(t)
            m_t = math.log(spot) + (mu - 0.5 * sig * sig) * t
            width = math.sqrt(tau0 / t)              # a strike feature's width, in z units
            zb = _breaks((ln_feat - m_t) / s_t, width, spec, spec.spot_intervals)
            zS, wS = _composite(zb, gl_x, gl_w)
            S0 = np.exp(m_t + s_t * zS)

        # The day's move, per starting spot.
        s_d = sig * math.sqrt(dt)
        m_d = np.log(S0) + (mu - 0.5 * sig * sig) * dt
        z_feat = (ln_feat[None, :] - m_d[:, None]) / s_d
        mwidth = math.sqrt(tau1 / dt)
        zb = _breaks(z_feat, mwidth, spec, spec.move_intervals)
        zM, wM = _composite(zb, gl_x, gl_w)
        S1 = np.exp(m_d[:, None] + s_d * zM)

        dV = value(S1, tau1) - value(S0, tau0)[:, None]
        e1 = float(wS @ (wM * dV).sum(axis=1))
        e2 = float(wS @ (wM * dV * dV).sum(axis=1))
        e1s.append(e1 * w_day)
        e2s.append(e2 * w_day)
        profile.append((int(N - k), math.sqrt(max(e2 - e1 * e1, 0.0))))

    mean = sum(e1s) / N
    var = sum(e2s) / N - mean * mean
    return DailyPnlVol(
        daily_vol_pct=math.sqrt(max(var, 0.0)),
        peak_daily_vol_pct=max(v for _, v in profile),
        mean_daily_pnl_pct=mean,
        n_business_days=N,
        profile=tuple(profile),
    )
