"""Which currency a trade's P&L is counted in, and how figures move between the pair's two currencies.

Every engine figure is a fraction of the structure's BASE notional (ccy1). What changes with the P&L
currency is only the *unit of account* of the cash flows behind those fractions:

* ``"base"`` (the default for every FX pair): a quote-ccy cash flow ``V`` (per unit base notional) that
  happens when spot is ``L`` is counted as ``V / L`` — converted at the rate prevailing when it is paid.
  The premium is paid today, so it converts at spot; an expiry payoff converts at the expiry level.
* ``"quote"`` (e.g. USD for BTCUSD): the same flow is counted as ``V / S0``, i.e. in quote currency,
  expressed in base units at inception spot so every ``*_pct`` stays "% of base notional" and every
  ``*_ccy`` (= pct × base notional) is the quote amount divided by ``S0``. Multiply by ``S0`` for the
  quote amount.

So the premium (paid at spot) is the same fraction in both bases; a payoff or mark-to-market at level
``L`` differs by the factor ``L / S0``. Ranking, sizing and Kelly all read these fractions, so setting
the basis is enough to rank and size in the quote currency.

Notionals convert at the STRIKE, not at spot: a base notional ``N`` struck at ``K`` is a quote notional
``N·K`` (EUR 10m at 1.15 = USD 11.5m). Premium as a % of quote notional is therefore
``premium(quote) / (N·K)`` = ``pct_base · S0 / K``.

The per-pair choice lives in ``knowledge/facts/{pair}.json`` as ``"pnl_currency"`` (absent → base).
"""

from __future__ import annotations

from typing import Literal

PnlBasis = Literal["base", "quote"]
BASIS_VALUES = ("base", "quote")


def pnl_basis_for_pair(pair: str) -> PnlBasis:
    """``"quote"`` when the pair's facts set ``pnl_currency`` to its quote currency, else ``"base"``."""
    from knowledge_engine.loader import load_convention_facts

    try:
        facts = load_convention_facts(pair)
    except Exception:  # noqa: BLE001 - a pair with no facts file keeps the engine default
        return "base"
    ccy = facts.get("pnl_currency")
    if ccy is None or ccy == pair[:3]:
        return "base"
    if ccy == pair[3:6]:
        return "quote"
    raise ValueError(f"{pair}: pnl_currency must be {pair[:3]} or {pair[3:6]}, not {ccy}")


def basis_of(currency: str, pair: str) -> PnlBasis:
    """The basis that counts P&L in ``currency`` (one of the pair's two)."""
    if currency == pair[:3]:
        return "base"
    if currency == pair[3:6]:
        return "quote"
    raise ValueError(f"{currency} is not a currency of {pair}")


def level_factor(level: float, spot: float, from_basis: str, to_basis: str) -> float:
    """Factor that turns a fraction for a cash flow at spot ``level`` from one basis into the other."""
    if from_basis == to_basis:
        return 1.0
    if level <= 0 or spot <= 0:
        raise ValueError("levels must be positive")
    return level / spot if to_basis == "quote" else spot / level


def convert_value(value_pct: float, level: float, spot: float, from_basis: str, to_basis: str) -> float:
    """A value (payoff or mark, premium excluded) at spot ``level``, from one basis to the other."""
    return value_pct * level_factor(level, spot, from_basis, to_basis)


def convert_pnl(pnl_pct: float, premium_pct: float, level: float, spot: float,
                from_basis: str, to_basis: str) -> float:
    """A P&L (value at ``level`` minus the premium paid at spot) from one basis to the other.

    Only the value part moves with the level; the premium is an inception cash flow, so it is the
    same fraction in both bases."""
    return convert_value(pnl_pct + premium_pct, level, spot, from_basis, to_basis) - premium_pct


def unit_amount(pct: float, spot: float, basis: str) -> float:
    """Per unit of base notional, the amount in the basis currency: base units, or quote units (× S0)."""
    return pct * spot if basis == "quote" else pct


def notional_unit(strike: float, basis: str) -> float:
    """Per unit of base notional, the notional in the basis currency: 1 in base, the strike in quote."""
    return strike if basis == "quote" else 1.0
