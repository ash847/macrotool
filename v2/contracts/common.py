"""Shared building blocks for every V2 request and result."""

from __future__ import annotations

import re
from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# How far a call got. "needs_input" = a blocking question is open; the host must
# ask it before dependent analysis can run. "partial" = some work done, some not
# (budget hit, one candidate failed); notices say which.
CompletionStatus = Literal["complete", "partial", "needs_input", "unsupported", "failed"]

# Where a value in the context came from. Every assumption the service relies on
# is labelled with one of these, so the host can tell the PM what was assumed.
# client_profile = the client's answer to the same question in an earlier analysis (remembered per client).
Source = Literal["pm_confirmed", "pm_stated_in_brief", "host_inline", "inferred", "default", "client_profile"]


class Frozen(BaseModel):
    """Immutable, strict base: unknown fields are an error, not silently dropped."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Money(Frozen):
    amount: float
    currency: str = Field(pattern=r"^[A-Z]{3}$", description="ISO code, e.g. USD. Never 'base ccy'.")


class ModelUse(Frozen):
    """One model used to produce a result (plan §6: every run records the exact model ID)."""

    role: Literal["elicitation", "assessment", "interpretation"]
    model_id: str
    calls: int = Field(ge=0)


class Versions(Frozen):
    """Everything needed to reproduce a result exactly."""

    service: str
    contracts: str
    engine: str
    engine_config: str = Field(description="Hash or tag of the pinned JSON config the engine ran with.")
    snapshot_id: str
    private_layer: str | None = Field(
        default=None, description="Version of the private elicitation/assessment release, when used."
    )
    models: tuple[ModelUse, ...] = Field(default=(), description="Private-layer models used. Empty = none.")


class Notice(Frozen):
    """A warning, limitation or error the host should be able to relay."""

    code: str = Field(description="Stable machine code, e.g. STALE_SNAPSHOT, KELLY_NO_DISTRIBUTION.")
    message: str
    severity: Literal["info", "warning", "error"] = "warning"
    refers_to: tuple[str, ...] = Field(default=(), description="Evidence or question IDs this concerns.")


class Assumption(Frozen):
    """A value the analysis relies on, with where it came from."""

    field: str = Field(description="Context field path, e.g. 'risk.sizing_method'.")
    statement: str = Field(description="Plain-English statement the host can relay.")
    source: Source


class ContextRef(Frozen):
    """Pointer to one version of an analysis context.

    ``version`` is required: the caller always says which version it means. If the
    service holds a newer version the caller has not seen, it reports a
    ``ContextMismatch`` instead of silently analysing something else. This also
    makes parallel tool calls from the host safe: each names its version.
    """

    context_id: str = Field(description="As returned by prepare_analysis (its context_id).")
    version: int = Field(ge=1, description="As returned by prepare_analysis (its context_version). The field here is "
                                           "'version'.")


class ContextMismatch(Frozen):
    """The context the host restated disagrees with the context the service holds.

    Returned instead of a result. The host resolves it (founder, 2026-12-04): a value the PM stated is a
    change sent to prepare_analysis; otherwise the held value wins; it asks the PM only when it can't tell.
    """

    field: str = Field(description="Context field path, e.g. 'view.expiry'.")
    held: str = Field(description="Value in the referenced context version, as plain text.")
    restated: str = Field(description="Value the host restated, as plain text.")


# A figure reference inside free text: {fig:0}, {fig:1}, … resolved by the service
# from FigureRef entries, so no number in a statement is authored by a model.
_PLACEHOLDER = re.compile(r"\{fig:(\d+)\}")
# Numbers a model must not write itself: decimals, percentages, and plain numbers of
# 3+ digits (levels, notionals). Short integers like the "2" in "1x2" stay legal.
_BARE_FIGURE = re.compile(r"\d+\.\d+|\d+\s*%|\b\d{3,}\b")


class FigureRef(Frozen):
    """Points at one numeric field of one piece of evidence, e.g. ('ev-12', 'breakevens[0]')."""

    evidence_id: str
    field: str = Field(description="Field path inside the evidence record.")


def check_figure_text(text: str, figures: tuple[FigureRef, ...]) -> None:
    """Raise if ``text`` writes a figure itself, or its placeholders and figures disagree."""
    stripped = _PLACEHOLDER.sub("", text)
    if _BARE_FIGURE.search(stripped):
        raise ValueError("statements cite figures as {fig:n} placeholders, never as written numbers")
    used = {int(i) for i in _PLACEHOLDER.findall(text)}
    if used != set(range(len(figures))):
        raise ValueError("every {fig:n} placeholder needs exactly one FigureRef, and vice versa")


class TradeDates(Frozen):
    """The two dates every result is read against. They are different dates; never use one for the other."""

    today: date = Field(description=(
        "Today, the trade date. Tenors ('6m') and the option's time to expiry count from here. Read the PM's "
        "'by March', 'year-end', 'next month' against this date."))
    market_data_date: date = Field(description=(
        "The date the market data is from. MacroTool uses it as today's market; it is not the clock. Say it "
        "when quoting prices from illustrative data."))


class ResultEnvelope(Frozen):
    """Fields every result carries (plan §5)."""

    request_id: str
    context_id: str | None
    context_version: int | None = Field(ge=1)
    status: CompletionStatus
    versions: Versions
    dates: TradeDates | None = Field(default=None, description="Today and the market data date.")
    assumptions: tuple[Assumption, ...] = ()
    notices: tuple[Notice, ...] = ()
    mismatches: tuple[ContextMismatch, ...] = Field(
        default=(), description="Non-empty = nothing was analysed; ask the PM which value is right."
    )

    @field_validator("mismatches")
    @classmethod
    def _mismatch_has_fields(cls, v):
        if len({m.field for m in v}) != len(v):
            raise ValueError("one mismatch per field")
        return v
