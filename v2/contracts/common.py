"""Shared building blocks for every V2 request and result."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

# How far a call got. "needs_input" = a blocking question is open; the host must
# ask it before dependent analysis can run. "partial" = some work done, some not
# (budget hit, one candidate failed); notices say which.
CompletionStatus = Literal["complete", "partial", "needs_input", "unsupported", "failed"]

# Where a value in the context came from. Every assumption the service relies on
# is labelled with one of these, so the host can tell the PM what was assumed.
Source = Literal["pm_confirmed", "pm_stated_in_brief", "inferred", "default"]


class Frozen(BaseModel):
    """Immutable, strict base: unknown fields are an error, not silently dropped."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class Money(Frozen):
    amount: float
    currency: str = Field(pattern=r"^[A-Z]{3}$", description="ISO code, e.g. USD. Never 'base ccy'.")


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
    """Pointer to an analysis context.

    ``expected_version`` lets the caller say which version it believes is current.
    If the service holds a newer version, it reports a mismatch rather than
    silently analysing a context the host has not seen.
    """

    context_id: str
    expected_version: int | None = Field(default=None, ge=1)


class ResultEnvelope(Frozen):
    """Fields every result carries (plan §5)."""

    request_id: str
    context_id: str | None
    context_version: int | None = Field(ge=1)
    status: CompletionStatus
    versions: Versions
    assumptions: tuple[Assumption, ...] = ()
    notices: tuple[Notice, ...] = ()
