"""StructureSpec (family + slots, or grammar) → the engine's validated StructureRequest.

The grammar form goes through the agent's parser (``agentic/structure_request.py``,
imported read-only); the typed form goes through ``pack_steps.build_request``,
which applies the same family, leg-count and leg-kind rules. The 1x2x1
butterfly is typed-form only (the agent's grammar does not list it).
"""

from __future__ import annotations

from dataclasses import dataclass

from agentic.family_registry import FAMILIES, POLICY_DISABLED
from agentic.structure_request import (
    ClarificationNeeded,
    LegRef,
    StructureRequest,
    StructureRequestError,
    parse_structure_request,
)

from v2.engine.pack_steps import BUTTERFLY, build_request

from v2.contracts.structures import StructureSpec

# Slot order per family = the engine's leg order.
FAMILY_SLOTS: dict[str, tuple[str, ...]] = {
    "vanilla": ("strike",),
    "1x1_spread": ("long", "short"),
    "1x1.5_spread": ("long", "short"),
    "1x2_spread": ("long", "short"),
    "1x2x1_spread": ("long", "short"),
    "ratio_spread": ("long", "short"),
    "seagull": ("long", "short", "wing"),
    "european_rko": ("strike", "barrier"),
    "european_digital": ("strike",),
}


# Public family ids = the engine's, except the ERKO: the client sees and sends "erko" (founder 2026-12-09:
# always ERKO, never RKO). The engine id is still accepted on input, so older requests keep working.
_PUBLIC_IDS = {"european_rko": "erko"}
_ENGINE_IDS = {v: k for k, v in _PUBLIC_IDS.items()}


def public_family(family: str) -> str:
    """The family id the client sees (european_rko → erko)."""
    return _PUBLIC_IDS.get(family, family)


def engine_family(family: str | None) -> str | None:
    """The engine id for a client family id (erko → european_rko); anything else unchanged."""
    return _ENGINE_IDS.get(family, family) if family else family


def supported_families() -> tuple[str, ...]:
    """Families the typed form accepts (public ids): in the slot table and enabled in the engine registry."""
    return tuple(public_family(f) for f in FAMILY_SLOTS
                 if f == BUTTERFLY or (f in FAMILIES and FAMILIES[f].policy != POLICY_DISABLED))


_NOT_ERKO = ("MacroTool prices the ERKO, whose barrier is checked only at expiry: send family 'erko' or "
             "grammar like 'erko 1.20 / 1.30' (strike / barrier). A knock-out that watches the barrier "
             "through the life of the trade is not offered.")


class StructureNotSupported(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class ReadStructure:
    request: StructureRequest
    slot_roles: tuple[str, ...]      # role per leg, in leg order
    read_as: tuple[str, ...]         # how each input was read, per leg


def _leg_ref(anchor) -> LegRef:
    kind = anchor.kind
    if kind == "strike":
        return LegRef("strike", anchor.level)
    if kind == "delta":
        return LegRef("delta", anchor.delta / 100.0)
    if kind == "atmf":
        return LegRef("atmf")
    if kind == "sigma":
        return LegRef("sigma", anchor.multiple)
    if kind == "target":
        return LegRef("target")
    if kind == "premium":
        return LegRef("premium", anchor.pct / 100.0)
    raise StructureNotSupported("UNSUPPORTED_STRUCTURE", f"unknown anchor kind '{kind}'")


def _describe(leg: LegRef) -> str:
    if leg.kind == "strike":
        return f"{leg.value:g} read as a strike"
    if leg.kind == "delta":
        return f"{leg.value * 100:g}Δ read as a delta"
    if leg.kind == "atmf":
        return "at the money forward"
    if leg.kind == "sigma":
        return f"{leg.value:+g}σ√T from the forward"
    if leg.kind == "target":
        return "at the target"
    if leg.kind == "premium":
        return f"strike solved for a {leg.value * 100:g}% premium"
    return leg.kind


def read_structure(spec: StructureSpec) -> ReadStructure:
    """Validate a spec against the engine and return the engine request plus its reading."""
    try:
        if spec.grammar is not None:
            parsed = parse_structure_request(spec.grammar)
            if isinstance(parsed, ClarificationNeeded):
                raise StructureNotSupported("STRUCTURE_AMBIGUOUS", parsed.question)
            request = parsed
        else:
            family = engine_family(spec.family)
            if family not in FAMILY_SLOTS:
                if family and "rko" in family.lower():
                    raise StructureNotSupported("UNSUPPORTED_STRUCTURE", _NOT_ERKO)
                raise StructureNotSupported(
                    "UNSUPPORTED_STRUCTURE",
                    f"'{spec.family}' is not a supported family. Supported: {', '.join(supported_families())}.",
                )
            roles = FAMILY_SLOTS[family]
            given = {s.role: s.anchor for s in spec.slots}
            if set(given) != set(roles):
                raise StructureNotSupported(
                    "UNSUPPORTED_STRUCTURE",
                    f"'{public_family(family)}' takes slots {', '.join(roles)}; got {', '.join(sorted(given)) or 'none'}.",
                )
            legs = [_leg_ref(given[r]) for r in roles]
            request = build_request(family, legs, short_ratio=spec.short_ratio)
    except StructureRequestError as e:
        if "rko" in str(e.detail).lower() and "erko" not in str(e.detail).lower() and "european" not in str(e.detail).lower():
            raise StructureNotSupported("UNSUPPORTED_STRUCTURE", _NOT_ERKO) from e
        detail = str(e.detail)
        for engine_id, public_id in _PUBLIC_IDS.items():
            detail = detail.replace(engine_id, public_id)
        raise StructureNotSupported("UNSUPPORTED_STRUCTURE", detail) from e

    roles = FAMILY_SLOTS.get(request.family, tuple(f"leg{i + 1}" for i in range(len(request.legs))))
    return ReadStructure(request, roles, tuple(_describe(leg) for leg in request.legs))
