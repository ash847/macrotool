"""Typed service contracts for MacroTool V2.

These models are the boundary between the host-facing adapter (MCP) and the
application service. They hold no financial logic. The MCP adapter derives its
tool input schemas from the request models here, so the direct-call and MCP
paths cannot drift apart.

Modules:
    common       envelopes, versions, notices, assumptions, money
    context      the versioned analysis context
    elicitation  questions (internal vs host-visible) and answers
    structures   explicitly specified structures and their priced evidence
    tools        request / result models for the four tools
"""

from v2.contracts.common import (  # noqa: F401
    Assumption,
    CompletionStatus,
    ContextRef,
    Money,
    Notice,
    ResultEnvelope,
    Versions,
)
from v2.contracts.context import AnalysisContext  # noqa: F401
from v2.contracts.elicitation import Answer, HostQuestion, Question  # noqa: F401
from v2.contracts.structures import LegSpec, StructureEvidence, StructureSpec  # noqa: F401
from v2.contracts.tools import (  # noqa: F401
    AssessTradeRequest,
    AssessTradeResult,
    CompareStructuresRequest,
    CompareStructuresResult,
    PrepareAnalysisRequest,
    PrepareAnalysisResult,
    PriceStructureRequest,
    PriceStructureResult,
)
