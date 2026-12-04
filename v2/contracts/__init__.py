"""Typed service contracts for MacroTool V2.

These models are the boundary between the host-facing adapter (MCP) and the
application service. They hold no financial logic. The MCP adapter derives its
tool input schemas from the request models here, so the direct-call and MCP
paths cannot drift apart.

Modules:
    common       envelopes, versions, notices, assumptions, money, figure refs
    context      analysis inputs, partial updates and the versioned context
    elicitation  questions (internal vs host-visible), answers, private state
    structures   family + slot specs and the evidence the engine returns
    tools        request / result models for the four tools
"""

from v2.contracts.common import (  # noqa: F401
    Assumption,
    CompletionStatus,
    ContextMismatch,
    ContextRef,
    FigureRef,
    Money,
    Notice,
    ResultEnvelope,
    Versions,
)
from v2.contracts.context import (  # noqa: F401
    AnalysisContext,
    AnalysisInputs,
    ObjectivesUpdate,
    RiskUpdate,
    ViewRestatement,
    ViewUpdate,
)
from v2.contracts.elicitation import Answer, ElicitationState, HostQuestion, Question  # noqa: F401
from v2.contracts.structures import (  # noqa: F401
    MarketEvidence,
    ResolvedView,
    SlotSpec,
    StructureEvidence,
    StructureSpec,
)
from v2.contracts.tools import (  # noqa: F401
    AssessTradeRequest,
    AssessTradeResult,
    CompareStructuresRequest,
    CompareStructuresResult,
    ScenarioLens,
    PrepareAnalysisRequest,
    PrepareAnalysisResult,
    PriceStructureRequest,
    PriceStructureResult,
)
