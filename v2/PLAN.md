# MacroTool V2 — Plan

MacroTool V2 will be a licensed derivatives intelligence service accessed through a PM's existing AI assistant.

It combines reliable financial calculations, private specialist judgment and purposeful elicitation. The host assistant conducts the conversation. MacroTool identifies the specialist questions worth asking, supplies analytical evidence and assesses economic trade-offs.

The MVP must establish whether this composition improves on both the existing MacroTool agent and a public model used without MacroTool's private layer — and keep checking that it still does as public models improve.

> **Living documents.** Execution status, how to run, and what's next: `v2/docs/STATUS.md`. Decisions: `v2/docs/03_stage1_decisions.md`. What the build needs from the founder: `v2/docs/required_inputs.md`. This plan is updated when a decision changes it; changes are marked *(updated YYYY-MM-DD)*.

---

## 0. Starting point (decided)

| Item | Decision |
|---|---|
| Authoritative branch | `agentic-workflow` (worktree `/Users/ash/Documents/Coding work/agentic-workflow`), at `544a5b7` when this plan was written. It is the newest agent. |
| Not on this branch | Two `main` commits — the admin top-15 ranking table and per-variant scoring grids in Trade View (`41ef066`, `1be16cc`). Trade View UI only; not needed for V2. Merge `main` in before V2 work starts if the branches will be reunited later. |
| Location | `v2/` directory in the existing private repo (`ash847/macrotool`). No new repo yet. |
| First host | Claude (Claude desktop / claude.ai via an MCP connector). |
| Baseline agent model | Current Sonnet (`claude-sonnet-5-5`, the default in `agentic/agent_llm.py` and `conversation/client.py`). **Not frozen** — it tracks the current Sonnet. Every evaluation run records the exact model ID used. Note: the `ANTHROPIC_MODEL` secret overrides the default if set. |
| Engine config for V2 | *(updated 2026-11-19, decision D8)* Read from Supabase `config_history` by V2 itself, **global weights only**, frozen per request into a versioned bundle recorded on every result and replayable (`v2/engine/config.py`). |
| Shared code | *(added 2026-11-19, founder rule)* V2 work **never modifies files the Streamlit app runs** (engine, `agentic/`, `interface/`, config, data). Everything lives under `v2/`; existing code is reused read-only. |

Housekeeping before Stage 1:

- `streamlistsecrets.txt` sits untracked in the main checkout's root and is not ignored. Move it out of the repo.
- About 16 worktrees exist. Retire the stale ones once the founder confirms which branches are dead.

---

## Architecture and code organisation

```text
PM ↔ Host assistant (Claude)
          │
          │ Public integration guidance + MCP tools
          ▼
MacroTool V2 application service
  Validated requests • explicit analysis context
  permissions • versioning • usage records
          │
          ├── Private elicitation
          │     Which questions matter before analysing?
          │
          ├── Analytical engine (facade over existing code)
          │     Pricing • scenarios • sizing • optional scoring
          │
          └── Private specialist assessment
                Principles • relevant cases • analytical evidence
          │
          ▼
Structured questions, results, assessments and limitations
          │
          ▼
Host assistant conducts the next conversational step
```

MCP is the delivery adapter. It must not own financial rules, private prompts or conversational state. The application service must also be callable directly by tests and other interfaces.

Keep V2 application code, contracts, integration adapters and evaluations together under `v2/`. Import existing numerical capabilities through a defined engine facade; do not duplicate them.

Dependencies flow from V2 into the reusable engine (`analytics/`, `pricing/`, `knowledge_engine/`, `data/`, `knowledge/`). V2 must not depend on the Streamlit UI (`interface/`), UI session state, `AgentFlow` or `conversation/`. The current application remains available as the comparison baseline.

Resolve existing numerical dependencies on UI or configuration infrastructure deliberately as they are encountered, and record each one. *(updated 2026-11-19)* They are resolved **from the V2 side**, never by editing shared code: V2 imports only the five pure calculation modules of `agentic/` (read-only), and pins config by filling the engine's own caches, so the engine's two lazy imports of the app's Supabase helpers never run in V2 (guarded by `v2/tests/test_import_boundary.py`).

A later repository split is appropriate when the engine is independently packaged or access and release requirements differ. Any customer-distributed connector must contain only approved integration material. Proprietary capabilities remain in the private backend.

### Rules that carry over from the current product

- **The LLM never supplies numbers.** This now applies to the private layer as well as the host. A private elicitation or assessment model may cite a number only by evidence ID, pointing at an engine result. It never computes, averages or restates a figure on its own.
- **Kelly distribution rule.** Kelly sizing is applied only against a distribution the PM stated for that trade (pair + expiry). Otherwise the trade is sized fixed-loss and the response says so.
- **Financial conventions** in `CLAUDE.md` (direction relative to base currency, spot-anchored scoring vs forward-anchored construction, premium basis, etc.) are preserved unchanged.

---

## 1. Structuring skill, elicitation and specialist judgment

**Purpose.** Supply the expertise that determines what matters, what to ask and how to interpret the economic evidence.

The current system prompt (`agentic/agent_flow.py`) combines principles, workflow rules, confidentiality requirements and presentation instructions. Classify this material (public / private / obsolete) before reusing it.

**MVP.** Create a thin public integration skill and a private specialist capability.

Public guidance explains scope, invocation, required conventions and how to interpret responses. Private capabilities own:

- Prioritising questions before naming structures.
- Identifying economic trade-offs and objections.
- Suggesting supported alternatives.
- Assessing when deterministic rankings miss an important consideration.

Elicitation distinguishes blocking clarification, decision-relevant questions and safe defaults. Return at most two or three priority questions per round, and fewer when enough is known.

Each question carries:

| Field | Purpose | Returned to host? |
|---|---|---|
| Question identifier | Connect the answer to the unresolved issue | Yes |
| Suggested wording | Give the host a concrete question to ask | Yes |
| Priority | Establish the order | Yes |
| Short reason | Explain why answering helps | Yes |
| Blocking status | State whether analysis can proceed | Yes |
| Internal decision consequence | Record what the answer could change | **No — server-side only** |

The host may adapt wording and pacing while preserving the question's meaning. Answers update the analysis context and trigger reassessment. MacroTool must recognise when further questioning adds little value.

Hard financial validation remains deterministic. The method for selecting valuable questions is an experiment: compare expert-authored rules, private model judgment and a hybrid.

Specialist assessments return economic objections, conditions favouring alternatives, unresolved assumptions and references to calculated evidence. They distinguish facts, assumptions and judgment.

Scoring remains optional evidence. An assessment may disagree with it when the reasoning and supporting evidence are explicit.

**Cost bound.** Each `prepare_analysis` and `assess_trade` call has an explicit budget for private model calls and engine calls. Exceeding it returns a partial result marked as such, not a silent truncation.

**Leakage through outputs (accepted risk, to be managed).** Questions, reasons and assessments returned to the host gradually reveal the method, even with server-side fields withheld. This is a design choice, not a defect: decide per field what is returned, keep the casebook and rules private, and review returned material for over-disclosure when the casebook grows.

**MVP acceptance.** MacroTool asks consequential questions before suggesting structures, avoids unnecessary interrogation and supports its numerical claims with engine evidence. It can critique a candidate independently of the standard pack's ranking. *(Deferred to the roadmap by the founder, 2026-12-03: the written critique, `assess_trade`, is switched off for the MVP; a PM's own structure is set against the alternatives by `compare_structures`.)*

**Medium-term target.** A versioned private elicitation and judgment service with measured quality, controlled knowledge releases and model-provider portability. Interpretable explanations without distributing the underlying expertise library.

---

## 2. Expert casebook

**Purpose.** Turn trading experience, corrections and red-pen feedback into reusable specialist knowledge.

**MVP.** Curate about 20–30 original or authorised cases covering:

- Questions that materially change the analysis.
- Misleading headline premiums and hidden economic costs.
- Path versus expiry differences.
- Carry, skew and target interpretation.
- Dealer structure critiques.
- Conditions under which a preferred structure changes.

Each case records the initial brief, consequential unknowns, useful questions, resulting assumptions, candidate comparisons, common failure and expert rationale.

Use simple tagged case selection initially. Keep service examples separate from evaluation holdouts. Record provenance and permitted usage.

**MVP acceptance.** Selected cases improve expert-reviewed elicitation or assessment compared with the same configuration without them. Holdout cases remain unavailable to the service. *(Moved past the MVP by the founder, 2026-12-09: the casebook and the critique that uses it come once the service works end to end and is hosted. See "MVP scope and delivery sequence".)*

**Medium-term target.** A maintained proprietary library with retrieval measurement, coverage tracking, controlled updates and separately permissioned customer material. Feedback becomes a proposed case only after review. Return relevant insights rather than unrestricted access to case files.

---

## 3. Analytical engine

**Purpose.** Provide reproducible financial evidence independently of the conversational workflow.

Reuse existing pricing, payoff, scenario, scoring and sizing capabilities. The current pack composes them in `agentic/standard_pack.py` (`build_pack`); Tier-2 pricing is in `agentic/price_structure.py`. The facade should call the engine modules these use, not `agentic/` itself, wherever that is practical.

**MVP.** Typed requests and results for:

- Pricing an explicitly specified supported structure.
- Comparing candidates under common scenarios.
- Generating supported candidates with exclusions explained.
- Applying a named scoring model when requested. *(updated 2026-11-19, D11: there is one scoring model and every comparison is ranked.)*
- Calculating sizing from explicit risk assumptions where supported (Kelly rule above applies).

Pricing and scenario comparison must work without creating a ranked standard pack. A host or specialist assessment may introduce a supported candidate that the existing selector omitted.

Preserve financial conventions and numerical methods. Expose unsupported requests, calculation failures and methodological fallbacks explicitly.

Treat model-based scenario scores separately from probabilities or forecasts.

**MVP acceptance.** Existing financial regressions remain satisfied. Identical inputs, config version and engine version reproduce identical numerical outputs. A PM-specified trade can be compared with supported alternatives without invoking the existing narrative agent.

**Medium-term target.** A separately versioned analytical package and service with documented product coverage, validation evidence, model limitations and reproducibility. Distinguish indicative analysis from valuations supported for more demanding use. Retain source and proprietary calibration privately while exposing enough methodology to interpret outputs responsibly.

---

## 4. Data and context

**Purpose.** Keep market information, PM intent and analytical assumptions coherent across tools and follow-ups.

`data/snapshot_loader.py` is the starting point for validated market inputs.

**MVP.** A versioned analysis context containing:

- Market snapshot identifier, timestamp, source and supported instruments.
- PM view, horizon, target or range, and expected path.
- Objectives, restrictions and risk assumptions.
- Confirmed answers, inferred interpretations and unresolved questions.
- Links to calculations and specialist assessments.

Reuse the lessons of `workspace/` (absolute target level + expiry date rather than horizon days; identity = pair + direction). Unlike `workspace/`, the clock is today, not the snapshot date (founder, 2026-12-09: see STATUS) where they fit.

Start with synthetic or expressly authorised snapshots. Clearly disclose illustrative or stale inputs.

Material ambiguities must be resolved before dependent calculations. Other missing information can use visible defaults or conditional analysis.

A changed assumption creates a new context version. Results identify which version they use.

**Context ownership with a host that drops IDs.** Hosts sometimes lose or paraphrase identifiers and restate answers in their own words. Tools accept either a `context_id` or an inline restatement of the key context (or both). When both are given and they disagree, MacroTool reports the mismatch and analyses nothing rather than silently trusting either. *(Founder, 2026-12-04: the host resolves it without asking — a value the PM stated in the conversation is a change, sent through `prepare_analysis` and announced in one line; anything else is the host's slip and the held value wins; an old version is re-run on the latest. The host asks only when it cannot tell whether the PM stated it.)*

Send only information required for the task. Defer broad portfolio ingestion and persistent customer memory.

**MVP acceptance.** Follow-ups preserve the intended trade and assumptions. Changed views do not silently reuse stale rankings, prices or preferences. Separate users and conversations cannot share context accidentally.

**Medium-term target.** Authorised market-data adapters, freshness controls, entitlement-aware processing, tenant isolation and configurable retention. Portfolio context as a separately permissioned capability. Confirm permitted data use, storage and derived outputs before enabling commercial feeds.

---

## 5. MCP delivery, application service and orchestration

**Purpose.** Expose MacroTool's capabilities through a small, usable interface while staying independent of any particular assistant.

The current `mcp_server/server.py` exposes a conversational `ask_macrotool` wrapper. Keep it as the legacy benchmark during migration.

**MVP.** Three layers:

| Layer | Responsibility |
|---|---|
| MCP adapter | Describe tools and translate requests and results |
| Application service | Validate requests, resolve context, enforce permissions and coordinate capabilities |
| Domain capabilities | Elicitation, calculations and specialist assessment |

Initial tools:

| Tool | Responsibility |
|---|---|
| `prepare_analysis` | Establish or update context; return privately selected, ranked questions and analysis readiness |
| `price_structure` | Price an explicitly defined supported candidate |
| `compare_structures` | Evaluate candidates using common assumptions and optional named scoring |
| `assess_trade` | Critique a view or trade using private expertise and calculated evidence |

`prepare_analysis` accepts the current brief or answers to earlier questions. It returns question priorities, safe defaults, unresolved issues and whether analysis can proceed. It must do more than list empty fields.

The host conducts the dialogue. MacroTool selects specialist questions and validates analytical readiness. Within MacroTool, specialist assessment may request additional calculations through the same analytical interfaces, within the cost bound above.

Responses include request and context identifiers, capability versions, assumptions, structured evidence, warnings and completion status. Assessments reference evidence identifiers.

Follow-ups use explicit analysis identifiers rather than one hidden process-wide conversation. Context ownership and access are enforced at the service boundary.

**MVP acceptance.** Claude completes elicitation, comparison, assessment and a changed-assumption follow-up. Errors and partial results remain intelligible. Direct service calls and MCP calls produce equivalent analytical outputs.

A local prototype can validate contracts. A pilot intended to protect proprietary IP requires a hosted private backend (remote MCP).

**Medium-term target.** Authenticated hosted access, customer entitlements, usage metering, quotas, monitoring, bounded costs and support diagnostics. Demonstrate a second host before claiming portability. Offer institutional deployment when demand justifies it. Measure automatic invocation and result fidelity — a host's routing behaviour cannot be guaranteed by MacroTool.

---

## 6. Evaluation workbench

**Purpose.** Measure total value over current public models, attribute it between analytics and proprietary expertise, and keep measuring as public models improve.

The founder's position: the gap between a public model and MacroTool is real today, so V2 does not run an early go/no-go test before building the private layer. What matters is noticing if public models close the gap over time.

**Configurations**

| # | Configuration | What it establishes |
|---|---|---|
| A | Public model alone, no MacroTool guidance or tools | Current model capability and total MacroTool value |
| B | Existing MacroTool agent (current Sonnet) | Current product baseline |
| C | Host with public guidance and numerical tools only | Value of freer host reasoning supported by reliable analytics |
| D | Host with numerical tools, private elicitation and specialist assessment | Incremental value of proprietary expertise |

Same PM brief and market information throughout. Config A gets an equivalent readable snapshot, without MacroTool calculations, cases or expertise. B, C and D use the same engine version.

Keep the host model and version consistent where possible; record every model ID and any unavoidable difference.

**Standing track: is the gap closing?** Configurations A and C are re-run on a fixed subset of holdout cases:

- whenever a new frontier model is released by the host provider, and
- at least monthly once the pilot is live.

The tracked number is the D-minus-C gap (value of the private layer) and the D-minus-A gap (total value), on the same rubric. A shrinking D-minus-C gap is the early warning that the private layer needs to move up the value chain. This track starts as soon as configuration C exists (end of Stage 4), not only at Stage 5.

**Two evaluation tracks**

| Track | Method |
|---|---|
| Fixed information | Identical complete assumptions to isolate analytical quality |
| Interactive elicitation | Questions answered from a predefined PM profile, to measure discovery of consequential information |

The PM profile specifies known facts, acceptable clarifications and facts the PM does not know. Responses must not invent preferences to reward a configuration.

About 30–50 private holdout cases, separate from the casebook. Include questions that warrant MacroTool, ambiguous situations, and ordinary conversations where it should stay unused.

**Measure:** numerical correctness and fidelity; economic insight and risk identification; quality, relevance and burden of elicitation; whether answers appropriately change the analysis; assumption handling and follow-up consistency; invocation behaviour and host fidelity; latency, model calls and cost.

Separate deterministic checks from expert judgment. Add targeted comparisons with elicitation or case retrieval disabled to attribute improvements within D.

**Reviewer independence.** The founder authors cases, rubric and holdouts. To limit self-grading bias:

- Fix the rubric, improvement threshold and critical-failure list **before** casebook or holdout cases are written.
- Use at least one outside PM reviewer on the holdout set. Blind configurations where practical.

**MVP acceptance.** Zero critical financial or context-isolation failures in the release set. D demonstrates useful improvement over both A and C at acceptable cost and latency. If the private layer fails to add value, revise it before expanding it. *(Moved past the MVP by the founder, 2026-12-09: no graded evaluation and no holdout set for the MVP. The harness stays for dry runs and regression checks.)*

**Medium-term target.** A repeatable release gate covering numerical regressions, private judgment holdouts, real-host workflows, model changes and customer-authorised trials. Measure repeat usage, time saved, expert overrides and willingness to pay. Keep holdouts and expert answers private.

---

## MVP scope and delivery sequence

The first complete workflow: a PM submits a supported FX options view or specified trade. MacroTool identifies the few questions that matter. After clarification, it compares the trade with a vanilla and relevant supported alternatives under shared market and scenario assumptions. It supplies an evidence-backed assessment and handles a changed-assumption follow-up.

| Stage | Deliverable | Gate |
|---|---|---|
| 1 | Public/private inventory, service contracts, context schema, rubric + critical-failure list, baseline harness | Reviewable boundaries and acceptance criteria |
| 2 | Independent pricing and scenario comparison through an engine facade | Numerical parity and reproducibility |
| 3 | Private elicitation, initial casebook and bounded assessment | Consequential questions and evidence-backed judgment *(updated 2026-11-23: rules-based question selection only for the MVP; the selector experiment is post-MVP)* |
| 4 | MCP adapter connected to Claude; standing A/C track starts | Complete workflow and reliable follow-ups |
| 5 | Four-configuration evaluation | Demonstrated value with understood failures, cost and latency |
| 6 | Hosted, isolated and entitled service for a controlled pilot | Operational and commercial pilot readiness |

**Founder decision, 2026-12-09: MVP scope.** The private layer is three things: the engine's scenario weighting and scoring, the casebook, and the critique that uses the casebook to improve answers. **The MVP is the scoring plus a smooth conversation** (questions with the results, the information model, stated defaults, inputs the host can find), **working end to end and distributable, including a remote hosted MCP server.** After that: the casebook and the critique, then graded evaluation (rubric, holdout set, outside reviewer, configurations A–D). So the MVP order is Stages 1, 2, 3 (rules-based questions only), 4 and 6; the casebook part of Stage 3 and all of Stage 5 come after. MVP acceptance is the per-component checks in §§1–5 except the casebook (§2) and the graded evaluation (§6). Note: until the server is hosted, the private layer is not private, since a local install carries the whole repo.

Excluded from the first MVP: execution, broad portfolio optimisation, unrestricted product coverage, multiple live feeds and institutional deployment.

Before charging customers: source and data-rights review, dependency/licence inventory, credential hygiene, customer data terms, and review of the recommendation and sizing workflows.

---

## Founder decision points

The implementer raises each item with the founder **at the stage listed**, presented as concrete request/response examples or workflows — not before.

| Stage | Decision | Why it needs the founder |
|---|---|---|
| 1 | Classification of the current system prompt into public / private / obsolete | Defines what is proprietary |
| 1 | Which question and assessment fields are returned to the host vs kept server-side | Leakage through outputs |
| 1 | Rubric, improvement threshold and critical-failure list | Must be fixed before cases are written |
| 1 | Cost and latency bounds per tool call | Commercial viability |
| 2 | Any engine dependency on UI or remote config found while building the facade, and how to cut it | Changes to shared code — *(resolved 2026-11-19: no shared-code changes; handled inside V2)* |
| 3 | Expert rules vs model judgment vs hybrid for question selection — first results | Core of the private IP — *(updated 2026-11-23: postponed past the MVP. The MVP ships the rules selector behind the existing `Selector` seam. Run the experiment once the casebook exists and either the rules pass ~8 questions or the evaluation shows MacroTool asking the wrong things. The casebook loader waits for real cases for the same reason.)* |
| 3 | Seed casebook (20–30 cases) and provenance | Only the founder has the material |
| 4 | How Claude should behave when `context_id` and the restated context disagree | PM-facing behaviour |
| 5 | Outside PM reviewer(s) for the holdout set | Reviewer independence |
| 5 | Holdout set (30–50 cases) and PM profiles | Only the founder has the material |
| 6 | Hosting, entitlements, data terms, pricing | Commercial |

---

## Responsibilities

The founder owns specialist judgments, economic priorities, representative cases and the assessment of practical usefulness.

Engineering owns abstraction boundaries, service contracts, engine isolation, MCP delivery, deployment design and technical verification, and presents decisions through concrete request/response examples and user workflows.

Preserve the current application as a working benchmark. Build V2 alongside it, share validated calculations, and require evidence before retiring existing behaviour.

---

## Implementer notes

- Work in the `agentic-workflow` worktree. Tests: `.venv/bin/python -m pytest` from that directory.
- Read `CLAUDE.md` for the financial invariants before touching anything in the engine.
- Existing pieces to study first: `agentic/standard_pack.py`, `agentic/price_structure.py`, `agentic/structure_request.py`, `agentic/tools.py`, `agentic/render.py`, `mcp_server/server.py`, `data/snapshot_loader.py`, `workspace/`.
- Several design docs at the repo root (`PRODUCT_MODEL_PLAN.md`, `CONSTRUCTION_RISK_POLICY.md`, `COMPARATOR_PACK_PLAN.md`, `AGENT_PAYOFF_DESIGN.md`, …) describe how the engine got its current shape. Skim them before Stage 2.
- Model choice for this work: use the strongest available model (Fable) for Stages 1 and 3 and for reviewing boundaries; Opus or Sonnet is fine for the mechanical parts of Stages 2, 4 and 6.
