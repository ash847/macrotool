"""Input sensitivity (2026-12-09): switch each client-settable input on a set of trades and record what the
recommendation does. Evidence for v2/public/information_model.md. Run from the repo root:
    .venv/bin/python v2/eval/input_sensitivity.py <out.json> [--supabase]   (about 3 minutes; local JSON config
    unless --supabase, which reads the live Supabase config via MACROTOOL_V2_SECRETS or ~/.config/macrotool/secrets.toml)
"""
import itertools, json, math, sys, time
from datetime import date, datetime, timezone
from v2.contracts.common import ContextRef, Money
from v2.contracts.context import (Owner, ViewUpdate, TargetLevel, ObjectivesUpdate, RiskUpdate, StatedDistribution)
from v2.contracts.tools import PrepareAnalysisRequest, CompareStructuresRequest
from v2.engine.config import LocalConfigProvider
from v2.eval.guard import authorise_run

# Engine-only probe: no casebook, no holdout, no model calls. Dry run, so placeholder casebook files do not block it.
authorise_run(dry_run=True)
from v2.engine.market import MarketData

ME = Owner(tenant_id="t", user_id="u"); c = itertools.count(1)
from v2.service import MacroToolService
MD = MarketData.load()
# Today pinned to the market data date, the day the evidence in information_model_evidence.md was run on;
# with the real date the 16-Dec-26 USDCNH expiry would be days away (time to expiry counts from today).
def _provider():
    if "--supabase" not in sys.argv:
        return LocalConfigProvider()
    import os
    from v2.mcp_adapter.server import load_secrets
    from v2.engine.config import SupabaseConfigProvider
    load_secrets(os.environ.get("MACROTOOL_V2_SECRETS") or os.path.expanduser("~/.config/macrotool/secrets.toml"))
    return SupabaseConfigProvider.from_env()


svc = MacroToolService(MD, _provider(), new_id=lambda p: f"{p}-{next(c)}",
                       elicitation_rules={"max_questions_per_round": 3, "rules": []},
                       clock=lambda: datetime.combine(MD.ref.as_of, datetime.min.time(), timezone.utc))

CASES = [("USDBRL", 5.60, date(2027, 2, 19)), ("USDBRL", 4.85, date(2027, 2, 19)),
         ("EURUSD", 1.25, date(2027, 3, 16)), ("EURUSD", 1.18, date(2027, 3, 16)),
         ("USDJPY", 145.0, date(2027, 3, 16)), ("USDTRY", 60.0, date(2027, 3, 16)),
         ("EURPLN", 4.20, date(2027, 3, 16)), ("GBPUSD", 1.40, date(2027, 3, 16)),
         ("USDMXN", 16.0, date(2027, 3, 16)), ("USDCNH", 7.00, date(2026, 12, 16))]

V = [("default", {}, {}, {})]
for v in ("Keep cost low", "Hold up if the path is slow/noisy", "Keep risk clean"):
    V.append((f"objective={v}", {}, {"primary_objective": v}, {}))
for v in ("Avoid capped structures", "Avoid complex structures", "Avoid tail-risky structures"):
    V.append((f"structure={v}", {}, {"structure_constraint": v}, {}))
for v in ("May monetise early", "Need defendable mark-to-market"):
    V.append((f"management={v}", {}, {"trade_management": v}, {}))
for v in ("lower_spot", "higher_spot", "both", "against_view", "with_view"):
    V.append((f"tail={v}", {}, {"tail_constraint": v}, {}))
V += [("overshoot=true", {}, {"participate_beyond_target": True}, {}),
      ("pay_at_target=true", {}, {"pay_at_target": True}, {}),
      ("target_rr=2", {}, {}, {"target_rr": 2.0}), ("target_rr=5", {}, {}, {"target_rr": 5.0}),
      ("capital=10m", {}, {}, {"capital": "10m"}),
      ("path=early_move", {"expected_path": "early_move"}, {}, {}), ("path=choppy", {"expected_path": "choppy"}, {}, {}),
      ("conviction=high", {"conviction": "high"}, {}, {}),
      ("kelly", {}, {}, {"kelly": True})]

def run(pair, level, expiry, view_x, obj, risk):
    base = pair[:3]
    r = dict(risk)
    if r.pop("capital", None):
        r["capital"] = Money(amount=10_000_000, currency=base)
    if r.pop("kelly", None):
        spot = MD.snapshot.get(pair).spot
        lo, hi = sorted((spot, level))
        width = hi - lo
        levels = [lo - 0.5 * width, lo, (lo + hi) / 2, hi, hi + 0.5 * width]
        probs = [0.15, 0.25, 0.25, 0.25, 0.10] if level > spot else [0.10, 0.25, 0.25, 0.25, 0.15]
        r["sizing_method"] = "kelly"
        r["distribution"] = StatedDistribution(pair=pair, expiry=expiry, levels=tuple(levels), probs=tuple(probs))
    p = svc.prepare_analysis(PrepareAnalysisRequest(
        view_change=ViewUpdate(pair=pair, expiry=expiry, target=TargetLevel(level=level), **view_x),
        objectives=ObjectivesUpdate(**obj) if obj else None, risk=RiskUpdate(**r) if r else None), ME)
    if p.readiness not in ("ready", "ready_with_defaults"):
        return {"error": [n.message for n in p.notices]}
    cr = svc.compare_structures(CompareStructuresRequest(
        context=ContextRef(context_id=p.context_id, version=p.context_version), engine_alternatives=10), ME)
    cands = []
    for k in cr.candidates:
        ev = k.structure
        cands.append({"rank": k.rank, "label": ev.label, "family": ev.family, "family_name": ev.family_name,
                      "origin": k.origin, "premium_pct": ev.premium_pct,
                      "notional": ev.notional.amount if ev.notional else None,
                      "max_loss_basis": ev.max_loss_basis, "beyond_premium": ev.can_lose_beyond_premium,
                      "payoff_at_target_pct": ev.payoff_at_target_pct, "rr": ev.rr_at_target,
                      "tails": [ev.lower_spot_tail, ev.higher_spot_tail], "flag": bool(k.sizing_flag)})
    return {"context": cr.scenario_lens.name if cr.scenario_lens else None,
            "adjusted_for": list(cr.scenario_lens.adjusted_for) if cr.scenario_lens else [],
            "direction": p.resolved_view.direction, "dist_sigma": p.market.target_distance_sigma,
            "candidates": cands, "exclusions": [(e.family_name, e.reason_code) for e in cr.exclusions]}

out = {}
t0 = time.time()
for pair, level, expiry in CASES:
    key = f"{pair} {level:g} {expiry:%d-%b-%y}"
    out[key] = {}
    for name, vx, obj, risk in V:
        try:
            out[key][name] = run(pair, level, expiry, vx, obj, risk)
        except Exception as e:  # record, keep going
            out[key][name] = {"error": [f"{type(e).__name__}: {e}"]}
    print(f"{key} done ({time.time() - t0:.0f}s)", flush=True)
with open(sys.argv[1], "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1, default=str)
print("written", sys.argv[1])
