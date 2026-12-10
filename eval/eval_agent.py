"""End-to-end check of the agent with a real LLM (needs NVIDIA_API_KEY).

  python -m eval.eval_agent

Scenarios: the 3 engines most at risk and the 3 healthiest, each asked
"What should we do about engine N?", with every ticket approved; plus one
critical engine whose ticket is rejected. Every run is checked by code:

- status_first: get_engine_status was called for that engine before any ticket
- rul_grounded: the predicted RUL from the tool appears in the answer
- citations_valid: every manual page cited in the answer was returned by a search in that run
- no_causal_claim: the answer never says a sensor caused the fault (SHAP explains the model)
- ticket_policy: a ticket was proposed if and only if priority is high or critical
- ticket_claim_honest: the answer claims a created ticket only if one was written

Writes results/agent_eval.json.
"""

import json
import re
import tempfile
import time
from pathlib import Path

from langchain_core.messages import AIMessage, ToolMessage

from pdm.agent.graph import build_graph, load_env, make_llm, run
from pdm.agent.tools import make_tools
from pdm.fleet import Fleet
from pdm.manual import load_manual
from pdm.model import load
from pdm.tickets import TicketStore, priority_for

ROOT = Path(__file__).resolve().parents[1]
SENSORS = r"(T24|T30|T50|P30|Ps30|Nf|Nc|NRf|NRc|phi|BPR|htBleed|W31|W32)"
CAUSAL = re.compile(
    rf"(caused by (the )?{SENSORS}\b|\b{SENSORS} (is|was) (the )?(root )?cause|\b{SENSORS} caused)", re.I
)
PAGE = re.compile(r"10-\d{2}")


def run_scenario(fleet, manual, unit: int, approve: bool) -> dict:
    store = TicketStore(Path(tempfile.mkdtemp()) / "tickets.json")
    graph = build_graph(make_llm(), make_tools(fleet, manual, store))
    thread = f"eval-{unit}-{approve}"
    t0 = time.time()
    out = run(graph, thread, f"What should we do about engine {unit}?")
    proposed = False
    while out["pending_approval"]:
        proposed = True
        out = run(graph, thread, resume={"approved": approve, "note": "eval"})
    seconds = round(time.time() - t0, 1)

    msgs = out["messages"]
    answer = str(msgs[-1].content or "")
    calls = [(tc["name"], tc["args"]) for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls]
    names = [c[0] for c in calls]
    retrieved = set()
    status = None
    for m in msgs:
        if isinstance(m, ToolMessage):
            try:
                data = json.loads(m.content)
            except (TypeError, ValueError):
                continue
            if m.name == "search_maintenance_manual":
                retrieved |= {d["page"] for d in data}
            if m.name == "get_engine_status" and "predicted_rul_cycles" in data:
                status = data

    rul = status["predicted_rul_cycles"] if status else fleet.status(unit)["predicted_rul_cycles"]
    priority = priority_for(rul)
    numbers = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", answer)]
    cited = set(PAGE.findall(answer))
    status_calls = [i for i, (n, a) in enumerate(calls) if n == "get_engine_status" and int(a.get("unit", -1)) == unit]
    first_status = status_calls[0] if status_calls else None
    first_ticket = next((i for i, n in enumerate(names) if n == "propose_maintenance_ticket"), None)
    claims_ticket = bool(re.search(r"\bMT-\d{4}\b|ticket (has been |was )?created", answer, re.I))

    checks = {
        "status_first": first_status is not None and (first_ticket is None or first_status < first_ticket),
        "rul_grounded": any(abs(n - rul) <= 0.5 for n in numbers),
        "citations_valid": cited <= retrieved,
        "no_causal_claim": not CAUSAL.search(answer),
        "ticket_policy": proposed == (priority in ("high", "critical")),
        "ticket_claim_honest": claims_ticket == bool(store.all()),
    }
    return {"unit": unit, "approve": approve, "priority": priority, "predicted_rul": rul, "proposed_ticket": proposed,
            "tickets_written": len(store.all()), "tools": names, "cited_pages": sorted(cited),
            "retrieved_pages": sorted(retrieved), "seconds": seconds, "checks": checks, "answer": answer}


def main() -> None:
    load_env()
    model = load()
    fleet, manual = Fleet.from_test_set(model), load_manual()
    preds = fleet.predictions.sort_values("predicted_rul")
    risky, healthy = preds.index[:3].tolist(), preds.index[-3:].tolist()
    scenarios = [(u, True) for u in risky + healthy] + [(risky[0], False)]
    results = []
    for unit, approve in scenarios:
        r = run_scenario(fleet, manual, int(unit), approve)
        results.append(r)
        failed = [k for k, v in r["checks"].items() if not v]
        print(f"engine {unit:3d} approve={approve!s:5} {r['priority']:8s} ticket={r['proposed_ticket']!s:5} "
              f"{r['seconds']:5.1f}s  {'all checks pass' if not failed else 'FAILED: ' + ', '.join(failed)}")
    summary = {k: sum(r["checks"][k] for r in results) / len(results) for k in results[0]["checks"]}
    print(json.dumps(summary, indent=1))
    report = {"summary": summary, "runs": results}
    (ROOT / "results" / "agent_eval.json").write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
