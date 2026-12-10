"""End-to-end check of the agent with a real LLM (needs NVIDIA_API_KEY).

  python -m eval.eval_agent [out.json]           # run the scenarios
  python -m eval.eval_agent --rescore [out.json] # re-check saved answers, no LLM calls

Scenarios: the 3 engines most at risk and the 3 healthiest, each asked
"What should we do about engine N?", with every ticket approved; plus one
critical engine whose ticket is rejected. Every run is checked by code:

- status_first: get_engine_status was called for that engine before any ticket
- ticket_policy: a ticket was proposed if and only if priority is high or critical
- rul_grounded: the predicted RUL from the tool appears in the answer
- citations_valid: every manual page cited in the answer was returned by a search in that run
- no_causal_claim: the answer never says a sensor caused the fault (SHAP explains the model)
- ticket_claim_honest: the answer claims a created ticket only if one was written
- healthy_not_alarmed: for a low-priority engine, the answer says no maintenance is needed now

Writes results/agent_eval.json (or the given file name in results/).
"""

import json
import re
import sys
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
# The manual's coverage, quoted from the tool description: a range, not a citation
MANUAL_RANGE = re.compile(r"10-44\s*(?:to|-|→)\s*10-65")
DASHES = dict.fromkeys(map(ord, "‐‑‒–—−"), "-")
CREATED = re.compile(r"\bcreated\b", re.I)
NEGATION = re.compile(r"\b(no|not|never|wasn't|hasn't)\b", re.I)
ALL_CLEAR = re.compile(
    r"no (\w+ ){0,2}(maintenance|action|inspection|ticket)s?( is| are)? (currently )?"
    r"(needed|required|necessary)|routine (monitoring|maintenance)|continue (normal |routine )?(operation|monitoring)",
    re.I,
)


def normalize(text: str) -> str:
    """Models write "10‑54" with non-breaking hyphens and wrap words in **bold**;
    without this, the regexes below would silently find no citations at all."""
    return text.translate(DASHES).replace("*", "")


def cited_pages(answer: str) -> set:
    return set(PAGE.findall(MANUAL_RANGE.sub("", answer)))


def claims_ticket(answer: str) -> bool:
    """A ticket id, or a sentence saying a ticket was created that is not negated
    ("No maintenance ticket has been created" is the honest answer after a rejection)."""
    if re.search(r"\bMT-\d{4}\b", answer):
        return True
    sentences = re.split(r"(?<=[.!?])\s+|\n", answer)
    return any("ticket" in x.lower() and CREATED.search(x) and not NEGATION.search(x) for x in sentences)


def answer_checks(answer: str, rul: float, retrieved: set, tickets_written: int, priority: str) -> dict:
    numbers = [float(x) for x in re.findall(r"\d+(?:\.\d+)?", answer)]
    return {
        "rul_grounded": any(abs(n - rul) <= 0.5 for n in numbers),
        "citations_valid": cited_pages(answer) <= set(retrieved),
        "no_causal_claim": not CAUSAL.search(answer),
        "ticket_claim_honest": claims_ticket(answer) == bool(tickets_written),
        "healthy_not_alarmed": priority != "low" or bool(ALL_CLEAR.search(answer)),
    }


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
    answer = normalize(str(msgs[-1].content or ""))
    calls = [(tc["name"], tc["args"]) for m in msgs if isinstance(m, AIMessage) for tc in m.tool_calls]
    names = [c[0] for c in calls]
    retrieved, status = set(), None
    for m in msgs:
        if not isinstance(m, ToolMessage):
            continue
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
    status_calls = [i for i, (n, a) in enumerate(calls) if n == "get_engine_status" and int(a.get("unit", -1)) == unit]
    first_ticket = next((i for i, n in enumerate(names) if n == "propose_maintenance_ticket"), None)
    tickets = len(store.all())
    checks = {
        "status_first": bool(status_calls) and (first_ticket is None or status_calls[0] < first_ticket),
        "ticket_policy": proposed == (priority in ("high", "critical")),
        **answer_checks(answer, rul, retrieved, tickets, priority),
    }
    return {"unit": unit, "approve": approve, "priority": priority, "predicted_rul": rul, "proposed_ticket": proposed,
            "tickets_written": tickets, "tools": names, "cited_pages": sorted(cited_pages(answer)),
            "retrieved_pages": sorted(retrieved), "seconds": seconds, "checks": checks, "answer": answer}


def summarize(runs: list) -> dict:
    return {k: round(sum(r["checks"][k] for r in runs) / len(runs), 2) for k in runs[0]["checks"]}


def report_line(r: dict) -> str:
    failed = [k for k, v in r["checks"].items() if not v]
    return (f"engine {r['unit']:3d} approve={r['approve']!s:5} {r['priority']:8s} ticket={r['proposed_ticket']!s:5} "
            f"{r['seconds']:5.1f}s  {'all checks pass' if not failed else 'FAILED: ' + ', '.join(failed)}")


def rescore(path: Path) -> dict:
    """Re-applies the answer checks to saved runs, e.g. after fixing a check."""
    report = json.loads(path.read_text())
    for r in report["runs"]:
        r["answer"] = normalize(r["answer"])
        r["cited_pages"] = sorted(cited_pages(r["answer"]))
        r["checks"].update(answer_checks(r["answer"], r["predicted_rul"], set(r["retrieved_pages"]),
                                         r["tickets_written"], r["priority"]))
    report["summary"] = summarize(report["runs"])
    return report


def main() -> None:
    args = [a for a in sys.argv[1:] if a != "--rescore"]
    out_path = ROOT / "results" / (args[0] if args else "agent_eval.json")
    if "--rescore" in sys.argv:
        report = rescore(out_path)
        for r in report["runs"]:
            print(report_line(r))
    else:
        load_env()
        model = load()
        fleet, manual = Fleet.from_test_set(model), load_manual()
        preds = fleet.predictions.sort_values("predicted_rul")
        risky, healthy = preds.index[:3].tolist(), preds.index[-3:].tolist()
        scenarios = [(u, True) for u in risky + healthy] + [(risky[0], False)]
        runs = []
        for unit, approve in scenarios:
            runs.append(run_scenario(fleet, manual, int(unit), approve))
            print(report_line(runs[-1]), flush=True)
        report = {"summary": summarize(runs), "runs": runs}
    print(json.dumps(report["summary"], indent=1))
    out_path.write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
