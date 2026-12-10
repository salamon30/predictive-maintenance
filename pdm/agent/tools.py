"""The agent's tools. Each one returns facts from code (model, SHAP, manual,
ticket store), so the LLM's job is to choose, combine and explain them, not
to produce numbers.

The ticket tool is the only one with a side effect, and it cannot complete
on its own: it pauses the graph with interrupt() and waits for a human
decision. Only an approval writes the ticket.
"""

import json

from langchain_core.tools import tool
from langgraph.types import interrupt

from pdm.fleet import Fleet
from pdm.manual import Manual
from pdm.tickets import TicketStore, priority_for

# Which manual topics fit each sensor. Our own mapping from the sensor
# descriptions (Table 2 of the C-MAPSS paper) to the manual's vocabulary.
SENSOR_HINTS = {
    "T50": "LPT outlet temperature: exhaust gas temperature (EGT), turbine section",
    "T30": "HPC outlet temperature: compressor section",
    "P30": "HPC outlet pressure: compressor section",
    "Ps30": "HPC outlet static pressure: compressor section",
    "T24": "LPC outlet temperature: compressor section",
    "BPR": "bypass ratio: fan and compressor airflow",
    "phi": "fuel flow to Ps30 ratio: fuel control and compressor",
    "Nc": "core speed: compressor and turbine rotor",
    "NRc": "corrected core speed: compressor and turbine rotor",
    "Nf": "fan speed",
    "NRf": "corrected fan speed",
    "htBleed": "bleed enthalpy: compressor bleed air",
    "W31": "HPT coolant bleed: turbine cooling",
    "W32": "LPT coolant bleed: turbine cooling",
}


# Decided by code from the priority, so the LLM cannot talk a healthy engine into an inspection
RECOMMENDED_ACTION = {
    "critical": "Propose a maintenance ticket now; inspection is needed to confirm the cause.",
    "high": "Propose a maintenance ticket; inspection is needed to confirm the cause.",
    "medium": "No ticket yet. Plan an inspection of the flagged components at the next scheduled check.",
    "low": "No maintenance action needed now. Continue routine monitoring; drifts under 2 healthy "
           "standard deviations are within normal variation.",
}


def make_tools(fleet: Fleet, manual: Manual, store: TicketStore) -> list:
    @tool
    def list_engines_at_risk(n: int = 5) -> str:
        """Engines with the lowest predicted remaining useful life (RUL), most urgent first."""
        return json.dumps(fleet.at_risk(max(1, min(int(n), 20))))

    @tool
    def get_engine_status(unit: int) -> str:
        """Predicted remaining useful life of one engine and the sensors that lower it most
        (SHAP), with each sensor's drift from its healthy range. Call this before anything else
        about a specific engine."""
        try:
            status = fleet.status(int(unit))
        except KeyError as e:
            return json.dumps({"error": e.args[0]})
        status["suggested_priority"] = priority_for(status["predicted_rul_cycles"])
        status["recommended_action"] = RECOMMENDED_ACTION[status["suggested_priority"]]
        for d in status["top_sensors_lowering_rul"]:
            d["manual_topic"] = SENSOR_HINTS.get(d["sensor"], "")
        return json.dumps(status)

    @tool
    def search_maintenance_manual(query: str) -> str:
        """Search the turbine-engine maintenance manual (FAA-H-8083-32B, pages 10-44 to 10-65).
        Use symptom and component words, e.g. 'high exhaust gas temperature' or
        'compressor blade inspection'. Returns passages with page numbers to cite."""
        hits = manual.search(query, k=3)
        return json.dumps([{"citation": p.citation(), "page": p.page, "score": p.score, "text": p.text}
                           for p in hits])

    @tool
    def propose_maintenance_ticket(unit: int, summary: str, actions: list[str], manual_pages: list[str]) -> str:
        """Draft a maintenance ticket for one engine. A human must approve it before it is created;
        this tool waits for that decision. manual_pages: page labels such as '10-45' that support the
        actions. Priority is set automatically from the predicted RUL."""
        try:
            status = fleet.status(int(unit))
        except KeyError as e:
            return json.dumps({"error": e.args[0]})
        known_pages = {p.page for p in manual.passages}
        bad = [p for p in manual_pages if p not in known_pages]
        if bad:
            return json.dumps({"error": f"Pages not in the manual: {bad}. Cite pages returned by the search."})
        draft = {
            "unit": int(unit),
            "priority": priority_for(status["predicted_rul_cycles"]),
            "predicted_rul_cycles": status["predicted_rul_cycles"],
            "top_sensors": [d["sensor"] for d in status["top_sensors_lowering_rul"]],
            "summary": summary,
            "actions": actions,
            "manual_pages": manual_pages,
        }
        # Pauses the graph. On resume LangGraph runs this tool again from the
        # top and interrupt() returns the human's decision, so nothing above
        # this line may have side effects.
        decision = interrupt({"type": "ticket_approval", "draft": draft})
        if not isinstance(decision, dict) or not decision.get("approved"):
            note = decision.get("note", "") if isinstance(decision, dict) else ""
            return json.dumps({"status": "rejected", "by": "human", "note": note})
        saved = store.add({**draft, "approved_note": decision.get("note", "")})
        return json.dumps({"status": "created", "ticket_id": saved["id"], "priority": saved["priority"]})

    return [list_engines_at_risk, get_engine_status, search_maintenance_manual, propose_maintenance_ticket]
