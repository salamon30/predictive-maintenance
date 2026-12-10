"""The agent graph with a scripted fake LLM: no API key, deterministic.

Checks the wiring and the safety rule: a ticket is written only after a
human approves it."""

import json

import numpy as np
import pandas as pd
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from pdm.agent.graph import build_graph, run
from pdm.agent.tools import RECOMMENDED_ACTION, make_tools
from pdm.fleet import Fleet
from pdm.manual import Manual
from pdm.tickets import TicketStore, priority_for
from tests.test_explain import _fleet, model_and_data  # noqa: F401  (fixture)


class ScriptedLLM(BaseChatModel):
    """Returns the next scripted message on each call."""

    script: list

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=self.script.pop(0))])


def call(name, args, i):
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{i}"}])


MANUAL = Manual([
    {"page": "10-45", "text": "Compressor Section\nInspect compressor blades for dirt, erosion and damage.\n"
                              "Dirty compressor blades reduce efficiency and raise exhaust gas temperature."},
    {"page": "10-50", "text": "Turbine Blade Inspection\nInspect turbine blades for cracks, burning and "
                              "erosion. High exhaust gas temperature can damage turbine blades."},
], dense=False)  # keyword search only: no model download in tests


@pytest.fixture
def setup(model_and_data, tmp_path):  # noqa: F811
    model, train = model_and_data
    telemetry = train.drop(columns="RUL")
    telemetry = telemetry[telemetry["cycle"] <= telemetry.groupby("unit")["cycle"].transform("max") - 5]
    fleet = Fleet(model, telemetry)
    store = TicketStore(tmp_path / "tickets.json")
    return fleet, store


def _script_up_to_ticket():
    return [
        call("get_engine_status", {"unit": 1}, 1),
        call("search_maintenance_manual", {"query": "high exhaust gas temperature turbine"}, 2),
        call("propose_maintenance_ticket", {"unit": 1, "summary": "T50 drifting", "actions": ["Inspect turbine"],
                                            "manual_pages": ["10-50"]}, 3),
    ]


def test_ticket_waits_for_approval_then_is_created(setup):
    fleet, store = setup
    llm = ScriptedLLM(script=[*_script_up_to_ticket(), AIMessage(content="Ticket MT-0001 created.")])
    graph = build_graph(llm, make_tools(fleet, MANUAL, store))

    out = run(graph, "t1", "What about engine 1?")
    draft = out["pending_approval"]["draft"]
    assert draft["unit"] == 1 and draft["manual_pages"] == ["10-50"]
    assert draft["priority"] == priority_for(draft["predicted_rul_cycles"])
    assert store.all() == []  # nothing written while waiting

    out = run(graph, "t1", resume={"approved": True, "note": "ok"})
    assert out["pending_approval"] is None
    tickets = store.all()
    assert len(tickets) == 1 and tickets[0]["id"] == "MT-0001" and tickets[0]["unit"] == 1
    tool_result = json.loads(out["messages"][-2].content)
    assert tool_result["status"] == "created"


def test_rejected_ticket_is_not_written(setup):
    fleet, store = setup
    llm = ScriptedLLM(script=[*_script_up_to_ticket(), AIMessage(content="The ticket was rejected.")])
    graph = build_graph(llm, make_tools(fleet, MANUAL, store))
    run(graph, "t2", "What about engine 1?")
    out = run(graph, "t2", resume={"approved": False, "note": "wait for borescope"})
    assert store.all() == []
    assert json.loads(out["messages"][-2].content) == {"status": "rejected", "by": "human",
                                                       "note": "wait for borescope"}


def test_status_tool_reports_model_numbers_and_hints(setup):
    fleet, store = setup
    tools = {t.name: t for t in make_tools(fleet, MANUAL, store)}
    status = json.loads(tools["get_engine_status"].invoke({"unit": 1}))
    assert status["top_sensors_lowering_rul"][0]["sensor"] == "T50"
    assert "exhaust gas temperature" in status["top_sensors_lowering_rul"][0]["manual_topic"]
    assert "caveat" in status
    assert status["recommended_action"] == RECOMMENDED_ACTION[status["suggested_priority"]]
    assert json.loads(tools["get_engine_status"].invoke({"unit": 999}))["error"].startswith("Unknown engine")


def test_ticket_with_made_up_page_is_refused_before_asking_a_human(setup):
    fleet, store = setup
    tools = {t.name: t for t in make_tools(fleet, MANUAL, store)}
    out = json.loads(tools["propose_maintenance_ticket"].invoke(
        {"unit": 1, "summary": "x", "actions": ["y"], "manual_pages": ["10-99"]}))
    assert "Pages not in the manual" in out["error"]


def test_at_risk_is_sorted_by_predicted_rul(setup):
    fleet, _ = setup
    risk = fleet.at_risk(3)
    assert [r["predicted_rul_cycles"] for r in risk] == sorted(r["predicted_rul_cycles"] for r in risk)


@pytest.mark.parametrize("rul,prio", [(5, "critical"), (15, "critical"), (30, "high"), (60, "medium"), (120, "low")])
def test_priority_rule(rul, prio):
    assert priority_for(rul) == prio


def test_healthy_engines_get_no_maintenance_action():
    assert RECOMMENDED_ACTION["low"].startswith("No maintenance action needed")
    assert "ticket" in RECOMMENDED_ACTION["critical"] and "ticket" in RECOMMENDED_ACTION["high"]


def test_manual_search_finds_the_right_page():
    assert MANUAL.mode == "tfidf"
    assert MANUAL.search("compressor blade dirt")[0].page == "10-45"
    assert MANUAL.search("turbine blade cracks")[0].page == "10-50"
    assert MANUAL.search("zzzz unrelated") == []


_ = (np, pd, _fleet)
