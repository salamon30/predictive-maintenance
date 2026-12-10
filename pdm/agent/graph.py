"""The agent as an explicit LangGraph graph.

    START -> agent --(tool calls?)--> tools -> agent -> ... -> END
                    \\--(no tool calls)--> END

"agent" is the LLM with the tools bound; "tools" runs whatever it asked
for. A checkpointer stores the state per conversation (thread), which is
what lets the ticket tool pause for human approval and resume later.

One agent with four tools, not several agents: the steps (status, manual,
ticket) share all their context and run in a fixed order, so splitting them
into agents would add hand-offs without adding anything.
"""

import os
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.types import Command

SYSTEM_PROMPT = """You are a maintenance assistant for a fleet of turbofan engines.

How to work:
1. For a question about one engine, call get_engine_status first. For "which engines need attention",
   call list_engines_at_risk.
2. Follow the status result's recommended_action; it is set by the maintenance policy, not by you.
   For a low-priority engine, say plainly that no maintenance is needed now and stop: do not prescribe
   inspections or search the manual unless the user asks.
3. Otherwise search the maintenance manual with the components and symptoms that fit the sensors lowering
   the predicted life (each sensor comes with a manual_topic hint). Cite pages as "FAA-H-8083-32B p. 10-45".
4. If the engine needs maintenance (priority high or critical, or the user asks), call
   propose_maintenance_ticket with concrete actions taken from the manual passages you retrieved.

Rules:
- Every number you state (RUL, drift, effects) must come from a tool result. Never estimate.
- The sensor contributions explain the model, not the root cause. Say "the model's prediction is driven
  mostly by T50" or "T50 has drifted 4.1 standard deviations above its healthy range", never "T50 caused
  the fault". Recommend inspection to confirm a cause.
- A ticket exists only if propose_maintenance_ticket returned status "created". If it returned
  "rejected", say so and do not claim a ticket was created.
- Only cite manual pages that a search returned. If the manual does not cover something, say so.
- Be brief: a short status, the evidence, the recommended actions with citations."""


def make_llm() -> BaseChatModel:
    """Any OpenAI-compatible endpoint; defaults to NVIDIA NIM."""
    from langchain_openai import ChatOpenAI

    key = os.getenv("NVIDIA_API_KEY") or os.getenv("LLM_API_KEY")
    if not key:
        raise RuntimeError("Set NVIDIA_API_KEY (or LLM_API_KEY) in the environment or .env")
    return ChatOpenAI(
        model=os.getenv("LLM_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b"),
        base_url=os.getenv("LLM_BASE_URL", "https://integrate.api.nvidia.com/v1"),
        api_key=key,
        max_tokens=6000,  # reasoning models spend tokens thinking before answering
        timeout=120,
        temperature=0.2,
    )


def build_graph(llm: BaseChatModel, tools: list, checkpointer=None):
    llm_with_tools = llm.bind_tools(tools)

    def agent(state: MessagesState):
        return {"messages": [llm_with_tools.invoke([SystemMessage(SYSTEM_PROMPT), *state["messages"]])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(tools))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)  # -> "tools" or END
    g.add_edge("tools", "agent")
    return g.compile(checkpointer=checkpointer or InMemorySaver())


def run(graph, thread_id: str, user_text: str | None = None, resume: dict | None = None,
        recursion_limit: int = 16) -> dict:
    """One step of a conversation: a new user message, or a human decision on a
    pending ticket. Returns the messages so far and the pending approval, if any."""
    config = {"configurable": {"thread_id": thread_id}, "recursion_limit": recursion_limit}
    payload = Command(resume=resume) if resume is not None else {"messages": [("user", user_text)]}
    graph.invoke(payload, config)
    state = graph.get_state(config)
    pending = [i.value for t in state.tasks for i in t.interrupts]
    return {"messages": state.values["messages"], "pending_approval": pending[0] if pending else None}


ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def load_env(path: Path = ENV_FILE) -> None:
    """Minimal .env reader (KEY=VALUE lines); existing environment wins."""
    if path.exists():
        for line in path.read_text().splitlines():
            k, sep, v = line.strip().partition("=")
            if sep and not k.startswith("#"):
                os.environ.setdefault(k, v)
