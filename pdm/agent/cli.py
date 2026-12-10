"""Chat with the maintenance agent in the terminal.

  python -m pdm.agent.cli
"""

import json
import uuid
from pathlib import Path

from pdm.agent.graph import build_graph, load_env, make_llm, run
from pdm.agent.tools import make_tools
from pdm.fleet import Fleet
from pdm.manual import load_manual
from pdm.model import load
from pdm.tickets import TicketStore

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    load_env()
    tools = make_tools(Fleet.from_test_set(load()), load_manual(), TicketStore(ROOT / "tickets.json"))
    graph = build_graph(make_llm(), tools)
    thread = str(uuid.uuid4())
    print("Ask about the fleet, e.g. 'Which engines need attention?' or 'What about engine 34?'. Ctrl-C to quit.")
    while True:
        out = run(graph, thread, input("\nyou> "))
        while out["pending_approval"]:
            draft = out["pending_approval"]["draft"]
            print("\nTicket awaiting your approval:\n" + json.dumps(draft, indent=2))
            ok = input("Approve? [y/N] ").strip().lower() == "y"
            note = input("Note (optional): ").strip()
            out = run(graph, thread, resume={"approved": ok, "note": note})
        print("\nagent> " + str(out["messages"][-1].content))


if __name__ == "__main__":
    main()
