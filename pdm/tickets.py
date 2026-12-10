"""Maintenance tickets. Only ever written after a human approves one."""

import json
from datetime import UTC, datetime
from pathlib import Path


def priority_for(rul_cycles: float) -> str:
    """Set by code from the model's prediction, not chosen by the LLM."""
    if rul_cycles <= 15:
        return "critical"
    if rul_cycles <= 40:
        return "high"
    if rul_cycles <= 80:
        return "medium"
    return "low"


class TicketStore:
    def __init__(self, path: Path):
        self.path = Path(path)

    def all(self) -> list[dict]:
        return json.loads(self.path.read_text()) if self.path.exists() else []

    def add(self, ticket: dict) -> dict:
        tickets = self.all()
        saved = {"id": f"MT-{len(tickets) + 1:04d}", "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
                 **ticket}
        tickets.append(saved)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(tickets, indent=2) + "\n")
        return saved
