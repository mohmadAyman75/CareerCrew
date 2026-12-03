"""
events.py  —  SHARED: one line for the UI timeline.

Every event has "agent" and "message". An agent may add more keys (the Profile agent adds
"status" and "data"). The graph collects them in state["events"] (see graph/state.py).
"""

from typing import Any


def make_event(agent: str, message: str, **extra: Any) -> dict[str, Any]:
    """Return {"agent": agent, "message": message, **extra}."""
    return {"agent": agent, "message": message, **extra}
