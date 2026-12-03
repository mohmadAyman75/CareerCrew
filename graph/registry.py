"""
registry.py  —  gives the graph the real run(state) function of each worker agent.

There is no fake mode in the app: tests swap nodes in with build_graph(agents=...)
using the stand-ins in tests/fakes.py.
"""

import importlib
from collections.abc import Callable

WORKER_AGENTS = ("profile", "job_intel", "writer", "critic", "interview")


def get_agent(name: str) -> Callable[[dict], dict]:
    """Import agents/<name>/agent.py and return its run function."""
    if name not in WORKER_AGENTS:
        raise ValueError(f"Unknown agent '{name}'. Known agents: {list(WORKER_AGENTS)}")
    module = importlib.import_module(f"agents.{name}.agent")
    run = getattr(module, "run", None)
    if not callable(run):
        raise AttributeError(f"agents/{name}/agent.py must define a function run(state) -> dict")
    return run
