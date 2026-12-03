"""Tests for graph/registry.py, build_graph(agents=...) and the test stand-ins in tests/fakes.py."""

import pytest

from graph.builder import build_graph
from graph.registry import WORKER_AGENTS, get_agent
from tests.fakes import fake_agents, get_fake
from tests.helpers import inputs_state


@pytest.mark.parametrize("name", WORKER_AGENTS)
def test_registry_returns_the_real_agent(name):
    run = get_agent(name)
    assert callable(run) and run.__module__ == f"agents.{name}.agent"


def test_unknown_agent_raises():
    with pytest.raises(ValueError, match="Unknown agent"):
        get_agent("hacker")


def test_build_graph_rejects_an_unknown_stand_in():
    with pytest.raises(ValueError, match="Unknown agents"):
        build_graph(agents={"hacker": lambda state: {}})


def test_fake_agents_covers_only_the_names_asked_for():
    assert set(fake_agents()) == set(WORKER_AGENTS)
    assert set(fake_agents("happy", ["critic"])) == {"critic"}


def test_fake_returns_only_the_keys_it_owns():
    update = get_fake("profile")(inputs_state())
    assert set(update) == {"profile", "events"}


def test_fake_checks_its_input_like_the_real_agent():
    with pytest.raises(KeyError, match="cv_text"):
        get_fake("profile")({})


def test_unknown_scenario_raises():
    with pytest.raises(ValueError, match="scenario"):
        get_fake("profile", scenario="everything_breaks")
