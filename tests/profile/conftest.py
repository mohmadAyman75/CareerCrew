"""
Fixtures for the Profile agent tests.

`fake_llm` replaces agents.profile.llm_client.structured_call (spec section 11.3: unit tests
stub the single structured call with fixture objects).
"""

import pytest

from tests.profile.helpers import stub_normalizer


class FakeLLM:
    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.responder = None   # callable(system, user, call_index) -> object, or raises

    def __call__(self, schema, system, user):
        self.calls.append({"schema": schema, "system": system, "user": user})
        return self.responder(system, user, len(self.calls) - 1)

    @property
    def prompts(self) -> str:
        return "\n".join(c["system"] + "\n" + c["user"] for c in self.calls)


@pytest.fixture
def fake_llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr("agents.profile.llm_client.structured_call", fake)
    return fake


@pytest.fixture
def with_normalizer(monkeypatch):
    """Plug in a stand-in for the shared skill normalizer (it does not exist yet)."""
    monkeypatch.setattr("agents.profile.tools.normalize_skills", stub_normalizer)
