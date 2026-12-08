"""Tests for the Hugging Face Space setup (scripts/deploy_hf.py, app.py, the Space card). No network."""

from types import SimpleNamespace

import yaml

import api.main
import app as entry
from config import ROOT
from scripts.deploy_hf import FREE_HARDWARE, SPACE_CARD, collect_files, ensure_cpu_basic


def test_upload_has_the_entry_point_and_never_secrets_or_data():
    files = {path.as_posix() for path in collect_files()}
    assert {"app.py", "config.py", "requirements.txt", "packages.txt", "ui/index.html", "api/main.py"} <= files
    assert not [f for f in files if f.startswith(("data/", "tests/", "venv/")) or "/.env" in f or f.startswith(".env")]
    assert not [f for f in files if "__pycache__" in f]


def test_space_card_runs_app_py_with_the_gradio_sdk():
    card = SPACE_CARD.read_text(encoding="utf-8")
    meta = yaml.safe_load(card.split("---")[1])
    assert meta["sdk"] == "gradio" and meta["app_file"] == "app.py" and meta["sdk_version"]
    assert (ROOT / meta["app_file"]).is_file()


def test_entry_point_serves_the_fastapi_app():
    assert entry.app is api.main.app


def test_packages_txt_installs_libreoffice():
    packages = (ROOT / "packages.txt").read_text(encoding="utf-8").split()
    assert "libreoffice" in packages


class FakeHfApi:
    """Stands in for huggingface_hub.HfApi: a Space runtime and the hardware requests made."""

    def __init__(self, hardware: str | None, requested: str | None) -> None:
        self.runtime = SimpleNamespace(hardware=hardware, requested_hardware=requested)
        self.requests: list[tuple[str, str]] = []

    def get_space_runtime(self, space_id):
        return self.runtime

    def request_space_hardware(self, space_id, hardware):
        self.requests.append((space_id, hardware))


def test_a_zerogpu_space_is_moved_to_free_cpu():
    api = FakeHfApi(hardware=None, requested="zero-a10g")
    assert ensure_cpu_basic(api, "user/space") is True
    assert api.requests == [("user/space", FREE_HARDWARE)] and FREE_HARDWARE == "cpu-basic"


def test_a_cpu_basic_space_is_left_alone():
    api = FakeHfApi(hardware="cpu-basic", requested="cpu-basic")
    assert ensure_cpu_basic(api, "user/space") is False and api.requests == []
