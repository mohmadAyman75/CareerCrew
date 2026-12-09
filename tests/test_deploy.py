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


# ---------------- Render (the live app): render.yaml + Dockerfile ----------------

def _render_service() -> dict:
    blueprint = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    [service] = blueprint["services"]
    return service


def test_render_blueprint_is_one_free_docker_web_service():
    service = _render_service()
    assert service["type"] == "web" and service["runtime"] == "docker" and service["plan"] == "free"
    assert (ROOT / service["dockerfilePath"]).is_file()


def test_render_health_check_is_a_real_route():
    from fastapi.testclient import TestClient

    response = TestClient(api.main.app).get(_render_service()["healthCheckPath"])
    assert response.status_code == 200 and response.json()["ok"] is True


def test_render_asks_for_the_groq_key_instead_of_storing_it():
    env = {item["key"]: item for item in _render_service()["envVars"]}
    assert env["GROQ_API_KEY"] == {"key": "GROQ_API_KEY", "sync": False}
    assert not [item for item in env.values() if "value" in item]


def test_dockerfile_listens_on_the_port_render_gives():
    cmd = [line for line in (ROOT / "Dockerfile").read_text(encoding="utf-8").splitlines() if line.startswith("CMD ")]
    assert len(cmd) == 1 and "${PORT:-7860}" in cmd[0] and "--workers 1" in cmd[0]
