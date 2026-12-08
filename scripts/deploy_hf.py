"""
deploy_hf.py  —  publish the web app to a Hugging Face Space (Gradio SDK, free CPU, no credit card).

Docker Spaces need billing, so the Space uses the Gradio SDK: it apt-installs packages.txt (LibreOffice),
pip-installs requirements.txt (plus gradio==sdk_version from the card), then runs app.py, which serves our
FastAPI app and web UI on port 7860 (no Gradio interface).

Copies ONLY the files the app needs to run (ALLOW below) into a staging folder, adds the Space card
(deploy/huggingface/README.md as README.md), then uploads them as one commit. Files of an earlier upload
that are gone now are deleted on the Space. Never uploaded: .env, data/ (real CVs), tests, venv.

One-time setup:
    1. A free account at https://huggingface.co -> Settings -> Access Tokens -> a "Write" token
    2. venv/Scripts/python.exe -m pip install huggingface_hub        (deploy only: not in requirements.txt)
    3. set the token: HF_TOKEN=<token> in the environment, or run `hf auth login` once

Run it from the project root:
    python -m scripts.deploy_hf --space <hf-username>/careercrew
    python -m scripts.deploy_hf --space <hf-username>/careercrew --dry-run     (list the files only)

Then, on the Space page: Settings -> Variables and secrets -> New secret GROQ_API_KEY (the Space rebuilds).
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

from config import ROOT

SPACE_CARD = ROOT / "deploy" / "huggingface" / "README.md"
ALLOW_DIRS = ("agents", "api", "core", "graph", "observability", "schemas", "tools", "configs", "ui")
ALLOW_FILES = ("app.py", "config.py", "requirements.txt", "packages.txt")
SKIP_PARTS = {"__pycache__", ".pytest_cache"}
SKIP_SUFFIXES = {".pyc", ".pyo", ".log"}
# The Space's own files we never delete (its .gitattributes came with the repo)
KEEP_ON_SPACE = (".gitattributes",)
# Free hardware. Never ZeroGPU: a ZeroGPU Space without a @spaces.GPU function is stopped at startup
# ("No @spaces.GPU function detected"), and the app needs no GPU (the LLMs run on Groq)
FREE_HARDWARE = "cpu-basic"


def collect_files() -> list[Path]:
    """The project-relative paths to upload, sorted."""
    files = [Path(name) for name in ALLOW_FILES]
    for folder in ALLOW_DIRS:
        for path in (ROOT / folder).rglob("*"):
            relative = path.relative_to(ROOT)
            if path.is_file() and not SKIP_PARTS & set(relative.parts) and path.suffix not in SKIP_SUFFIXES:
                files.append(relative)
    for relative in files:
        if not (ROOT / relative).is_file():
            sys.exit(f"Missing file: {relative}")
        if relative.name.startswith(".env") or relative.parts[0] == "data":
            sys.exit(f"Refusing to upload {relative}: secrets and personal data never leave this machine")
    return sorted(files)


def stage(files: list[Path], folder: Path) -> None:
    for relative in files:
        target = folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    shutil.copy2(SPACE_CARD, folder / "README.md")


def ensure_cpu_basic(api, space_id: str) -> bool:
    """Move the Space to free CPU hardware if it asks for anything else. True if it was changed."""
    runtime = api.get_space_runtime(space_id)
    current = runtime.requested_hardware or runtime.hardware
    if current == FREE_HARDWARE:
        return False
    api.request_space_hardware(space_id, FREE_HARDWARE)
    print(f"Hardware: {getattr(current, 'value', current)} -> {FREE_HARDWARE} (free)")
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish CareerCrew to a Hugging Face Space.")
    parser.add_argument("--space", required=True, help="the Space id, <hf-username>/<space-name>")
    parser.add_argument("--private", action="store_true", help="create the Space private (only you can open it)")
    parser.add_argument("--dry-run", action="store_true", help="list the files, upload nothing")
    args = parser.parse_args()

    files = collect_files()
    print(f"{len(files) + 1} files (README.md = {SPACE_CARD.relative_to(ROOT).as_posix()}):")
    for relative in files:
        print("  ", relative.as_posix())
    if args.dry_run:
        return

    try:
        from huggingface_hub import HfApi
    except ImportError:
        sys.exit("Install the deploy tool first: venv/Scripts/python.exe -m pip install huggingface_hub")

    api = HfApi()
    url = api.create_repo(args.space, repo_type="space", space_sdk="gradio", space_hardware=FREE_HARDWARE,
                          private=args.private, exist_ok=True)
    ensure_cpu_basic(api, args.space)
    stale = [path for path in api.list_repo_files(args.space, repo_type="space") if path not in KEEP_ON_SPACE]
    with tempfile.TemporaryDirectory(prefix="careercrew-deploy-") as folder:
        stage(files, Path(folder))
        # delete_patterns: every old file goes, except those re-uploaded in this same commit
        api.upload_folder(folder_path=folder, repo_id=args.space, repo_type="space",
                          delete_patterns=stale or None, commit_message="Deploy CareerCrew web app")

    owner, name = args.space.split("/", 1)
    print(f"\nUploaded. The Space builds now (a few minutes): {url}")
    print(f"App URL once it runs: https://{owner.lower()}-{name.lower().replace('_', '-')}.hf.space/")
    print("First time only: Space Settings -> Variables and secrets -> New secret GROQ_API_KEY")


if __name__ == "__main__":
    main()
