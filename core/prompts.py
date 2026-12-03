"""
prompts.py  —  SHARED: read an agent's prompt files (agents/<name>/prompts/*.md).
"""

from pathlib import Path


def read_prompt(prompts_dir: Path, name: str) -> str:
    """Return the text of prompts_dir/name (UTF-8). Raise a clear error if it is missing."""
    path = Path(prompts_dir) / name
    if not path.is_file():
        raise FileNotFoundError(f"Prompt file not found: {path}")
    return path.read_text(encoding="utf-8")
