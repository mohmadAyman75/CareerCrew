"""
settings.py  —  reads configs/profile.yaml once (same convention as agents/supervisor/checks.py).
"""

from config import load_yaml

SETTINGS = load_yaml("profile.yaml")
SUPERVISOR = load_yaml("supervisor.yaml")

# The Supervisor asks the user to confirm the CV below this confidence.
MIN_PARSE_CONFIDENCE: float = SUPERVISOR["min_parse_confidence"]
