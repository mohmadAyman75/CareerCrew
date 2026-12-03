"""
settings.py  —  reads configs/profile.yaml (+ the session limits in configs/settings.yaml) once (same convention as agents/supervisor/checks.py).
"""

from config import load_settings, load_yaml

SETTINGS = load_yaml("profile.yaml")

# The Supervisor asks the user to confirm the CV below this confidence.
MIN_PARSE_CONFIDENCE: float = load_settings("session")["min_parse_confidence"]
