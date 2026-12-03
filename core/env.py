"""
env.py  —  SHARED: load the project's .env file once.

Always reads <project root>/.env (not "the first .env found from the current folder"),
so every agent sees the same values no matter where the program was started.
Variables that are already set (for example by Docker) are never overwritten.
"""

from config import ROOT

ENV_FILE = ROOT / ".env"
_loaded = False


def load_env() -> None:
    """Load ROOT/.env into os.environ the first time it is called. Safe to call often."""
    global _loaded
    if _loaded:
        return
    try:
        from dotenv import load_dotenv   # lazy: tests never need it
    except ImportError:
        pass
    else:
        load_dotenv(ENV_FILE)
    _loaded = True
