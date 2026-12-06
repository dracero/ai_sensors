"""
Gemini model configuration and automatic API key rotation.

Reads comma-separated keys from GEMINI_API_KEY
and GEMINI_MODEL from .env, ensuring a single active key is exposed to google-genai
and rotating to the next key when quota/rate-limit errors occur.
"""

import os
import threading
from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEMINI_MODEL = "gemini-3.6-flash"

_lock = threading.Lock()
_api_keys: list[str] = []
_current_index = 0


def _load_keys() -> list[str]:
    """Parse comma-separated API keys from GEMINI_API_KEY."""
    raw = os.getenv("GEMINI_API_KEY") or ""
    return [k.strip() for k in raw.split(",") if k.strip()]


def init_api_keys() -> bool:
    """Initialize the active API key in os.environ. Returns True if at least one key exists."""
    global _api_keys, _current_index
    with _lock:
        if not _api_keys:
            _api_keys = _load_keys()
            _current_index = 0
        if not _api_keys:
            return False
        active_key = _api_keys[_current_index]
        os.environ["GEMINI_API_KEY"] = active_key
        os.environ.pop("GOOGLE_API_KEY", None)
        return True


def get_gemini_model() -> str:
    """Return the configured Gemini model name."""
    return os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL


def get_key_count() -> int:
    """Return the number of configured API keys."""
    with _lock:
        if not _api_keys:
            return len(_load_keys())
        return len(_api_keys)


def get_current_key_index() -> int:
    """Return the 0-based index of the currently active API key."""
    with _lock:
        return _current_index


def is_quota_error(exc: Exception) -> bool:
    """Return True if the exception indicates an exhausted quota or rate limit."""
    text = f"{type(exc).__name__}: {exc}".lower()
    if exc.__cause__:
        text += f" {exc.__cause__}".lower()
    markers = ("429", "503", "resource_exhausted", "unavailable", "quota", "rate limit", "too many requests")
    return any(m in text for m in markers)


def rotate_api_key(agents: list | None = None) -> int | None:
    """
    Rotate to the next API key and clear cached api_client instances on the given agents.

    Returns the new 1-based key index, or None if rotation is not possible (< 2 keys).
    """
    global _api_keys, _current_index
    with _lock:
        if not _api_keys:
            _api_keys = _load_keys()
        if len(_api_keys) < 2:
            return None
        _current_index = (_current_index + 1) % len(_api_keys)
        new_key = _api_keys[_current_index]
        os.environ["GEMINI_API_KEY"] = new_key
        os.environ.pop("GOOGLE_API_KEY", None)
        new_num = _current_index + 1

    if agents:
        for agent in agents:
            try:
                model = getattr(agent, "canonical_model", None)
                if model is not None and hasattr(model, "__dict__"):
                    model.__dict__.pop("api_client", None)
            except Exception:
                pass

    return new_num


# Ensure a single active key is set as soon as this module is imported
init_api_keys()
