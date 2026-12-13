"""Settings in one place: file paths, model names from env vars, YAML configs."""
import os
from functools import lru_cache
from pathlib import Path

import yaml

APP_DIR = Path(__file__).resolve().parent
BACKEND_DIR = APP_DIR.parent
CONFIG_DIR = BACKEND_DIR / "config"
DATA_DIR = BACKEND_DIR / "data"
FRONTEND_DIR = BACKEND_DIR.parent / "frontend"

DB_PATH = Path(os.getenv("DB_PATH", DATA_DIR / "precomputed.db"))
CLIP_PATH = DATA_DIR / "sample_clip.mp4"            # put a real clip here (optional)
SYNTHETIC_CLIP_PATH = DATA_DIR / "synthetic_clip.mp4"  # generated test clip, used when there is no real one
FRAMES_DIR = DATA_DIR / "frames"          # 1 fps JPEGs sampled from the clip
PROMPTS_DIR = DATA_DIR / "prompts"

# Model names come from env vars, never hardcoded in the logic.
VISION_MODEL = os.getenv("VISION_MODEL", "gpt-4o-mini")
VISION_MODEL_LARGE = os.getenv("VISION_MODEL_LARGE", "gpt-4o")   # experiment (e)
CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL = os.getenv("EMBED_MODEL", "text-embedding-3-small")
PROMPT_VERSION = os.getenv("PROMPT_VERSION", "v1")


def openai_key() -> str | None:
    """The key stays server-side. Returns None when we must use fallbacks."""
    if os.getenv("OFFLINE", "0") == "1":
        return None
    return os.getenv("OPENAI_API_KEY") or None


@lru_cache
def site() -> dict:
    return yaml.safe_load((CONFIG_DIR / "site.yaml").read_text())


@lru_cache
def rules() -> dict:
    return yaml.safe_load((CONFIG_DIR / "rules.yaml").read_text())["rules"]


def zone_label(zone_id: str | None) -> str:
    if not zone_id:
        return "unknown zone"
    z = site()["zones"].get(zone_id)
    return z["label"] if z else zone_id
