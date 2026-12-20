"""Configuration, paths and logging shared by every step."""

from __future__ import annotations

import logging
import os
from datetime import date
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "config.yaml"
RULES_FILE = ROOT / "configs" / "kyc_rules.yaml"


ENV_OVERRIDES = {"KYC_LLM_BASE_URL": "base_url", "KYC_LLM_MODEL": "model"}


def load_config(path: str | Path | None = None) -> dict:
    """Read the YAML configuration. KYC_LLM_BASE_URL and KYC_LLM_MODEL override the model server
    (used by deploy/docker-compose.yml to point the app at the Ollama container)."""
    with open(path or DEFAULT_CONFIG) as f:
        cfg = yaml.safe_load(f)
    for var, key in ENV_OVERRIDES.items():
        if os.environ.get(var):
            cfg["llm"][key] = os.environ[var]
    return cfg


def load_rules(path: str | Path | None = None) -> dict:
    """The KYC rule catalogue: each rule with its severity and its public source."""
    with open(path or RULES_FILE) as f:
        return yaml.safe_load(f)


def get_paths(cfg: dict) -> dict[str, Path]:
    """Absolute paths of the config. Folders are created if missing; ``*_db`` and files are not."""
    paths = {}
    for name, rel in cfg["paths"].items():
        path = ROOT / rel
        if path.suffix:
            path.parent.mkdir(parents=True, exist_ok=True)
        else:
            path.mkdir(parents=True, exist_ok=True)
        paths[name] = path
    return paths


def onboarding_date(cfg: dict) -> date:
    """The 'today' of every KYC case: expiry and recency of documents are judged on it."""
    value = cfg["kyc"]["onboarding_date"]
    return value if isinstance(value, date) else date.fromisoformat(str(value))


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S"
    )
    for noisy in ("httpx", "httpx2", "RapidOCR", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
