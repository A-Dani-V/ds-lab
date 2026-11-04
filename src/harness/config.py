"""Repository paths, and settings read from environment variables or a ``.env`` file (see ``.env.example``)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

#: Repository root and its git-ignored data folder (exams in ``exams/``, knowledge bases in ``knowledge_base/``).
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "Data"

#: OpenAI-compatible endpoint of the Swiss AI research serving platform.
DEFAULT_BASE_URL = "https://api.swissai.svc.cscs.ch/v1"

#: Default model for ``harness ask``. The available set changes over time; run ``harness models``.
DEFAULT_MODEL = "CSCS-Inference/swiss-ai/Apertus-v1.5-70B"


@dataclass(frozen=True)
class Settings:
    """Connection settings: Swiss AI API key (``sk-rc-...``), endpoint URL and model id."""

    api_key: str
    base_url: str = DEFAULT_BASE_URL
    model: str = DEFAULT_MODEL

    @classmethod
    def from_env(cls) -> Settings:
        """Build settings from the environment; exit with an error message if ``SWISSAI_API_KEY`` is missing."""
        load_dotenv()
        api_key = os.getenv("SWISSAI_API_KEY")
        if not api_key:
            raise SystemExit("error: SWISSAI_API_KEY is not set. Copy .env.example to .env and add your key.")
        return cls(
            api_key=api_key,
            base_url=os.getenv("SWISSAI_BASE_URL", DEFAULT_BASE_URL),
            model=os.getenv("HARNESS_MODEL", DEFAULT_MODEL),
        )
