"""Configurazione dei modelli OpenAI, riletta a ogni richiesta."""
from pathlib import Path
import logging
import os
import tomllib

logger = logging.getLogger("quiznova.ai_config")
DEFAULT_MODELS = {"quiz_model": "gpt-5.4", "explain_model": "gpt-4o-mini"}


def prompt_search_paths():
    override = os.environ.get("QUIZNOVA_PROMPT_FILE")
    return ([Path(override).expanduser()] if override else []) + [
        Path.home() / ".quiznova" / "prompts.toml",
        Path(__file__).resolve().parent / "prompts.toml",
    ]


def get_model(key: str) -> str:
    default = DEFAULT_MODELS[key]
    for path in prompt_search_paths():
        if not path.exists():
            continue
        try:
            data = tomllib.loads(path.read_text(encoding="utf-8"))
            value = data.get("openai", {}).get(key, default)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Modello non valido: {key}")
            return value.strip()
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            logger.warning("Configurazione AI non valida in %s: %s. Uso %s", path, exc, default)
            return default
    return default
