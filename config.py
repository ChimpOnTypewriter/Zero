"""Central runtime configuration for Zero.

Values are loaded from ``config.json`` by default. Set ``ZERO_CONFIG`` to use
another file. Relative filesystem paths are resolved from the project root.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = Path(os.environ.get("ZERO_CONFIG", PROJECT_ROOT / "config.json")).expanduser().resolve()


@lru_cache(maxsize=1)
def load_config() -> dict[str, Any]:
    with CONFIG_PATH.expanduser().open("r", encoding="utf-8") as stream:
        return json.load(stream)


def get(key: str, default: Any = None) -> Any:
    value: Any = load_config()
    for part in key.split("."):
        if not isinstance(value, dict) or part not in value:
            return default
        value = value[part]
    return value


def path(key: str, default: str | Path | None = None) -> Path:
    value = get(key, default)
    if value is None:
        raise KeyError(f"missing configured path: {key}")
    result = Path(value).expanduser()
    if result.is_absolute():
        return result
    configured_root = Path(get("installation.project_root", ".")).expanduser()
    if not configured_root.is_absolute():
        configured_root = CONFIG_PATH.parent / configured_root
    return configured_root.resolve() / result
