"""Read the configuration file.

All hyperparameters live in one JSON file, configs/locoflow.json. Its shared
sections are shape_model, model, loss, training, evaluation, velocity and
timing. An optional structures section can change shared values for one
anatomical structure. Keys that start with an underscore are comments and are
removed when the file is read.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "locoflow.json"


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of base with override merged in, recursively."""
    output = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(output.get(key), dict):
            output[key] = deep_merge(output[key], value)
        else:
            output[key] = copy.deepcopy(value)
    return output


def strip_comments(value: Any) -> Any:
    """Remove every key that starts with an underscore, at any depth."""
    if isinstance(value, dict):
        return {
            key: strip_comments(item)
            for key, item in value.items()
            if not str(key).startswith("_")
        }
    return value


def check_override_keys(
    config: dict[str, Any], overrides: dict[str, Any], prefix: str = ""
) -> None:
    """Raise a KeyError if an override names a key the configuration lacks.

    Without this check a typo such as loss.invv=0 would add a new key, and the
    run would silently train with the original value.
    """
    for key, value in overrides.items():
        name = f"{prefix}{key}"
        if key not in config:
            known = ", ".join(sorted(config))
            raise KeyError(f"unknown configuration key {name!r}. Known keys: {known}")
        if isinstance(value, dict):
            if not isinstance(config[key], dict):
                raise KeyError(f"{name!r} is a value, not a section")
            check_override_keys(config[key], value, prefix=f"{name}.")


def load_config(
    path: str | Path | None = None,
    structure: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Load the configuration for one structure.

    The shared values come first. The entries of the chosen structure are
    merged over them, and the overrides are merged last.
    """
    raw = json.loads(Path(path or DEFAULT_CONFIG).read_text(encoding="utf-8"))
    raw = strip_comments(raw)
    structures = raw.pop("structures", {})
    config = raw

    if structure is not None:
        if structure not in structures:
            known = ", ".join(sorted(structures))
            raise KeyError(f"unknown structure {structure!r}. Known: {known}")
        config = deep_merge(config, structures[structure])

    if overrides:
        check_override_keys(config, overrides)
        config = deep_merge(config, overrides)
    return config


def parse_override(items: list[str]) -> dict[str, Any]:
    """Turn strings such as "training.epochs=2" into a nested dictionary.

    The part after the equals sign is parsed as JSON, so numbers, true, false
    and null keep their type.
    """
    output: dict[str, Any] = {}
    for item in items:
        key, equals, raw = item.partition("=")
        if not equals or not key:
            raise ValueError(
                f"an override needs the form section.key=value, got {item!r}"
            )

        try:
            value = json.loads(raw)
        except json.JSONDecodeError as error:
            raise ValueError(f"the value of {item!r} is not valid JSON") from error

        node = output
        *parents, leaf = key.split(".")
        for name in parents:
            node = node.setdefault(name, {})
        node[leaf] = value
    return output
