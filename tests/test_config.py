"""Reading the configuration and the --override values."""

from __future__ import annotations

import json

import pytest

from locoflow.config import load_config, parse_override


def has_comment_keys(value) -> bool:
    if isinstance(value, dict):
        return any(
            str(key).startswith("_") or has_comment_keys(item)
            for key, item in value.items()
        )
    return False


def test_the_default_configuration_has_every_section_and_no_comments():
    config = load_config()
    for section in (
        "shape_model",
        "model",
        "loss",
        "training",
        "evaluation",
        "velocity",
        "timing",
    ):
        assert section in config
    assert "structures" not in config
    assert not has_comment_keys(config)


def test_parse_override_builds_a_nested_dictionary_with_json_values():
    overrides = parse_override(
        ["training.epochs=2", "model.disease_head=false", "loss.inv=0"]
    )
    assert overrides == {
        "training": {"epochs": 2},
        "model": {"disease_head": False},
        "loss": {"inv": 0},
    }


@pytest.mark.parametrize("item", ["training.epochs", "=3", "loss.inv=zero"])
def test_parse_override_rejects_malformed_items(item):
    with pytest.raises(ValueError):
        parse_override([item])


def test_overrides_change_only_the_named_value():
    config = load_config(overrides=parse_override(["loss.inv=0"]))
    assert config["loss"]["inv"] == 0
    assert config["loss"]["visit"] == load_config()["loss"]["visit"]


def test_an_unknown_override_key_is_an_error():
    with pytest.raises(KeyError):
        load_config(overrides=parse_override(["loss.invv=0"]))
    with pytest.raises(KeyError):
        load_config(overrides=parse_override(["los.inv=0"]))


def test_structure_entries_are_merged_and_unknown_structures_fail(tmp_path):
    raw = {
        "_comment": "top",
        "model": {"_comment": "nested", "width": 8},
        "structures": {"small": {"model": {"width": 4}}},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(raw))

    assert load_config(path)["model"] == {"width": 8}
    assert load_config(path, structure="small")["model"] == {"width": 4}
    with pytest.raises(KeyError):
        load_config(path, structure="large")
