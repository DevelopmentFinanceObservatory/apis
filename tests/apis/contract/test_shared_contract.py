"""Shared registry, package, and frame rules of the client contract."""

import tomllib
from pathlib import Path

import pytest
from dfo_client_contract import actions, rule
from dfo_spec_kit.registry import REGISTRY

from dfo_apis.datasets.analysis.recipes.root_options import RootRendering
from dfo_apis.datasets.analysis.runner.requests import _RefRendering
from dfo_apis.datasets.models.options import MintOptions
from dfo_data_tools.platform.vocabulary.roles import ROLE_AXES

_PYPROJECT = Path(__file__).resolve().parents[3] / "pyproject.toml"


@pytest.mark.parametrize("model", [MintOptions, RootRendering, _RefRendering])
@pytest.mark.parametrize("cut", [{"party_totals": False}, {"without_party_totals": True}])
def test_rendering_defaults_preserve_the_callers_cut(model, cut):
    properties = model.model_json_schema()["properties"]
    for key in ("party_totals", "without_party_totals"):
        assert properties[key]["type"] == "boolean"
        assert "default" not in properties[key]
    defaults = {k: v["default"] for k, v in properties.items() if "default" in v}
    assert model.model_validate({**defaults, **cut}).without_party_totals is True


def test_every_action_names_an_active_registry_code():
    codes = [row["code"] for row in actions()["codes"]]
    assert codes
    assert [
        code for code in codes if code not in REGISTRY or REGISTRY[code].lifecycle != "active"
    ] == []


def test_spec_kit_dependencies_are_workspace_members():
    sources = tomllib.loads(_PYPROJECT.read_text())["tool"]["uv"]["sources"]
    for name in (
        "dfo-spec-kit",
        "dfo-spec-kit-client-contract",
        "dfo-spec-kit-components",
        "dfo-spec-kit-descriptions",
        "dfo-spec-kit-frame-grammar",
        "dfo-spec-kit-provenance-docs",
    ):
        assert sources[name] == {"workspace": True}


def test_the_role_keys_columns_are_the_role_axes():
    """The client contract's frame party columns of each role key are the columns `ROLE_AXES`
    maps to a caller key: the same columns, each under the same key."""
    assert rule("role-keys")["columns"] == ROLE_AXES
