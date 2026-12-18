"""Known copies of the rules shared across surfaces.

Each consolidation removes its former implementations and lowers the row's ceiling.
A location names a definition in production code, including type aliases and constants.
"""

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Rule:
    name: str
    owner: str
    ceiling: int
    copies: tuple[str, ...]


_RULES = (
    Rule(
        "absent readings",
        "dfo_data_tools.indexes.code_index.views.members:absent_readings",
        3,
        (
            "search.engine.options.population:_absent_readings",
            "dfo_apis.search.retrieval.plans.read_plan:absent_readings",
            "dfo_apis.datasets.identities.adapter:_absent_readings",
        ),
    ),
    Rule(
        "year window",
        "dfo_apis.search.models.terms.grammar:in_window",
        1,
        ("dfo_data_tools.materialise.vocabulary.window:election_window",),
    ),
    Rule(
        "five-tuple type",
        "dfo_data_tools.indexes.statvar_members.types:FiveTuple",
        2,
        (
            "dfo_apis.search.families.series.facts:FiveTuple",
            "dfo_data_tools.indexes.code_index.exchange.export_statvars:_FiveTuple",
        ),
    ),
    Rule(
        "facet election",
        "dfo_data_tools.materialise.facets.group_facets:elect_group",
        2,
        (
            "dfo_apis.search.retrieval.plans.facet_election:rank_role_candidates",
            "dfo_apis.search.families.values.bound_values:elect_five_tuple_family",
        ),
    ),
    Rule(
        "withheld recent years",
        "dfo_data_tools.indexes.source_facts.held_back:held_back",
        3,
        (
            "dfo_apis.search.retrieval.plans.held_back:held_runs",
            "dfo_apis.datasets.versions.manifests.coverage:held_back_coverage",
            "dfo_data_tools.materialise.facets.held_runs:read_runs",
        ),
    ),
    Rule(
        "identity role keys",
        "dfo_apis.search.models.terms.identity:_IDENTITY_ENTITY_ROLE_KEYS",
        1,
        ("dfo_data_tools.materialise.rates.recipes:SpecRole",),
    ),
    Rule(
        "representation validators",
        "dfo_data_tools.platform.web.static_response:_strong_etag",
        3,
        (
            "dfo_apis.datasets.doors.headers:head_answer_etag",
            "dfo_apis.v2.caching:strong_etag",
            "dfo_apis.presentation.shares.door:_slot_etag",
        ),
    ),
    Rule(
        "caller class",
        "dfo_apis.datasets.admission.ledger:CallerClass",
        3,
        (
            "dfo_apis.datasets.admission.admission:bounded_materialise_slot",
            "dfo_apis.datasets.admission.background_admission:HeadroomSemaphore",
            "dfo_apis.datasets.admission.door_executor:ClassSeats",
        ),
    ),
    Rule(
        "capability refusal exemplars",
        "dfo_data_tools.platform.web.version:_render_body_exemplars",
        4,
        (
            "dfo_apis.datasets.wire.version:_render_body_exemplars",
            "dfo_apis.graph.capability.version:_render_body_exemplars",
            "dfo_apis.presentation.version:render_refusal_exemplars",
            "dfo_apis.skills.version:_render_body_exemplars",
        ),
    ),
)


def _definitions(module: str) -> set[str]:
    root = _ROOT / "packages/dfo-data-tools" if module.startswith("dfo_data_tools.") else _ROOT
    path = (root / "src").joinpath(*module.split(".")).with_suffix(".py")
    names = set()
    for node in ast.parse(path.read_bytes(), filename=str(path)).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.TypeAlias) and isinstance(node.name, ast.Name):
            names.add(node.name.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names.add(node.target.id)
        elif isinstance(node, ast.Assign):
            names.update(target.id for target in node.targets if isinstance(target, ast.Name))
    return names


@pytest.mark.parametrize("rule", _RULES, ids=lambda rule: rule.name)
def test_rule_definitions(rule: Rule):
    assert len(rule.copies) == rule.ceiling, "Lower the ceiling when removing a copy"
    locations = (rule.owner, *rule.copies)
    assert len(set(locations)) == len(locations)
    for location in locations:
        module, symbol = location.split(":")
        assert symbol in _definitions(module), location


@pytest.mark.parametrize(
    ("rule_name", "symbol"),
    [
        ("five-tuple type", "FiveTuple"),
        ("absent readings", "absent_readings"),
        ("representation validators", "strong_etag"),
    ],
)
def test_named_rule_implementations(rule_name: str, symbol: str):
    """Catch new local implementations even when the inventory was left unchanged."""
    rule = next(rule for rule in _RULES if rule.name == rule_name)
    expected = {
        location
        for location in (rule.owner, *rule.copies)
        if location.split(":")[1].lstrip("_") == symbol
    }
    found = set()
    for root in (_ROOT / "src", _ROOT / "packages/dfo-data-tools/src"):
        for path in root.rglob("*.py"):
            if symbol.encode() not in path.read_bytes():
                continue
            module = ".".join(path.relative_to(root).with_suffix("").parts)
            for name in _definitions(module):
                if name.lstrip("_") == symbol:
                    found.add(f"{module}:{name}")
    assert found == expected
