"""Perturbation tests verify which inputs affect the graph capability token."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest

from dfo_apis.graph.capability import version
from dfo_apis.graph.capability.capabilities import DataBuilds, build_capabilities
from dfo_apis.graph.capability.codes import GRAPH_CODE_CATALOGUE
from dfo_apis.graph.capability.json_schema import served_wire_schemas

pytestmark = pytest.mark.usefixtures("_register_dfo_graph_pack")


def _baseline_capability_document() -> dict:
    return build_capabilities(
        capability_version=version._EXEMPLAR_CAPABILITY_VERSION,
        build=version._EXEMPLAR_BUILD,
    ).model_dump(mode="json")


class TestPerturbationsMoveTheToken:
    def test_node_pool_size_change_moves_the_token(self):
        baseline = version._compute_graph_capability_version()
        perturbed_document = _baseline_capability_document()
        perturbed_document["caps"]["node_pool_size"] += 1

        perturbed = version._compute_graph_capability_version(
            capability_document=perturbed_document
        )

        assert perturbed != baseline

    def test_resolve_timeout_seconds_change_moves_the_token(self):
        baseline = version._compute_graph_capability_version()
        perturbed_document = _baseline_capability_document()
        perturbed_document["caps"]["resolve_timeout_seconds"] += 1

        perturbed = version._compute_graph_capability_version(
            capability_document=perturbed_document
        )

        assert perturbed != baseline

    def test_node_timeout_seconds_change_moves_the_token(self):
        baseline = version._compute_graph_capability_version()
        perturbed_document = _baseline_capability_document()
        perturbed_document["caps"]["node_timeout_seconds"] += 1

        perturbed = version._compute_graph_capability_version(
            capability_document=perturbed_document
        )

        assert perturbed != baseline

    def test_max_dcid_chars_change_moves_the_token(self):
        baseline = version._compute_graph_capability_version()
        perturbed_document = _baseline_capability_document()
        perturbed_document["caps"]["max_dcid_chars"] += 1

        perturbed = version._compute_graph_capability_version(
            capability_document=perturbed_document
        )

        assert perturbed != baseline

    def test_door_liveness_flip_moves_the_token(self):
        baseline = version._compute_graph_capability_version()
        perturbed_document = _baseline_capability_document()
        perturbed_document["doors"][0]["live"] = False

        perturbed = version._compute_graph_capability_version(
            capability_document=perturbed_document
        )

        assert perturbed != baseline

    def test_code_catalogue_title_change_moves_the_token(self):
        baseline = version._compute_graph_capability_version()
        code, (title, detail) = next(iter(sorted(GRAPH_CODE_CATALOGUE.items())))
        mutated_catalogue = dict(GRAPH_CODE_CATALOGUE)
        mutated_catalogue[code] = (title + " (mutated)", detail)

        perturbed = version._compute_graph_capability_version(code_catalogue=mutated_catalogue)

        assert perturbed != baseline

    def test_wire_schema_property_change_moves_the_token(self):
        baseline = version._compute_graph_capability_version()
        mutated_schemas = served_wire_schemas()
        mutated_schemas["health_response"] = {
            **mutated_schemas["health_response"],
            "title": mutated_schemas["health_response"].get("title", ""),
            "required": [*mutated_schemas["health_response"].get("required", []), "mutated"],
        }

        perturbed = version._compute_graph_capability_version(wire_schemas=mutated_schemas)

        assert perturbed != baseline

    def test_source_catalogue_response_schema_change_moves_the_token(self):
        """`SourceCatalogue` is the sixth hashed wire schema; changing only
        its schema must move the token.
        """
        baseline = version._compute_graph_capability_version()
        mutated_schemas = served_wire_schemas()
        mutated_schemas["source_catalogue_response"] = {
            **mutated_schemas["source_catalogue_response"],
            "title": mutated_schemas["source_catalogue_response"].get("title", ""),
            "required": [
                *mutated_schemas["source_catalogue_response"].get("required", []),
                "mutated",
            ],
        }

        perturbed = version._compute_graph_capability_version(wire_schemas=mutated_schemas)

        assert perturbed != baseline

    def test_retyping_the_statvar_description_field_moves_the_token(self):
        """`StatVarNode.description` is a served field, so its type is hashed even though
        `description` is also an annotation keyword."""
        baseline = version._compute_graph_capability_version()
        mutated_schemas = served_wire_schemas()
        statvar = mutated_schemas["node_response"]["$defs"]["StatVarNode"]
        statvar["properties"]["description"] = {"type": "integer"}

        perturbed = version._compute_graph_capability_version(wire_schemas=mutated_schemas)

        assert perturbed != baseline

    def test_batch_response_schema_change_moves_the_token(self):
        baseline = version._compute_graph_capability_version()
        mutated_schemas = served_wire_schemas()
        mutated_schemas["nodes_response"]["required"] = ["nodes", "mutated"]

        perturbed = version._compute_graph_capability_version(wire_schemas=mutated_schemas)

        assert perturbed != baseline

    def test_wire_schema_addition_moves_the_token(self):
        baseline = version._compute_graph_capability_version()
        mutated_schemas = served_wire_schemas()
        mutated_schemas["extra_schema"] = {"type": "object"}

        perturbed = version._compute_graph_capability_version(wire_schemas=mutated_schemas)

        assert perturbed != baseline


class TestNonPerturbationsDoNotMoveTheToken:
    def test_wire_schema_description_edit_does_not_move_the_token(self):
        baseline = version._compute_graph_capability_version()
        mutated_schemas = served_wire_schemas()
        # Mutate a description -- stripped before hashing
        # (strip_schema_annotations), so this must be a no-op on the token.
        mutated_schemas["health_response"] = {
            **mutated_schemas["health_response"],
            "description": "a reworded, purely cosmetic description",
        }

        unchanged = version._compute_graph_capability_version(wire_schemas=mutated_schemas)

        assert unchanged == baseline

    @pytest.mark.parametrize(
        ("build_b", "data_builds_b"),
        [
            ("build-B", None),
            (
                "build-A",
                DataBuilds(
                    graph_generation="gen-B",
                    origin_catalogue="catalogue-B",
                    coverage_index="coverage-B",
                    code_index="code-B",
                ),
            ),
        ],
        ids=["build", "data_builds"],
    )
    def test_build_id_change_does_not_move_the_token(
        self, build_b: str, data_builds_b: DataBuilds | None
    ):
        document_a = build_capabilities(
            capability_version="graph_whatever", build="build-A"
        ).model_dump(mode="json")
        document_b = build_capabilities(
            capability_version="graph_whatever", build=build_b, data_builds=data_builds_b
        ).model_dump(mode="json")

        token_a = version._compute_graph_capability_version(capability_document=document_a)
        token_b = version._compute_graph_capability_version(capability_document=document_b)

        assert token_a == token_b


def test_graph_capability_version_is_graph_prefixed_and_deterministic():
    assert version.GRAPH_CAPABILITY_VERSION.startswith("graph_")
    assert version._compute_graph_capability_version() == version.GRAPH_CAPABILITY_VERSION


def test_graph_capability_version_is_stable_across_process_runs():
    """The token is deterministic across subprocesses with hash seeds 1 and 2."""
    code = "from dfo_apis.graph.capability.version import GRAPH_CAPABILITY_VERSION as v\nprint(v)\n"
    first = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": "1"},
    )
    second = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONHASHSEED": "2"},
    )
    assert first.returncode == 0, first.stderr
    assert second.returncode == 0, second.stderr
    assert first.stdout.strip() == second.stdout.strip()
