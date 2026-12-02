"""`ExecutionIdentity`: the engine-binding third of a toolkit result's identity."""

from __future__ import annotations

import re

import pytest
from dfo_frame_grammar import FRAME_GRAMMAR_VERSION

from dfo_analysis_engine import execution_identity
from dfo_analysis_engine.execution_identity import (
    ENGINE_VERSION,
    REDUCTION_POLICY_VERSION,
    ExecutionIdentity,
    current_execution_identity,
)


def test_current_execution_identity_reads_the_frame_grammar_version_live() -> None:
    identity = current_execution_identity()
    assert identity.frame_grammar_version == FRAME_GRAMMAR_VERSION


def test_current_execution_identity_echoes_the_modules_own_version_constants() -> None:
    """Asserts shape (a dotted version string) and agreement with the module's
    own constants, not a hardcoded literal -- so this test never needs
    editing the next time `ENGINE_VERSION`/`REDUCTION_POLICY_VERSION` moves.
    """
    identity = current_execution_identity()
    assert identity.engine_version == ENGINE_VERSION
    assert re.fullmatch(r"\d+\.\d+\.\d+", identity.engine_version)
    assert identity.reduction_policy_version == REDUCTION_POLICY_VERSION
    assert re.fullmatch(r"\d+\.\d+\.\d+", identity.reduction_policy_version)


def test_canonical_string_is_pipe_joined_in_field_order() -> None:
    identity = ExecutionIdentity(
        engine_version="0.1.0", frame_grammar_version="1.0.0", reduction_policy_version="0.2.0"
    )
    assert identity.canonical_string() == "0.1.0|1.0.0|0.2.0"


def test_execution_identity_is_frozen() -> None:
    identity = current_execution_identity()
    with pytest.raises(Exception, match="cannot assign"):
        identity.engine_version = "9.9.9"  # type: ignore[misc]


@pytest.mark.parametrize(
    ("verbs", "engine_version"),
    [
        ((), ENGINE_VERSION),
        (("rank", "aggregate"), ENGINE_VERSION),
        (("rank", "growth", "growth"), f"{ENGINE_VERSION}+growth-1"),
        (("share_of", "growth", "rank"), f"{ENGINE_VERSION}+growth-1.share-of-2"),
    ],
    ids=["engine", "unversioned-verbs", "growth", "two-verbs"],
)
def test_a_tree_states_each_versioned_verb_as_one_build_identifier(
    monkeypatch: pytest.MonkeyPatch, verbs: tuple[str, ...], engine_version: str
) -> None:
    """Each verb at a non-zero output version is one semver build identifier, `_` written
    `-`, in name order."""
    monkeypatch.setattr(execution_identity, "VERB_OUTPUT_VERSIONS", {"growth": 1, "share_of": 2})

    identity = current_execution_identity(verbs=verbs)

    assert identity.engine_version == engine_version
    assert re.fullmatch(
        r"\d+\.\d+\.\d+(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?", identity.engine_version
    )


def test_the_running_engine_versions_compare_and_growth_in_verb_name_order() -> None:
    """`compare` 1: a difference of per-cent values is in `PercentagePoints`. `growth` 1: a
    relative change is in per cent under `PercentChange`."""
    identity = current_execution_identity(verbs=("growth", "rank", "compare"))

    assert identity.engine_version == f"{ENGINE_VERSION}+compare-1.growth-1"
