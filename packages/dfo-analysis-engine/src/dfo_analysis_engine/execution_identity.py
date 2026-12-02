"""The execution identity: the engine-side third of a toolkit result's identity.

`op_spec_hash` and a result's `content_version` name *what* was asked and
*what came back*; `ExecutionIdentity` names *which engine computed it* --
the toolkit's own build, the frame grammar it validated against, and the
reduction policy its arithmetic followed. Any change that could move a
computed number moves one of these three fields; a test that perturbs the
engine and watches `content_version` move confirms the binding holds.

`frame_grammar_version` is read from `dfo_frame_grammar.FRAME_GRAMMAR_VERSION`
rather than pinned here, so a frame-grammar bump is picked up automatically
instead of drifting out of sync with a hand-copied literal.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

from dfo_frame_grammar import FRAME_GRAMMAR_VERSION
from pydantic import ConfigDict
from pydantic.dataclasses import dataclass

# The engine's own version, hand-set as a literal.
ENGINE_VERSION = "0.9.1"

# Each verb's output version, 0 for a verb not listed. A verb's output version moves when
# that verb's output changes for the same inputs, so only a frame computed by that verb, or
# over one, takes a new identity, and every other frame keeps its ids. A frame whose tree
# holds a verb at a non-zero version states it in its `engine_version` as semver build
# metadata, one identifier per verb (`current_execution_identity`). `growth` 1: a relative
# change is stated in per cent under `PercentChange`, and an absolute change of a per-cent
# value under `PercentagePoints` (`unit_refs`), where 0 stated a fraction with no unit and
# kept the input's unit. `compare` 1: a difference of two per-cent values is stated under
# `PercentagePoints`, where 0 kept the sides' unit. `share_of` and `quotient_of` 1: a side in
# `PercentChange` or `PercentagePoints`, or derived from a share or a relative growth,
# refuses, where 0 computed a share of a share or of growth rates.
VERB_OUTPUT_VERSIONS: Mapping[str, int] = {
    "compare": 1,
    "growth": 1,
    "quotient_of": 1,
    "share_of": 1,
}

# The reduction policy's version -- separate from `ENGINE_VERSION` because a
# reduction policy (e.g. "skip nulls, use fsum") can change independently of
# the engine's own build. At 0.2.0: a row leaving `unit` unbound is excluded
# from every verb's own computation once it resolves to a real unit. The
# exclusion runs on `aggregate`'s unpinned path (matching what its pinned path
# already did), then extends to `rank`, `share_of`, `growth`, `join`, and
# `compare`. At 0.3.0: a running sum that overflows gives the exact total
# rounded once, and a total past the float range refuses as
# `NonFiniteAggregateResultError` (`aggregate`, `rank`),
# `ShareOfNonFiniteResultError` (`share_of`), `two_sided.NonFiniteCellError`
# with `reason="overflow"` (`quotient_of`), or a `None` pooled private value.
REDUCTION_POLICY_VERSION = "0.3.0"


@dataclass(frozen=True, kw_only=True, config=ConfigDict(extra="forbid"))
class ExecutionIdentity:
    """The engine-version binding of a toolkit result's identity.

    Frozen and closed to exactly these three fields -- nothing else describes
    "which engine computed this."
    """

    engine_version: str
    frame_grammar_version: str
    reduction_policy_version: str

    def canonical_string(self) -> str:
        """The pipe-joined form hashed into a toolkit result's `content_version`.

        A plain string, not a nested JSON object: the three fields already
        have a fixed order and none may contain a `|` (dotted/semver version
        strings only), so this is an unambiguous, order-independent-by-
        construction encoding -- simpler than asking the JCS preimage builder
        to sort or validate a fourth nested object.
        """
        return f"{self.engine_version}|{self.frame_grammar_version}|{self.reduction_policy_version}"


def recorded_output_versions(engine_version: str) -> dict[str, int]:
    """The output version of each verb an `engine_version` names in its build metadata
    (`current_execution_identity`), `-` written back as `_`; a verb it does not name read
    at 0. An identifier that is no `<verb>-<version>` pair names nothing."""
    _, _, metadata = engine_version.partition("+")
    versions: dict[str, int] = {}
    for identifier in filter(None, metadata.split(".")):
        verb, _, version = identifier.rpartition("-")
        if verb and version.isdigit():
            versions[verb.replace("-", "_")] = int(version)
    return versions


def outdated_verbs(engine_version: str, verbs: Iterable[str]) -> tuple[str, ...]:
    """The verbs of `verbs` whose current output version (`VERB_OUTPUT_VERSIONS`) is past the
    one `engine_version` records, sorted: a frame recorded under it read their output on an
    earlier scale or rule, so a saved parameter over it, such as a filter threshold, may mean
    something else now."""
    recorded = recorded_output_versions(engine_version)
    return tuple(
        sorted(
            verb for verb in set(verbs) if VERB_OUTPUT_VERSIONS.get(verb, 0) > recorded.get(verb, 0)
        )
    )


def current_execution_identity(*, verbs: Iterable[str] = ()) -> ExecutionIdentity:
    """The engine's execution identity as of this build, for a frame whose tree holds
    `verbs`. Each of them at a non-zero output version (`VERB_OUTPUT_VERSIONS`) joins
    `engine_version` as one semver build metadata identifier, the verb with `_` written `-`
    and its version after a `-`, sorted by verb name and joined by `.`: `0.9.1+growth-1` for
    a tree holding a `growth`, and `0.9.1+compare-1.growth-1` for one holding a `compare`
    and a `growth`. A tree
    holding none of them, and the engine itself (no `verbs`), read `ENGINE_VERSION`
    alone."""
    versioned = sorted(
        f"{verb.replace('_', '-')}-{VERB_OUTPUT_VERSIONS[verb]}"
        for verb in set(verbs)
        if VERB_OUTPUT_VERSIONS.get(verb, 0)
    )
    return ExecutionIdentity(
        engine_version="+".join([ENGINE_VERSION, ".".join(versioned)])
        if versioned
        else ENGINE_VERSION,
        frame_grammar_version=FRAME_GRAMMAR_VERSION,
        reduction_policy_version=REDUCTION_POLICY_VERSION,
    )
