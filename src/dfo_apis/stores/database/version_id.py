"""The `cv_` id of a v2 version: `cv_` and the first 32 hex characters of SHA-256 over a JCS
document whose `identity_version` is `cv3`.

A base version's document is `{"identity_version": "cv3", "dataset": <dataset id>, "rows_sha256":
<digest>}` (`base_version_id`). A derived version's adds `inputs`, the `cv_` of every input by input
name, and `resolved_periods`, the `period`, the `rule` and, where a `growth` states no `from`, the
`from` each such step started at, by step name, or `null` for a tree with no relative period
(`derived_version_id`). The member sets differ, so a base and a derived document never collide under
one separator. Where an input's definition leaves a party unstated and was read without the party's
group totals, the document has `party_totals` `left_out` as well, so the version never shares an id
with one computed over every row. `left_out` is no member: its labels are graph text, and a renamed
node would change the id of unchanged rows. Where a sum leaves members out, the document has
`left_out_members` too, what each member covered for each sum (`stored_facts.LeftOutFacts`).

`rows_sha256` is the SHA-256 of the canonical row bytes, the `frame1` JCS document of the rows
(`dfo_frame_grammar.stream_frame_sha256`, the digest a materialisation reports as
`frame_sha256`), nested as a digest as the v1 content version nests it. The dataset id makes a
`cv_` belong to one dataset. The domain separator `cv3` differs from the v1 family's `cv2`, so a
v2 id never equals a v1 content version minted from the same rows. The Parquet bytes, labels,
the release id and the build time are not members. `contract/vectors/version-id/` publishes
vectors of both forms.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from typing import cast

from dfo_spec_kit.identity import canonicalize, mint_spec_id

from dfo_data_tools.platform.vocabulary.roles import role_key_axis

IDENTITY_VERSION = "cv3"

# The members of a derived version's `resolved_periods` its id hashes.
HASHED_PERIODS = ("period", "rule", "from")

_DIGEST = re.compile(r"[0-9a-f]{64}")
_VERSION = re.compile(r"cv_[0-9a-f]{32}")


def base_version_id(*, dataset_id: str, rows_sha256: str) -> str:
    """The `cv_` of the base version of `dataset_id` whose canonical rows hash to
    `rows_sha256`. Raises `ValueError` for a digest that is not 64 lowercase hex characters
    or a dataset id that is not a `spec_` id."""
    return _version_id(_preimage(dataset_id=dataset_id, rows_sha256=rows_sha256))


def derived_version_id(
    *,
    dataset_id: str,
    rows_sha256: str,
    inputs: Mapping[str, str],
    resolved_periods: Mapping[str, object] | None,
    party_totals_left_out: bool = False,
    left_out: Sequence[Mapping[str, object]] = (),
) -> str:
    """The `cv_` of the derived version of `dataset_id` whose canonical rows hash to
    `rows_sha256`, built from the input versions `inputs` by input name, with the
    `HASHED_PERIODS` members of `resolved_periods`, and `party_totals_left_out` where the group
    totals of a party an input leaves unstated were not read. `left_out` are the documents of what
    each member that a sum leaves out covered, in the order they are recorded in. Raises `ValueError` as `base_version_id`
    does, and for an input that is not a `cv_` id."""
    if not inputs or any(not _VERSION.fullmatch(version) for version in inputs.values()):
        raise ValueError(f"inputs must name a cv_ version each, got {dict(inputs)!r}")
    document = _preimage(dataset_id=dataset_id, rows_sha256=rows_sha256)
    document["inputs"] = dict(inputs)
    document["resolved_periods"] = (
        None
        if resolved_periods is None
        else {key: resolved_periods[key] for key in HASHED_PERIODS if key in resolved_periods}
    )
    if party_totals_left_out:
        document["party_totals"] = "left_out"
    if left_out:
        document["left_out_members"] = [dict(each) for each in left_out]
    return _version_id(document)


def leaves_party_unstated(definition: Mapping[str, object]) -> bool:
    """Whether the public base `definition` names a statistical variable and not both of its
    parties. It can open neither, so its `party_totals` speaks of those it leaves unstated. One
    that names no role can be of a variable observed at places, which only the code index tells."""
    if "variable" not in cast("Mapping[str, object]", definition["shape"]):
        return False
    roles = cast("Mapping[str, object]", definition.get("roles") or {})
    bound = {role_key_axis(role) for role in roles} - {None}
    return not roles or len(bound) == 1


def party_totals(definition: bytes) -> str | None:
    """`kept` or `left_out`, what the canonical `definition` does with the totals of the parties it
    opens or, where it names a variable, leaves unstated. `None` where it has no such party."""
    document = json.loads(definition or b"{}")
    if (stated := document.get("party_totals")) is not None:
        return stated
    return "kept" if "shape" in document and leaves_party_unstated(document) else None


def other_party_totals(definition: bytes) -> str | None:
    """The id of the dataset whose definition differs from the canonical `definition` in its
    `party_totals` alone, or `None` when it has no party with totals (`party_totals`)."""
    other = {"kept": "left_out", "left_out": "kept"}.get(party_totals(definition) or "")
    if other is None:
        return None
    document = {**json.loads(definition), "party_totals": other}
    if other == "kept" and not document.get("open_roles"):
        del document["party_totals"]
    return mint_spec_id(canonicalize(document))


def _preimage(*, dataset_id: str, rows_sha256: str) -> dict[str, object]:
    if not _DIGEST.fullmatch(rows_sha256):
        raise ValueError(f"rows_sha256 must be 64 lowercase hex characters, got {rows_sha256!r}")
    if not dataset_id.startswith("spec_"):
        raise ValueError(f"{dataset_id!r} is not a spec_ dataset id")
    return {"identity_version": IDENTITY_VERSION, "dataset": dataset_id, "rows_sha256": rows_sha256}


def _version_id(document: dict[str, object]) -> str:
    return f"cv_{hashlib.sha256(canonicalize(document)).hexdigest()[:32]}"


__all__ = ["HASHED_PERIODS", "IDENTITY_VERSION", "base_version_id", "derived_version_id"]
