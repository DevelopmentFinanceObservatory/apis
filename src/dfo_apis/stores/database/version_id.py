"""The `cv_` id of a v2 version: `cv_` and 32 hex characters of SHA-256 over a JCS document.

The document has the dataset id, the canonical rows digest and, for a derived version, its inputs,
resolved periods and what was left out. Left-out party totals are flagged by name only, since graph
labels change. The separator `cv3` keeps a v2 id from equalling a v1 one. Bytes, labels, release and
build time are not members. `contract/vectors/version-id/` publishes vectors.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence

from dfo_spec_kit.identity import canonicalize, mint_spec_id

from dfo_data_tools.platform.vocabulary.roles import unstated_party_axes

IDENTITY_VERSION = "cv3"

HASHED_PERIODS = ("period", "rule", "from")

_DIGEST = re.compile(r"[0-9a-f]{64}")
_VERSION = re.compile(r"cv_[0-9a-f]{32}")


def base_version_id(*, dataset_id: str, rows_sha256: str) -> str:
    """Raises `ValueError` for a malformed digest or dataset id."""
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
    """`left_out` is in recorded order. Raises `ValueError` as `base_version_id` does, and for a
    non-`cv_` input.
    """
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


def party_totals(definition: bytes) -> str | None:
    """`kept`, `left_out` or None, for the totals of parties the definition opens or leaves
    unstated.
    """
    document = json.loads(definition or b"{}")
    if (stated := document.get("party_totals")) is not None:
        return stated
    return "kept" if "shape" in document and unstated_party_axes(document) else None


def other_party_totals(definition: bytes) -> str | None:
    """The dataset differing in `party_totals` alone, or None."""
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
