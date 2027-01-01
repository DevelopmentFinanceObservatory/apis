"""The `ops1` hash (`ops_`, over the expanded op-spec) and the `opcv1` token (`ocv_`).

`ocv_` is over the `ops_` id, the input content versions and the execution identity, not the rows.
Canonical bytes come from `dfo_spec_kit.identity.canonicalize` and every hash names its fields.
Arrays get an explicit sort and refuse duplicates, since JCS does not sort arrays.

`ocv_` is unique only within one `run.policy.Policy`, which is not part of it: the same call under
another policy can give other rows under the same `ocv_`.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from itertools import pairwise
from typing import Any

from dfo_spec_kit.identity import canonicalize

from dfo_analysis_engine.identity.execution_identity import ExecutionIdentity
from dfo_analysis_engine.spec.hashed_fields import revision_content
from dfo_analysis_engine.spec.op_spec import (
    AggregateOpSpec,
    CompareOpSpec,
    FilterOpSpec,
    GrowthOpSpec,
    JoinOpSpec,
    QuotientOfOpSpec,
    RankOpSpec,
    ShareOfOpSpec,
    SumOfOpSpec,
)

OpSpecVariant = (
    AggregateOpSpec
    | CompareOpSpec
    | GrowthOpSpec
    | RankOpSpec
    | ShareOfOpSpec
    | JoinOpSpec
    | FilterOpSpec
    | SumOfOpSpec
    | QuotientOfOpSpec
)

OP_SPEC_IDENTITY_VERSION = "ops1"
OP_SPEC_HASH_PREFIX = "ops_"
OP_SPEC_HASH_PATTERN = re.compile(rf"^{OP_SPEC_HASH_PREFIX}[0-9a-f]{{32}}$")

TOOLKIT_CONTENT_VERSION_IDENTITY_VERSION = "opcv1"
TOOLKIT_CONTENT_VERSION_PREFIX = "ocv_"
TOOLKIT_CONTENT_VERSION_PATTERN = re.compile(rf"^{TOOLKIT_CONTENT_VERSION_PREFIX}[0-9a-f]{{32}}$")

# The format of an input `content_version`, that of frame-grammar's `cv2` family.
_INPUT_CONTENT_VERSION_PATTERN = re.compile(r"^cv_[0-9a-f]{32}$")

_DIGEST_HEX_LENGTH = 32


class OpSpecIdentityError(ValueError):
    """`category` is a stable string for callers to branch on."""

    def __init__(self, category: str, message: str) -> None:
        self.category = category
        super().__init__(message)


def sorted_unique_strings(items: Iterable[str], *, description: str) -> list[str]:
    """NFC-normalise, sort by code point and refuse a duplicate, which is contradictory input."""
    normalised = [unicodedata.normalize("NFC", item) for item in items]
    ordered = sorted(normalised)
    for previous, current in pairwise(ordered):
        if previous == current:
            raise OpSpecIdentityError(
                "duplicate_member", f"duplicate entry in {description}: {current!r}"
            )
    return ordered


def sorted_unique_predicates(predicates: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalise each predicate's arrays, then sort by canonical bytes, refusing a duplicate."""
    normalised: list[dict[str, Any]] = []
    for predicate in predicates:
        entry = dict(predicate)
        if entry.get("kind") == "category_match":
            entry["values"] = sorted_unique_strings(entry["values"], description="predicate values")
        normalised.append(entry)

    keyed = sorted(((canonicalize(entry), entry) for entry in normalised), key=lambda kv: kv[0])
    result: list[dict[str, Any]] = []
    previous_key: bytes | None = None
    for key, entry in keyed:
        if key == previous_key:
            raise OpSpecIdentityError("duplicate_member", f"duplicate predicate: {entry!r}")
        previous_key = key
        result.append(entry)
    return result


def _normalise_frame_ref(frame_ref: object) -> object:
    if isinstance(frame_ref, Mapping):
        return {
            key: unicodedata.normalize("NFC", value) if isinstance(value, str) else value
            for key, value in frame_ref.items()
        }
    raise OpSpecIdentityError("schema_violation", f"unexpected frame_ref shape: {frame_ref!r}")


def _normalise_parameters(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """Sort and deduplicate the named array parameters.

    Sorting `numerator_by` keeps its pairing with `denominator_by`, which goes by column names.
    """
    normalised = dict(parameters)
    if "group_by" in normalised:
        normalised["group_by"] = sorted_unique_strings(
            normalised["group_by"], description="group_by"
        )
    if "entity_by" in normalised:
        normalised["entity_by"] = sorted_unique_strings(
            normalised["entity_by"], description="entity_by"
        )
    if "rank_by" in normalised:
        normalised["rank_by"] = sorted_unique_strings(normalised["rank_by"], description="rank_by")
    if "partition_by" in normalised:
        normalised["partition_by"] = sorted_unique_strings(
            normalised["partition_by"], description="partition_by"
        )
    if "join_keys" in normalised:
        normalised["join_keys"] = sorted_unique_strings(
            normalised["join_keys"], description="join_keys"
        )
    if "numerator_by" in normalised:
        normalised["numerator_by"] = sorted_unique_strings(
            normalised["numerator_by"], description="numerator_by"
        )
    if "predicates" in normalised:
        normalised["predicates"] = sorted_unique_predicates(normalised["predicates"])
    return normalised


def build_op_spec_preimage(op_spec: OpSpecVariant) -> dict[str, Any]:
    """The closed `ops1` preimage document for `op_spec`.

    `HASHED_WHEN_SET` fields at their default are left out, so a parameter a verb gains leaves the
    hashes of other calls unchanged. The whole dump is safe because the schema forbids extras.
    """
    data = revision_content(op_spec)
    verb = data.pop("verb")
    frame_ref = _normalise_frame_ref(data.pop("frame_ref"))
    parameters = _normalise_parameters(data)
    return {
        "identity_version": OP_SPEC_IDENTITY_VERSION,
        "verb": verb,
        "frame_ref": frame_ref,
        "parameters": parameters,
    }


def canonicalize_op_spec(op_spec: OpSpecVariant) -> bytes:
    """The execution record stores these bytes, so a replayer need not rebuild the `OpSpec`."""
    return canonicalize(build_op_spec_preimage(op_spec))


def mint_op_spec_hash(canonical_bytes: bytes) -> str:
    digest = hashlib.sha256(canonical_bytes).hexdigest()
    return f"{OP_SPEC_HASH_PREFIX}{digest[:_DIGEST_HEX_LENGTH]}"


def op_spec_hash_for(op_spec: OpSpecVariant) -> str:
    return mint_op_spec_hash(canonicalize_op_spec(op_spec))


def recompute_op_spec_hash(canonical_bytes: bytes) -> str:
    """Hash the stored bytes, as an integrity check."""
    return mint_op_spec_hash(canonical_bytes)


def mint_toolkit_content_version(
    *,
    op_spec_hash: str,
    input_content_versions: Iterable[str],
    execution_identity: ExecutionIdentity,
) -> str:
    """Mint `ocv_`. The input versions are sorted, so their order does not change the token."""
    if not OP_SPEC_HASH_PATTERN.fullmatch(op_spec_hash):
        raise OpSpecIdentityError(
            "invalid_op_spec_hash", f"not a valid op_spec_hash: {op_spec_hash!r}"
        )
    versions = list(input_content_versions)
    for version in versions:
        if not _INPUT_CONTENT_VERSION_PATTERN.fullmatch(version):
            raise OpSpecIdentityError(
                "invalid_content_version", f"not a valid input content_version: {version!r}"
            )
    ordered_versions = sorted_unique_strings(versions, description="input_content_versions")

    preimage = {
        "identity_version": TOOLKIT_CONTENT_VERSION_IDENTITY_VERSION,
        "op_spec_hash": op_spec_hash,
        "input_content_versions": ordered_versions,
        "execution_identity": execution_identity.canonical_string(),
    }
    digest = hashlib.sha256(canonicalize(preimage)).hexdigest()
    return f"{TOOLKIT_CONTENT_VERSION_PREFIX}{digest[:_DIGEST_HEX_LENGTH]}"


def recompute_toolkit_content_version(
    *,
    op_spec_hash: str,
    input_content_versions: Iterable[str],
    execution_identity: ExecutionIdentity,
) -> str:
    """The name a replayer calls for an integrity check."""
    return mint_toolkit_content_version(
        op_spec_hash=op_spec_hash,
        input_content_versions=input_content_versions,
        execution_identity=execution_identity,
    )
