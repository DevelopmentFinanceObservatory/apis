"""The datasets of a v2 answer's search share, read from the dataset store, and the share's
payload.

A create naming `answer` (`models.SearchAnswerBody`) names every part's identity version 2
dataset, its question and, for a snapshot, the `cv_` the caller drew the part from as `version`.
`read_answer` checks the answer before any read: a snapshot part without `version` refuses 409
`version_required` (`VersionRequired`), naming the version request
(`POST /v2/datasets/{id}/versions`), and so does every `frame_unavailable` refusal of a version
here. It then reads, in one transaction, every distinct dataset's
stored definition (`datasets.spec_registry`) and:

- for a snapshot, every named version's `datasets.v2_version` row. A version that is not a
  version of its part's dataset refuses 400 `request_invalid` at the part's `version`. One
  withdrawn refuses `frame_unavailable` with cause `revoked`. One past its expiry or without a
  CSV refuses it with cause `expired`, whose remedy is the same: a new version. Whether its objects remain stored is the keep's check
  (`keeping.keep`), which refuses `expired` when one has gone. A newer version published since
  changes nothing.
- for a live share, the version a part names, checked as a snapshot's is. Otherwise it is every dataset's
  latest version, through its head, as route 6 reads it, or none when that version has expired
  or has no CSV, or the dataset has no version. A latest version that is withdrawn refuses
  `frame_unavailable` with cause `revoked`, since the share would open on the answer whose
  figures were taken down. A named version that is withdrawn, expired or without a CSV gives
  way to the latest. A part of a dataset the importer set aside (`datasets.held_id`)
  refuses (`DatasetNotCarriedOver`), since that dataset takes no new version.

A dataset the registry does not record refuses `frame_unavailable` with cause `unknown`, and a
quarantined one with cause `quarantined`. It reads the database alone: it builds nothing and
calls no model.

`answer_payload` writes the payload the website reads (`searchSharePayload.ts` and
`versionShare.ts` in dfo-website), marked `identity_version: 2`:

- `version_parts`, one per answer part in part order: the dataset id as `spec_id`, its stored
  definition as `identity`, the question as `variable_text`, and for a snapshot the part's
  version as `content_version` and `version` and its CSV digest as `artifact_digest`. A live
  part has `content_version` and `artifact_digest` null and no `version`, and opens at the
  dataset's latest version.
- `parts`, the same parts in the v1 snapshot form a reader that knows only v1 shares opens: the
  dataset id as `spec_id`, the version as `content_version` and `version`, and its CSV digest as
  `artifact_digest`. The member query the legacy engine reads (`DefinitionPlan.query`) is
  `identity`. A live share's `parts` name the version its
  part named, else the version current at creation, which the share does not keep, so they open
  until it expires. A live part whose
  dataset has no servable version, and a definition with no legacy query (a derived
  definition), have no v1 part.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from dfo_apis.presentation.shares.models import SearchAnswerBody
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.specs.definition_plan import definition_plan
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_data_tools.assembler.core.ports import FrameUnavailable
from dfo_data_tools.assembler.core.write_token import CreateRequestInvalid

__all__ = [
    "AnswerRead",
    "DatasetNotCarriedOver",
    "PartVersion",
    "VersionRequired",
    "answer_payload",
    "read_answer",
    "version_request",
]

# The `identity_version` a v2 answer's share payload states (the website's `VERSION_SHARE`).
_VERSION_SHARE = 2


def version_request(dataset_id: str) -> str:
    """The request that builds a version of `dataset_id` (route 8)."""
    return f"POST /v2/datasets/{dataset_id}/versions"


class DatasetNotCarriedOver(Exception):
    """A live part follows `dataset_id`, an old id that the importer set aside."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


class VersionRequired(Exception):
    """A snapshot part names no `version`. Maps to 409 `version_required` at the part's
    `version`."""

    def __init__(self, *, index: int, dataset_id: str) -> None:
        super().__init__(
            f"a snapshot keeps the version each part was drawn from, and part {index} names "
            f"none; send its cv_ as version, or request one with {version_request(dataset_id)}"
        )
        self.index = index
        self.dataset_id = dataset_id


@dataclass(frozen=True)
class PartVersion:
    """A version a part names: its dataset, `cv_` and CSV as `sha256:<hex>`."""

    dataset_id: str
    version_id: str
    artifact_digest: str


@dataclass(frozen=True)
class AnswerRead:
    """What a share of an answer stores. `definitions` is every dataset's route 6 `definition`.
    `queries` is its legacy member query (`DefinitionPlan.query`), `None` when it has none.
    `versions` is the version of every part by part index: the version a snapshot part names, the
    latest of a live part's dataset, absent for a live part whose dataset has none."""

    definitions: Mapping[str, Mapping[str, Any]]
    queries: Mapping[str, Mapping[str, Any] | None]
    versions: Mapping[int, PartVersion]


def _definition(stored: StoredDefinition) -> Mapping[str, Any]:
    """Route 6's `definition`: the identity version 2 bytes the id hashes, else the stored
    identity."""
    if stored.identity_version == "2":
        return json.loads(stored.identity_bytes)
    return stored.identity


def _query(stored: StoredDefinition) -> Mapping[str, Any] | None:
    """The legacy member query of `stored`, `None` for a derived definition, which names
    inputs and steps and has none."""
    if "inputs" in stored.identity or "steps" in stored.identity:
        return None
    return definition_plan(stored.identity).query


def _servable(
    tx: Transaction, version: v2_versions.Version
) -> tuple[PartVersion | None, FrameUnavailable | None]:
    """The version as a part names it, or the refusal that keeps it from a share."""
    ref = f"{version.dataset_id!r} at content_version {version.version_id!r}"
    if v2_versions.get_withdrawal(tx, version.version_id) is not None:
        return None, FrameUnavailable(
            reason="revoked",
            detail=f"{ref} was taken down; request a new version with "
            f"{version_request(version.dataset_id)}",
        )
    if version.expires_at is not None and version.expires_at <= v2_versions.database_now(tx):
        return None, FrameUnavailable(
            reason="expired",
            detail=f"{ref} expired; request a new version with "
            f"{version_request(version.dataset_id)}",
        )
    csv = version.files.get("csv")
    if csv is None:
        # A share cannot open a version without its CSV. The remedy is an expired one's.
        return None, FrameUnavailable(
            reason="expired",
            detail=f"{ref} has no CSV; request a new version with "
            f"{version_request(version.dataset_id)}",
        )
    part = PartVersion(
        dataset_id=version.dataset_id,
        version_id=version.version_id,
        artifact_digest=f"sha256:{csv.sha256}",
    )
    return part, None


def _named(
    tx: Transaction, index: int, dataset_id: str, version_id: str
) -> tuple[PartVersion | None, FrameUnavailable | None]:
    """The version a part names, or the refusal that keeps it from a share.

    Raises:
        CreateRequestInvalid: No version of `dataset_id` has the id.
    """
    version = v2_versions.get_version(tx, version_id)
    if version is None or version.dataset_id != dataset_id:
        raise CreateRequestInvalid(
            pointer=f"/answer/parts/{index}/version",
            detail=f"{version_id} is not a version of {dataset_id}",
        )
    return _servable(tx, version)


def _latest(tx: Transaction, dataset_id: str) -> PartVersion | None:
    """The dataset's latest version as a live part opens at it, or None when none is servable.

    Raises:
        FrameUnavailable: the latest version is withdrawn.
    """
    head = v2_versions.get_head(tx, dataset_id)
    latest_id = None if head is None else head.dataset.latest_version
    version = None if latest_id is None else v2_versions.get_version(tx, latest_id)
    if version is None:
        return None
    part, refusal = _servable(tx, version)
    if refusal is not None and refusal.reason == "revoked":
        raise refusal
    return part


def read_answer(store: DatasetStore, answer: SearchAnswerBody, *, live: bool) -> AnswerRead:
    """What a share of `answer` stores, by the rules of the module docstring.

    Raises:
        VersionRequired: A snapshot part names no version, checked before any read.
        CreateRequestInvalid: A snapshot part names a version of another dataset, or one no
            dataset has.
        DatasetNotCarriedOver: A live part's dataset is one the importer set aside.
        FrameUnavailable: A dataset is quarantined or not registered, a snapshot part's
            version is withdrawn, expired or has no CSV, or a live part's dataset opens at a
            withdrawn latest version.
    """
    if not live:
        for index, part in enumerate(answer.parts):
            if part.version is None:
                raise VersionRequired(index=index, dataset_id=part.dataset)
    datasets = list(dict.fromkeys(part.dataset for part in answer.parts))
    with store.transaction() as tx:
        quarantined, found = read_stored_definitions(tx, datasets)
        if quarantined:
            raise FrameUnavailable(
                reason="quarantined", detail=f"dataset {sorted(quarantined)[0]!r} is quarantined"
            )
        missing = [dataset_id for dataset_id in datasets if dataset_id not in found]
        if missing:
            raise FrameUnavailable(
                reason="unknown",
                detail=f"dataset {missing[0]!r} is not registered; "
                f"request a version with {version_request(missing[0])}",
            )
        if live:
            # The share keeps no version of a live part, a named one included (`answer_payload`).
            for dataset_id in datasets:
                if v2_versions.get_held_id(tx, dataset_id) is not None:
                    raise DatasetNotCarriedOver(dataset_id)
        versions: dict[int, PartVersion] = {}
        latest: dict[str, PartVersion | None] = {}
        for index, part in enumerate(answer.parts):
            named, refusal = (
                (None, None)
                if part.version is None
                else _named(tx, index, part.dataset, part.version)
            )
            if not live:
                if refusal is not None:
                    raise refusal
                assert named is not None
                versions[part.part_index] = named
                continue
            if named is None:
                if part.dataset not in latest:
                    latest[part.dataset] = _latest(tx, part.dataset)
                named = latest[part.dataset]
            if named is not None:
                versions[part.part_index] = named
    return AnswerRead(
        definitions={dataset_id: _definition(found[dataset_id]) for dataset_id in datasets},
        queries={dataset_id: _query(found[dataset_id]) for dataset_id in datasets},
        versions=versions,
    )


def answer_payload(answer: SearchAnswerBody, read: AnswerRead, *, live: bool) -> dict[str, object]:
    """The payload of a search share of `answer`, by the rules of the module docstring."""

    def stored_part(part_index: int, spec_id: str, identity: object, question: str | None):
        return {
            "part_index": part_index,
            "spec_id": spec_id,
            "identity": identity,
            "entity_groups": None,
            "variable_text": question,
            "operations": [],
            "assumptions": None,
            "entry": None,
        }

    def pointer(version: PartVersion) -> dict[str, object]:
        return {
            "content_version": version.version_id,
            "artifact_digest": version.artifact_digest,
            "version": version.version_id,
        }

    version_parts = []
    parts = []
    for part in sorted(answer.parts, key=lambda part: part.part_index):
        version = read.versions.get(part.part_index)
        version_part = stored_part(
            part.part_index, part.dataset, read.definitions[part.dataset], part.question
        )
        if live or version is None:
            version_part |= {"content_version": None, "artifact_digest": None}
        else:
            version_part |= pointer(version)
        version_parts.append(version_part)
        query = read.queries[part.dataset]
        if version is not None and query is not None:
            parts.append(
                stored_part(part.part_index, part.dataset, query, part.question) | pointer(version)
            )
    return {
        "identity_version": _VERSION_SHARE,
        "query": answer.query,
        "parts": parts,
        "version_parts": version_parts,
    }
