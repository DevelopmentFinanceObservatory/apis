"""The datasets of a v2 answer's search share, and the share's payload.

The database is read alone: nothing is built and no model is called. The payload is read by the
website (`searchSharePayload.ts` and `versionShare.ts` in dfo-website) and also states `parts` in
the v1 snapshot form, so a reader that knows only v1 shares can open it.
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
]

# The website's `VERSION_SHARE`.
_VERSION_SHARE = 2


class DatasetNotCarriedOver(Exception):
    """A live part follows an old id that the importer set aside, which takes no new version."""

    def __init__(self, dataset_id: str) -> None:
        super().__init__(dataset_id)
        self.dataset_id = dataset_id


class VersionRequired(Exception):
    """Maps to 409 `version_required`."""

    def __init__(self, *, index: int) -> None:
        super().__init__(
            f"a snapshot keeps the version each part was drawn from, and part {index} names "
            "none; send its cv_ as version"
        )
        self.index = index


@dataclass(frozen=True)
class PartVersion:
    dataset_id: str
    version_id: str
    artifact_digest: str


@dataclass(frozen=True)
class AnswerRead:
    """`queries` is `None` where there is no legacy query. `versions` is keyed by part index and
    leaves out a live part whose dataset has none.
    """

    definitions: Mapping[str, Mapping[str, Any]]
    queries: Mapping[str, Mapping[str, Any] | None]
    versions: Mapping[int, PartVersion]


def _definition(stored: StoredDefinition) -> Mapping[str, Any]:
    """The identity version 2 bytes the id hashes, else the stored identity."""
    if stored.identity_version == "2":
        return json.loads(stored.identity_bytes)
    return stored.identity


def _query(stored: StoredDefinition) -> Mapping[str, Any] | None:
    """`None` for a derived definition."""
    if "inputs" in stored.identity or "steps" in stored.identity:
        return None
    return definition_plan(stored.identity).query.document


def _servable(
    tx: Transaction, version: v2_versions.Version
) -> tuple[PartVersion | None, FrameUnavailable | None]:
    ref = f"{version.dataset_id!r} at content_version {version.version_id!r}"
    if v2_versions.get_withdrawal(tx, version.version_id) is not None:
        return None, FrameUnavailable(
            reason="revoked",
            detail=f"{ref} was taken down",
        )
    if version.expires_at is not None and version.expires_at <= v2_versions.database_now(tx):
        return None, FrameUnavailable(
            reason="expired",
            detail=f"{ref} expired",
        )
    csv = version.files.get("csv")
    if csv is None:
        # A share cannot open a version without its CSV. The remedy is an expired one's.
        return None, FrameUnavailable(
            reason="expired",
            detail=f"{ref} has no CSV",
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
    """Raises:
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
    """Raises:
    FrameUnavailable: The latest version is withdrawn, so a share would open on taken down
        figures.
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
    """A named version that a live share cannot use gives way to the latest.

    Raises:
        VersionRequired: A snapshot part names no version, checked before any read.
        CreateRequestInvalid: A snapshot part names a version its dataset does not have.
        DatasetNotCarriedOver: A live part's dataset was set aside.
        FrameUnavailable: A dataset is unknown or quarantined, or a version cannot be shared.
    """
    if not live:
        for index, part in enumerate(answer.parts):
            if part.version is None:
                raise VersionRequired(index=index)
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
                detail=f"dataset {missing[0]!r} is not registered",
            )
        if live:
            # The share keeps no version of a live part, a named one included.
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
