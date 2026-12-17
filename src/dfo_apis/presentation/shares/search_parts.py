"""The datasets of a v2 answer's search share, read from the dataset store, and the share's
payload.

A create naming `answer` (`models.SearchAnswerBody`) names each part's identity version 2 dataset
and question. `current_versions` reads, for each distinct dataset in one transaction, its stored
definition (`datasets.spec_registry`) and its latest version (`datasets.v2_version`, through the
dataset's head), as route 6 reads them. It builds nothing and calls no model. A dataset the
registry does not record, or whose latest version is withdrawn, expired or without a CSV, refuses
`frame_unavailable` (`FrameUnavailable`), whose detail names the version request
(`POST /v2/datasets/{id}/versions`) that builds one, and a quarantined one refuses with cause
`quarantined`.

`answer_payload` writes the payload the website reads (`searchSharePayload.ts` and
`versionShare.ts` in dfo-website), marked `identity_version: 2`:

- `version_parts`, one per answer part in part order: the dataset id as `spec_id`, its stored
  definition as `identity`, the question as `variable_text`, and for a snapshot the kept
  version's `cv_` as `content_version` and `version` and its CSV digest as `artifact_digest`. A
  live part has `content_version` and `artifact_digest` null and no `version`, and opens at the
  dataset's latest version.
- `parts`, the same parts in the v1 snapshot form a reader that knows only v1 shares opens: the
  dataset id as `spec_id`, the version as `content_version` and `version`, its CSV digest as
  `artifact_digest`, and the member query the legacy engine reads (`DefinitionPlan.query`) as
  `identity`. The v1 version, observations and files doors serve a v2 version by these
  (`dfo_apis.datasets.serving.builds.stored_v2`). A live share's `parts` name the version current
  at creation, which the share does not keep, so they open until it expires. A definition with no
  legacy query (a derived definition) has no v1 part.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from dfo_spec_kit.identity import IdentityError

from dfo_apis.presentation.shares.models import SearchAnswerBody
from dfo_apis.stores.database import v2_versions
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.specs.definition_plan import definition_plan
from dfo_apis.stores.specs.reader import StoredDefinition, read_stored_definitions
from dfo_data_tools.assembler.core.ports import FrameUnavailable

__all__ = ["DatasetVersion", "answer_payload", "current_versions"]

logger = logging.getLogger(__name__)

# The `identity_version` a v2 answer's share payload states (the website's `VERSION_SHARE`).
_VERSION_SHARE = 2


@dataclass(frozen=True)
class DatasetVersion:
    """A dataset's stored definition and latest version. `definition` is route 6's
    `definition`, `query` the legacy member query (`DefinitionPlan.query`), `None` when the
    definition has none, and `artifact_digest` the version's CSV as `sha256:<hex>`."""

    dataset_id: str
    definition: Mapping[str, Any]
    query: Mapping[str, Any] | None
    version_id: str
    artifact_digest: str


def _request_version(dataset_id: str) -> str:
    return f"request one with POST /v2/datasets/{dataset_id}/versions, then share again"


def _definition(stored: StoredDefinition) -> Mapping[str, Any]:
    """Route 6's `definition`: the identity version 2 bytes the id hashes, else the stored
    identity."""
    if stored.identity_version == "2":
        return json.loads(stored.identity_bytes)
    return stored.identity


def _query(stored: StoredDefinition) -> Mapping[str, Any] | None:
    try:
        return definition_plan(stored.identity).query
    except (IdentityError, KeyError, TypeError) as exc:
        logger.warning(
            "dataset %s has no legacy query for a v1 share part: %r", stored.spec_id, exc
        )
        return None


def _current(tx: Transaction, dataset_id: str, stored: StoredDefinition) -> DatasetVersion:
    head = v2_versions.get_head(tx, dataset_id)
    latest_id = None if head is None else head.dataset.latest_version
    version = None if latest_id is None else v2_versions.get_version(tx, latest_id)
    if version is None or v2_versions.get_withdrawal(tx, version.version_id) is not None:
        raise FrameUnavailable(
            reason="unknown",
            detail=f"dataset {dataset_id!r} has no stored version; {_request_version(dataset_id)}",
        )
    if version.expires_at is not None and version.expires_at <= v2_versions.database_now(tx):
        raise FrameUnavailable(
            reason="expired",
            detail=f"the latest version of {dataset_id!r} expired; {_request_version(dataset_id)}",
        )
    csv = version.files.get("csv")
    if csv is None:
        raise FrameUnavailable(
            reason="missing_rendering",
            detail=f"the latest version of {dataset_id!r} lists no CSV",
        )
    return DatasetVersion(
        dataset_id=dataset_id,
        definition=_definition(stored),
        query=_query(stored),
        version_id=version.version_id,
        artifact_digest=f"sha256:{csv.sha256}",
    )


def current_versions(store: DatasetStore, dataset_ids: Sequence[str]) -> dict[str, DatasetVersion]:
    """The stored definition and latest version of each of `dataset_ids`, read in one
    transaction.

    Raises:
        FrameUnavailable: A dataset is quarantined (`quarantined`), not registered
            (`unknown`), or has no servable latest version (`unknown`, `expired` or
            `missing_rendering`).
    """
    with store.transaction() as tx:
        quarantined, found = read_stored_definitions(tx, list(dataset_ids))
        if quarantined:
            raise FrameUnavailable(
                reason="quarantined",
                detail=f"dataset {sorted(quarantined)[0]!r} is quarantined",
            )
        versions: dict[str, DatasetVersion] = {}
        for dataset_id in dataset_ids:
            stored = found.get(dataset_id)
            if stored is None:
                raise FrameUnavailable(
                    reason="unknown",
                    detail=f"dataset {dataset_id!r} is not registered; "
                    f"{_request_version(dataset_id)}",
                )
            versions[dataset_id] = _current(tx, dataset_id, stored)
    return versions


def answer_payload(
    answer: SearchAnswerBody, versions: Mapping[str, DatasetVersion], *, live: bool
) -> dict[str, object]:
    """The payload of a search share of `answer`, by the rules of the module docstring."""
    ordered = sorted(answer.parts, key=lambda part: part.part_index)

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

    version_parts = []
    parts = []
    for part in ordered:
        read = versions[part.dataset]
        version_part = stored_part(part.part_index, part.dataset, read.definition, part.question)
        if live:
            version_part |= {"content_version": None, "artifact_digest": None}
        else:
            version_part |= {
                "content_version": read.version_id,
                "artifact_digest": read.artifact_digest,
                "version": read.version_id,
            }
        version_parts.append(version_part)
        if read.query is not None:
            parts.append(
                stored_part(part.part_index, part.dataset, read.query, part.question)
                | {
                    "content_version": read.version_id,
                    "artifact_digest": read.artifact_digest,
                    "version": read.version_id,
                }
            )
    return {
        "identity_version": _VERSION_SHARE,
        "query": answer.query,
        "parts": parts,
        "version_parts": version_parts,
    }
