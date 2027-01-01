"""The renderings, records and listings of stored version 1 dataset versions. Version 1 wrote the
rows that `VersionLister` lists, and nothing here writes one.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from dfo_apis.stores.database.version_facts import VersionFacts
from dfo_data_tools.materialise.reads.enrichment import PARTY_FIELDS, is_party_role
from dfo_data_tools.platform.vocabulary import roles

logger = logging.getLogger(__name__)

# The version is stored without a record.
DESCRIPTION_BUILD_FAILED_MARKER = "description_record_build_failed"


def carries_party_kind(rendering: Mapping[str, object]) -> bool:
    """Whether the options of `rendering` ask for party-kind cells.

    A bare long file records its layout version under `layout`, so only the value `"frame"` marks
    the frame layout.
    """
    if "bundle" not in rendering:
        return False
    if "pivot" not in rendering and rendering.get("layout") != "frame":
        return True
    columns = rendering.get("columns")
    return isinstance(columns, list) and any(
        isinstance(column, str)
        and any(column == field or column.endswith(f"_{field}") for field in PARTY_FIELDS)
        for column in columns
    )


NO_PARTY_ROLE = "no_party_role"
"""The salt for a rendering that `carries_party_kind` over a frame with no party role, whose bytes
are then the same under every code index. No hex digest equals it.
"""


def party_role_names() -> tuple[str, ...]:
    """Keys salted with `NO_PARTY_ROLE` include these, so that a role the set gains renders the
    frame again with its kind cells.
    """
    return tuple(sorted(roles.ROLE_AXES))


RENDER_FORMAT = "axis_dcid_party_kind_series_filer"
"""The format of the cells a render writes into frame-layout files and derived frames.

It is part of link keys and stamps, so a file of another format is rendered again. Change it with
any change to those cells, and add the format it replaces to `KNOWN_RENDER_FORMATS`.
"""

KNOWN_RENDER_FORMATS: tuple[str, ...] = (RENDER_FORMAT, "axis_dcid_party_kind", "axis_dcid")
"""Newest first. The recipe checker reads a stored root's file under the key of its format."""

SUM_RULE = "fsum"
"""The rule a summing rendering adds its cells by: the correctly rounded sum.

It is part of the keys and stamps of summing renderings only. Change it with any change to
`summed_total`, and add the rule it replaces to `KNOWN_SUM_RULES`.
"""

KNOWN_SUM_RULES: tuple[str | None, ...] = (SUM_RULE, None)
"""Newest first, `None` for a key written before keys had a rule."""


def sums(rendering: Mapping[str, object]) -> bool:
    return rendering.get("groupby") is not None


def link_stamp(stamp: str, rendering: Mapping[str, object]) -> str:
    return f"{stamp}+{SUM_RULE}" if sums(rendering) else stamp


def holds_frame_cells(rendering: Mapping[str, object]) -> bool:
    return rendering.get("layout") == "frame"


def rendering_stamp(code_index_hash: str) -> str:
    """A recorded sum is reused only under the stamp that the serving build computes."""
    return f"{code_index_hash}+{RENDER_FORMAT}"


def enrichment_stamp(
    rendering: Mapping[str, object], *, role_columns: Iterable[str], enrichment_digest: str | None
) -> str | None:
    if enrichment_digest is None or not carries_party_kind(rendering):
        return None
    return enrichment_digest if holds_party_role(role_columns) else None


def holds_party_role(role_columns: Iterable[str]) -> bool:
    return any(is_party_role(role) for role in role_columns)


@dataclass(frozen=True)
class ArtifactRecord:
    """Rendering metadata for one artefact in a version record.

    `enrichment_digest` salts the link key and never enters `rendering`: a code index digest,
    `NO_PARTY_ROLE`, or `None` for the unsalted key. `move_facts` is `None` when the file's move
    facts are unread.
    """

    artifact_digest: str
    rendering: Mapping[str, object]
    media_type: str
    enrichment_digest: str | None = None
    move_facts: Mapping[str, object] | None = None


@dataclass(frozen=True)
class VersionRecord:
    subject_id: str
    content_version: str
    facts: VersionFacts


def log_description_build_failure(version: VersionRecord) -> None:
    """Call it while the exception is being handled, so the log has it."""
    logger.exception(
        "%s id=%s content_version=%s",
        DESCRIPTION_BUILD_FAILED_MARKER,
        version.subject_id,
        version.content_version,
    )


@dataclass(frozen=True)
class HeadLink:
    """`heads` is empty on a link no write named a head for, as on raw versions and on links written
    before heads were recorded.
    """

    rendering: Mapping[str, object]
    heads: frozenset[str] = frozenset()
    rendered_under: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class HeadVersion:
    content_version: str
    base_content_version: str | None
    links: tuple[HeadLink, ...] = ()


class VersionLister(Protocol):
    def list_head_versions(
        self, subject_id: str, *, head_content_version: str
    ) -> list[HeadVersion]: ...

    def read_frame_stat_vars(self, subject_id: str, content_version: str) -> list[str] | None:
        """Bare dcids, as a version 1 analysis recorded them, or `None` when none did."""
        ...

    def read_sum_refused(
        self,
        subject_id: str,
        content_version: str,
        *,
        options_sha256: str,
        rendered_under: str,
        fold_version: int,
        method_status: str,
    ) -> dict[str, str] | None: ...
