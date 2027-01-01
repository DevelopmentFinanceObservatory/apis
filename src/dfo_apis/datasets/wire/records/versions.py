"""The renderings, records and listings of stored version 1 dataset versions, and the facts record a
dataset build describes (`VersionRecord`).

Version 1 wrote the rows that `VersionLister` lists. Nothing here writes one.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from dfo_apis.stores.dataset_records.snapshot import (
    VersionFacts,
)
from dfo_data_tools.materialise.reads.enrichment import PARTY_FIELDS, is_party_role
from dfo_data_tools.platform.vocabulary import roles

logger = logging.getLogger(__name__)

# Logs a description record that could not be built, with the version's id and content version.
# The version is stored without a record.
DESCRIPTION_BUILD_FAILED_MARKER = "description_record_build_failed"


def carries_party_kind(rendering: Mapping[str, object]) -> bool:
    """Whether the options of `rendering` ask for party-kind cells, which the code index's
    party rows fill.

    A requested rendering (`bundle` is always set on one; the canonical frame, a frame1 document
    and the observation-group statistics have none) asks for them in two cases. The long layout, which has
    neither a `pivot` nor `layout: "frame"` (a bare long file records its layout version under
    `layout`, so only the value `"frame"` marks the frame layout), writes a `{role}_kind`
    column for every party role of its frame by default. Any other layout asks for them when its
    `columns` name a party field (`party_kind`, `party_class` or `party_whole`), bare or
    qualified as `{role}_{field}`. A frame with no party role does not get any such cell either way
    (`enrichment_stamp`).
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
"""The salt in place of a digest of a file whose rendering `carries_party_kind` and whose frame
holds no party role. It holds no party-kind cell, so its bytes are the same under every code
index and its key is the same under every digest. No digest, a hex SHA-256, equals it. Its key
also carries the party roles it was judged against (`party_role_names`)."""


def party_role_names() -> tuple[str, ...]:
    """The graph role names `is_party_role` places on a flow axis (`dfo_data_tools.platform.vocabulary.roles.ROLE_AXES`),
    sorted. A file linked under `NO_PARTY_ROLE` has none of them, so its key includes them
    (`version_store.rendering_key_under`): a role the set gains leaves the link matching no
    request, and the frame renders again with its kind cells. A key salted with a code index digest does not need any such salt,
    since its frame's party roles were judged parties then too."""
    return tuple(sorted(roles.ROLE_AXES))


RENDER_FORMAT = "axis_dcid_party_kind_series_filer"
"""The cells a render writes into a frame-layout file and a derived version's frame for unchanged
data and options. Under `axis_dcid_party_kind_series_filer` each decoded `stat_var_<code_system>`
cell holds its code's dcid (`datasets_api.decode`), a party's kind and class cells on a declared
composite's rows read the composite's component tables (`dfo_data_tools.indexes.code_index.model.types.PartyRow.kinds_over`),
as a party-totals cut does, and a sum over a dataset declaring
`members_report_overlapping_accounts` reads an absent member by the member provenance the
release's coverage records filing its series (`groupby.ReporterCheck`). It salts the link key of
a frame-layout file (`version_store.rendering_key`) and joins the stamp a derived version's links record
(`rendering_stamp`), so a file or version rendered under another format matches no request and
the next request renders it again. It also names an analysis root read from a frame-layout file
(`analysis_roots.frame_ref_for`), so an analysis over such a root after a change is a new output
pair. Change it with any change to those cells, and add the format it replaces to
`KNOWN_RENDER_FORMATS`."""

KNOWN_RENDER_FORMATS: tuple[str, ...] = (RENDER_FORMAT, "axis_dcid_party_kind", "axis_dcid")
"""Every render format a frame-layout file has been written in, newest first. A stored recipe's
root names the format of the file it read (`analysis_roots.frame_ref_under`), and the recipe
checker reads the file linked under that format's key (`recipe_replay.StoredRootSource`)."""

SUM_RULE = "fsum"
"""The rule a summing rendering adds its cells by: the correctly rounded sum of each cell's
values (`dfo_analysis_engine.vocabulary.sums.summed_total`). It salts the link key of every rendering whose
options sum (`sums`), in any layout (`version_store.rendering_key`), and joins the stamp a
derived version's summing links record (`link_stamp`), so a file or recorded sum added under
another rule matches no request and the next request renders it again. It also names an
analysis root read summed (`analysis_roots.frame_ref_for`), so an analysis over such a root
after a change is a new output pair. A rendering that sums nothing keeps its key and name.
Change it with any change to `summed_total`, and add the rule it replaces to
`KNOWN_SUM_RULES`."""

KNOWN_SUM_RULES: tuple[str | None, ...] = (SUM_RULE, None)
"""Every sum rule a summing rendering's key has carried, newest first, `None` for a key written
before keys carried one. A stored recipe's summed root names the rule of the file it read
(`analysis_roots.frame_ref_under`), and the recipe checker reads the file linked under that
rule's key (`recipe_replay.StoredRootSource`)."""


def sums(rendering: Mapping[str, object]) -> bool:
    """Whether a file of `rendering` has sums: its options state a `groupby`."""
    return rendering.get("groupby") is not None


def link_stamp(stamp: str, rendering: Mapping[str, object]) -> str:
    """The stamp a link of `rendering` records for `stamp` (`rendering_stamp`): with `+` and
    `SUM_RULE` for a rendering that `sums`, so a recorded sum added under another rule is
    rendered again."""
    return f"{stamp}+{SUM_RULE}" if sums(rendering) else stamp


EARLIER_RENDER_FORMATS: tuple[str | None, ...] = (
    None,
    "axis_label",
    "axis_dcid",
    "axis_dcid_party_kind",
)
"""Every format frame-layout files were written in before `RENDER_FORMAT`, oldest first: `None`
for a key written before keys carried a format, then each value `RENDER_FORMAT` has held. A file
linked under a key of one of them was written in an earlier format. Enter the old value here whenever `RENDER_FORMAT`
changes."""


def holds_frame_cells(rendering: Mapping[str, object]) -> bool:
    """Whether `rendering` is a frame-layout file's (`layout: "frame"`), whose cells are the
    frame's as reshaped, so its link key includes `RENDER_FORMAT`."""
    return rendering.get("layout") == "frame"


def rendering_stamp(code_index_hash: str) -> str:
    """The stamp a derived version's links record beside the head they were rendered from
    (`HeadLink.rendered_under`): `code_index_hash`, the content hash of the code index the render
    read, then `+` and `RENDER_FORMAT`, which a summing link records with the sum rule
    (`link_stamp`). A recorded sum is reused only under the stamp the serving build computes
    (`recorded_rendering.mintings_rendered_under`)."""
    return f"{code_index_hash}+{RENDER_FORMAT}"


def enrichment_stamp(
    rendering: Mapping[str, object], *, role_columns: Iterable[str], enrichment_digest: str | None
) -> str | None:
    """Return the code index `enrichment_digest` if `rendering` requests party kinds
    and a column in `role_columns` is a party role. Return `None` otherwise."""
    if enrichment_digest is None or not carries_party_kind(rendering):
        return None
    return enrichment_digest if holds_party_role(role_columns) else None


def holds_party_role(role_columns: Iterable[str]) -> bool:
    """Whether a frame whose role columns are `role_columns` has a party role
    (`is_party_role`), so a file of it that `carries_party_kind` contains party-kind cells."""
    return any(is_party_role(role) for role in role_columns)


def link_digest(rendering: Mapping[str, object], *, stamp: str | None) -> str | None:
    """The `ArtifactRecord.enrichment_digest` of a file of `rendering` rendered with `stamp`,
    its `enrichment_stamp`: the stamp, else `NO_PARTY_ROLE` for a rendering that
    `carries_party_kind` (its frame has no party role), else `None`."""
    if stamp is not None:
        return stamp
    return NO_PARTY_ROLE if carries_party_kind(rendering) else None


@dataclass(frozen=True)
class ArtifactRecord:
    """Rendering metadata for one artefact in a version record.

    `artifact_digest` joins to stored bytes and location. `rendering` and `media_type` preserve how
    the manifest entry was produced. `enrichment_digest` salts the link key of a rendering that
    `carries_party_kind` (`version_store.enriched_rendering_key`) and never enters `rendering`: the
    `CodeIndex.enrichment_digest` the artefact has the party kinds of, or `NO_PARTY_ROLE` for a
    frame with no party role (`link_digest`). `None` links under the unsalted key. `move_facts` is
    the row of the file's move facts its render read, facts or none, with the digest and key they
    were read under (`manifest_models.ArtifactEntryModel.stored_move_facts`), `None` for a file
    whose facts are unread or that states none for want of a frame-layout rendering."""

    artifact_digest: str
    rendering: Mapping[str, object]
    media_type: str
    enrichment_digest: str | None = None
    move_facts: Mapping[str, object] | None = None


@dataclass(frozen=True)
class VersionRecord:
    """What a build knows of a version, from which its description record is composed."""

    subject_id: str
    content_version: str
    facts: VersionFacts
    # A manifest's download links derive from the subject, version and digest, so a record has
    # artefact metadata without them.
    artifacts: tuple[ArtifactRecord, ...] = ()


def log_description_build_failure(version: VersionRecord) -> None:
    """Log, at error level with the exception in hand, that `version`'s description record
    could not be built."""
    logger.exception(
        "%s id=%s content_version=%s",
        DESCRIPTION_BUILD_FAILED_MARKER,
        version.subject_id,
        version.content_version,
    )


@dataclass(frozen=True)
class HeadLink:
    """One file linked under a version: its `rendering`, and every raw head a write named as
    making it (`datasets.version_artifact_head`), empty on a link no write named a head for, as
    on every link under a raw version and every link written before links recorded heads.
    `rendered_under` maps each of those heads whose row records it to the stamp
    (`rendering_stamp`) of the code index and render format the last write naming that head
    rendered the file under."""

    rendering: Mapping[str, object]
    heads: frozenset[str] = frozenset()
    rendered_under: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class HeadVersion:
    """A version a listing by head names (`VersionLister.list_head_versions`), with every file
    linked under it (`links`), whichever heads each names. `base_content_version` is the base its
    record keeps, the one it was first recorded from."""

    content_version: str
    base_content_version: str | None
    links: tuple[HeadLink, ...] = ()


class VersionLister(Protocol):
    def list_head_versions(
        self, subject_id: str, *, head_content_version: str
    ) -> list[HeadVersion]:
        """Return the subject's versions that link a file made from `head_content_version` or
        are recorded as derived from it, newest first, each with every file linked under it.
        Empty when it has none."""
        ...

    def read_frame_stat_vars(self, subject_id: str, content_version: str) -> list[str] | None:
        """Return the statistical variables with rows in the version's stored frame, as bare dcids,
        as a version 1 analysis recorded them (`datasets.version_stat_vars`), or `None` when none
        did."""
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
    ) -> dict[str, str] | None:
        """Return the `{axis, precondition}` of the `rollup_not_summable` a read of the version
        with the mint options whose RFC 8785 JSON hashes to `options_sha256` met under
        `rendered_under` (`rendering_stamp`), the fold `fold_version`
        (`dfo_data_tools.materialise.output.reshape.SUM_FOLD_VERSION`) and the measurement-method classification
        `method_status` (`dfo_data_tools.indexes.source_facts.method_status.method_status_classes_digest`), or `None`
        when none is recorded."""
        ...
