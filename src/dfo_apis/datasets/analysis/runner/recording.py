from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import pyarrow as pa
from dfo_frame_grammar.content_version import mint_content_version

from dfo_analysis_engine.kernel.columnar import REPORTER_SEPARATOR
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.refusal import Refusal as EngineRefusal
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.analysis.published import (
    PUBLISH_MAX_ROWS,
    StoredFrame,
    comparable_frame_copies,
    record_published_frame,
    write_frame_recipe,
)
from dfo_apis.datasets.analysis.recipes.forms import RecipeFormRefused, pins_without_basis
from dfo_apis.datasets.analysis.recipes.output_digest import output_digest
from dfo_apis.datasets.analysis.recipes.store import (
    RecipeWritten,
    ReplayKeyHeld,
    RunWarnings,
    RunWarningsRefused,
    run_warnings_breach,
    stored_summed_reporters,
)
from dfo_apis.datasets.analysis.runner.computing import (
    Computed,
    ComputedFacts,
    Permit,
    stored_minted_names,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisRecipeInvalid,
    AnalysisStoreDiverges,
    AnalysisStores,
    analysis_warnings,
    framed_reporters,
    logger,
    summed_evidence,
)
from dfo_apis.datasets.models.recipe import Recipe
from dfo_apis.datasets.render.renditions import (
    frame_file_location,
    linked_stored_frame,
    stored_frame_sha256,
)
from dfo_apis.datasets.render.reporter_counts import overlap_policy_key
from dfo_apis.datasets.runtime.config import Frame1DecodeSettings
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.wire.warnings import PLACES_OR_DONORS_OVERLAP, REPORTERS_COMBINED
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotNotFound,
    StoredArtifactLocation,
    read_servable_version,
)
from dfo_data_tools.description.records.steps import Step
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from dfo_data_tools.platform.wire.problem import Refusal


@dataclass(frozen=True)
class _HeldFile:
    """A recorded pair's servable frame file's digest, the frame hash its version records
    (`StoredVersion.frame_sha256`), and the file's location."""

    artifact_digest: str
    recorded_frame_sha256: str | None
    location: StoredArtifactLocation

    @property
    def recorded_content_version(self) -> str | None:
        """The frame-grammar `cv_` its recorded frame hash names, `None` with no hash."""
        recorded = self.recorded_frame_sha256
        return None if recorded is None else mint_content_version(frame_sha256=recorded)


def held_file(stores: AnalysisStores, ref: FrameRef) -> _HeldFile | None:
    """The servable frame file (`render.frame_file_location`) of the recorded pair `ref`, or
    `None`. Servability is the derived read's (`read_servable_version`).

    Raises:
        SnapshotRevoked: The pair is taken down.
    """
    try:
        stored = read_servable_version(
            stores.snapshot_reader,
            subject_id=ref.spec_id,
            content_version=ref.content_version,
            now=stores.now(),
        )
    except SnapshotNotFound:
        return None
    location = frame_file_location(stored.servable, site=stores.site)
    if location is None:
        return None
    return _HeldFile(
        artifact_digest=location.artifact_digest,
        recorded_frame_sha256=stored.version.frame_sha256,
        location=location,
    )


@dataclass(frozen=True, kw_only=True)
class StoredRead:
    """One read of a pair's stored frame to compare it, planned from records with nothing:
    the pair's links, the frame hash its record has, the minted variables its output digest
    is taken over (`None` takes none), the `cv_` the caller matches first, the process's
    frame1 decode bound, and the read's price, on the links before any is read
    (`pricing.stored_frame_compare`) at the most rows a published frame has, since a computed
    pair records none."""

    links: Sequence[StoredArtifactLocation]
    recorded: str | None
    names: Mapping[str, str] | None
    same_as: str | None
    frame1_max_bytes: int
    price: Price


def _stored_read(
    stores: AnalysisStores,
    links: Sequence[StoredArtifactLocation],
    *,
    recorded: str | None,
    names: Mapping[str, str] | None,
    same_as: str | None,
) -> StoredRead:
    """The read of the stored frame `links` have, priced before any is read. A frame1 copy past
    the process's decode bound is passed over unread and priced at nothing.

    Raises:
        CapacityOverCeiling: `bytes`, the read's price passes the caller's class cap.
    """
    frame1_max_bytes = Frame1DecodeSettings.from_env().frame1_decode_max_bytes
    return StoredRead(
        links=links,
        recorded=recorded,
        names=names,
        same_as=same_as,
        frame1_max_bytes=frame1_max_bytes,
        price=pricing.stored_frame_compare(
            comparable_frame_copies(links, frame1_max_bytes=frame1_max_bytes),
            rows=PUBLISH_MAX_ROWS,
            ledger=stores.ledger,
        ),
    )


def _read_stored(stores: AnalysisStores, read: StoredRead) -> tuple[str | None, str | None]:
    """The frame hash of the stored frame `read` plans, its recorded one when it has one
    (`render.stored_frame_sha256`), and its output digest over `read.names`, from one read of
    the frame (`render.linked_stored_frame`). The caller has a reservation of at least
    `read.price`, and nothing here reads a record. The digest is `None` when `read.names` is,
    when there is no hash, when the hash names `read.same_as`, or when the store has no
    copy of the frame. The frame is released before this returns.

    Raises:
        StoredFrameUnreadable: A copy of the stored frame does not decode and no other reads.
        Frame1PastDecodeBound: `bytes`, its only readable copy is a frame1 document past the
            decode bound.
    """
    links = read.links
    frame = linked_stored_frame(
        links,
        artifact_store=stores.artifact_store,
        now=stores.now(),
        frame1_max_bytes=read.frame1_max_bytes,
    )
    sha256 = (
        read.recorded
        if read.recorded is not None
        else stored_frame_sha256(lambda: frame, recorded=None, locations=links)
    )
    if (
        frame is None
        or read.names is None
        or sha256 is None
        or mint_content_version(frame_sha256=sha256) == read.same_as
    ):
        return sha256, None
    return sha256, output_digest(frame, read.names)


def _content_version_of(sha256: str | None) -> str | None:
    return None if sha256 is None else mint_content_version(frame_sha256=sha256)


def _stored_frame_read(
    stores: AnalysisStores, links: Sequence[StoredArtifactLocation], *, permit: Permit
) -> str | None:
    """The frame hash of the stored frame `links` have, read under `permit` of the read's
    price (`_stored_read`, `_read_stored`), as `doors.publish.record_published_frame` compares
    a pair recording none.

    Raises:
        As `_stored_read` and `_read_stored`, and `MintBackpressure` when the read's bytes are
        not free.
    """
    read = _stored_read(stores, links, recorded=None, names=None, same_as=None)
    with permit(read.price):
        return _read_stored(stores, read)[0]


type Compared = tuple[str | None, str | None] | StoredRead
"""A pair's frame `cv_` and output digest decided from records, or the read that decides them
(`compared_from_stored_records`)."""


def compared_from_stored_records(
    stores: AnalysisStores,
    ref: FrameRef,
    *,
    recorded: str | None,
    facts: ComputedFacts | None = None,
    same_as: str | None = None,
) -> Compared:
    """The frame-grammar `cv_` of the frame the pair `ref` stores, by its frame hash as the
    publish door names it, `recorded` when its record has one, and, given the `facts` of a
    computation, its output digest, its minted variables named over the roots that
    computation read (`stored_minted_names`), when records decide them, else the one read of
    its stored frame that does (`StoredRead`). Reads records only.

    The `cv_` is `None` when the pair has no hash to name its frame by. The output digest is
    `None` when the `cv_` is, when it is `same_as`, a `cv_` the caller matches first, or when
    the minted variables cannot be named or no copy of the frame is stored. The frame is read
    only when one of the two needs it: the record has no frame hash, or the digest is taken.

    Raises:
        CapacityOverCeiling: As `_stored_read`.
    """
    recorded_cv = _content_version_of(recorded)
    if recorded_cv is not None and recorded_cv == same_as:
        return recorded_cv, None
    names = None if facts is None else stored_minted_names(stores, ref, facts)
    if recorded_cv is not None and names is None:
        return recorded_cv, None
    links = stores.snapshot_reader.read_artifact_locations(ref.spec_id, ref.content_version)
    return _stored_read(stores, links, recorded=recorded, names=names, same_as=same_as)


def decided(stores: AnalysisStores, compared: Compared) -> tuple[str | None, str | None]:
    """The `cv_` and output digest `compared` gives, reading the stored frame it plans under
    the reservation the caller has."""
    if not isinstance(compared, StoredRead):
        return compared
    sha256, digest = _read_stored(stores, compared)
    return _content_version_of(sha256), digest


def _stored_frame_facts(
    stores: AnalysisStores,
    ref: FrameRef,
    *,
    permit: Permit,
    recorded: str | None,
    facts: ComputedFacts | None = None,
    same_as: str | None = None,
) -> tuple[str | None, str | None]:
    """`compared_from_stored_records` decided, its read under `permit` of the read's price. The
    caller has nothing.

    Raises:
        As `_stored_read` and `_read_stored`, and `MintBackpressure` when the read's bytes are
        not free.
    """
    compared = compared_from_stored_records(
        stores, ref, recorded=recorded, facts=facts, same_as=same_as
    )
    if not isinstance(compared, StoredRead):
        return compared
    with permit(compared.price):
        return decided(stores, compared)


@dataclass(frozen=True)
class AnsweredFrame:
    """The frame a run answers: its pair, its frame file's digest, its frame-grammar `cv_`,
    whether the run published it, and the `normal_form_hash` and `replay_key` the pair's stored
    recipe records (`_held_hashes`)."""

    ref: FrameRef
    artifact_digest: str
    frame_content_version: str
    created: bool
    recipe: Mapping[str, str]


@dataclass(frozen=True, kw_only=True)
class Evaluated:
    """What a run's reservation hands on once its frames are freed: the facts of its
    computation, its recipe, the step list its description record names (`described_steps`),
    and the canonical frame and frame file it stored at the evaluated pair, unrecorded
    (`doors.publish.StoredFrame`). It has no frame."""

    facts: ComputedFacts
    recipe: Recipe
    steps: list[Step] | None
    stored: StoredFrame
    run_warnings: RunWarnings | None = None


def record_run(
    evaluated: Evaluated, stores: AnalysisStores, *, permit: Permit, trace_id: str | None
) -> AnsweredFrame:
    """Record the frame `evaluated` stored and its recipe, with nothing, and return the frame
    a ref names: the frame at the evaluated pair when its file is servable, else the servable
    frame a recipe of the same replay key is stored under (`_replayed`), else the evaluated
    frame recorded at the evaluated pair (`doors.publish.record_published_frame`). The
    inventory rows the run's stores owe are written first. A frame stored already gains the
    recipe, which the store keeps once. The run's warnings, when it raised any
    (`Evaluated.run_warnings`), are stored beside the recipe under the pair and the run's
    overlap policy. A stored frame is reused only when its content matches
    the evaluated frame's: at the evaluated pair its frame `cv_`. Root frames whose cells a
    render format rewrites are named apart (`analysis_roots.frame_ref_for`), so a stored frame of
    another `cv_` at the run's pair is a fault, refused loudly. A comparison that reads a
    stored frame takes a separate reservation (`_stored_frame_facts`).

    A run answered from a pair whose frame file is not the one it stored leaves its stored
    objects unlinked, with inventory rows, as a failed record does, and logs one
    `datasets_analysis_frame_left_unlinked` line naming them (`_log_left_unlinked`).

    A write refused because another pair has the replay key (`ReplayKeyHeld`), as when
    `normalise-recipes` moved a row onto it after `_replayed` looked, looks for the replay once
    more: it answers that pair's frame when it serves one, and else writes at its pair
    once more, `_replayed` having given up the key.

    Raises:
        AnalysisStoreDiverges: The pair has a recipe or frame bytes that differ from these,
            or a servable frame whose `cv_` differs from the evaluated frame's.
        AnalysisRecipeInvalid: The recipe store refuses the recipe the run built, before
            anything is recorded.
        RunWarningsRefused: The run's warnings break the bounds of a warning row, checked
            before anything is stored.
        SnapshotRevoked: The pair answered is taken down.
        StoredFrameUnreadable: A pair recording no frame hash has a copy of its stored frame
            that does not decode, read to name it, and no other copy reads
            (`render.linked_stored_frame`).
        CapacityOverCeiling: `bytes`, a stored frame read passes the caller's class cap, or a
            pair read records no frame hash and its only copy is a frame1 document past the
            decode bound, so the stored frame cannot be named.
        MintBackpressure: A stored frame read's bytes are not free.
    """
    facts, recipe, stored = evaluated.facts, evaluated.recipe, evaluated.stored
    ref = facts.evaluation.ref
    frame_content_version = facts.frame_content_version
    if stored.inventory:
        with phase("record"):
            stores.version_writer.write_inventory(
                stored.inventory, subject_id=stored.spec_id, content_version=stored.content_version
            )
        stored = replace(stored, inventory=())
    with phase("compare_stored"):
        held = held_file(stores, ref)
        if held is not None:
            stored_cv, _ = _stored_frame_facts(
                stores, ref, permit=permit, recorded=held.recorded_frame_sha256
            )
            if stored_cv != frame_content_version:
                logger.error(
                    "an analysis run computes another frame than the one stored under its pair "
                    "spec_id=%s content_version=%s stored_frame_content_version=%s "
                    "run_frame_content_version=%s",
                    ref.spec_id,
                    ref.content_version,
                    stored_cv,
                    frame_content_version,
                )
                raise AnalysisStoreDiverges(
                    spec_id=ref.spec_id, content_version=ref.content_version
                )
        answered = (
            (ref, held.artifact_digest, frame_content_version)
            if held is not None
            else _replayed(facts, recipe, stores, permit=permit)
        )

    def hashed(links: Sequence[StoredArtifactLocation]) -> str | None:
        return _stored_frame_read(stores, links, permit=permit)

    def recorded_at(answered: tuple[FrameRef, str, str] | None) -> AnsweredFrame:
        if answered is not None:
            answered_ref, artifact_digest, answered_cv = answered
            with phase("recipe"):
                written = write_frame_recipe(
                    recipe_store=stores.recipe_store,
                    spec_id=answered_ref.spec_id,
                    content_version=answered_ref.content_version,
                    recipe=recipe,
                    run_warnings=evaluated.run_warnings,
                )
            if artifact_digest != stored.frame_file.artifact_digest:
                _log_left_unlinked(stored, answered=answered_ref, artifact_digest=artifact_digest)
            return AnsweredFrame(
                ref=answered_ref,
                artifact_digest=artifact_digest,
                frame_content_version=answered_cv,
                created=False,
                recipe=_held_hashes(recipe, written),
            )
        published = record_published_frame(
            stored,
            input_content_versions=list(
                dict.fromkeys(root.dataset.content_version for root in facts.roots)
            ),
            snapshot_reader=stores.snapshot_reader,
            version_writer=stores.version_writer,
            stored_frame_hash=hashed,
            trace_id=trace_id,
            recipe=recipe,
            recipe_store=stores.recipe_store,
            run_warnings=evaluated.run_warnings,
            steps=evaluated.steps,
            enrichment=stores.enrichment,
        )
        return AnsweredFrame(
            ref=ref,
            artifact_digest=published.artifact_digest,
            frame_content_version=frame_content_version,
            created=published.created,
            recipe=_held_hashes(recipe, published.recipe),
        )

    # The pair whose recipe the run writes: the answered pair, or the run's pair.
    target = ref if answered is None else answered[0]
    try:
        try:
            return recorded_at(answered)
        except ReplayKeyHeld:
            # `normalise-recipes` can move a row onto this replay key after `_replayed` looked,
            # so the run looks once more: it answers that row's frame where it serves one, and
            # else writes at its pair again, whose version the refused write recorded.
            with phase("compare_stored"):
                again = _replayed(facts, recipe, stores, permit=permit)
            target = ref if again is None else again[0]
            return recorded_at(again)
    except RecipeFormRefused as refused:
        logger.error(
            "the recipe store refuses the recipe an analysis run built "
            "spec_id=%s content_version=%s faults=%s",
            target.spec_id,
            target.content_version,
            ",".join(fault.value for fault in refused.faults),
        )
        raise AnalysisRecipeInvalid(
            spec_id=target.spec_id, content_version=target.content_version
        ) from refused
    except Refusal as refused:
        if refused.code != _CONFLICT:
            raise
        _log_divergence(
            refused, recipe, stores, spec_id=target.spec_id, content_version=target.content_version
        )
        raise AnalysisStoreDiverges(
            spec_id=target.spec_id, content_version=target.content_version
        ) from refused


def refuse_pins_without_basis(tree: Mapping[str, Any]) -> None:
    """Refuse `tree` as `op_spec_invalid` when an op-spec pins a unit at constant prices that
    names no deflation basis (`recipe_store.pins_without_basis`), the pin the recipe store
    refuses as `FormFault.PIN_WITHOUT_BASIS`.

    The engine matches a pin to a frame's `unit` cells by equality, and every conversion since
    deflation bases were recorded writes the basis into its cells, so such a pin evaluates only
    over cells that name none either: roots converted before then, or a pin whose slice includes
    no row. A recipe naming a basis the cells lack would not recompute its frame, and one
    naming none is outside the canonical form, so the run stores neither and refuses.

    Raises:
        AnalysisRefused: `op_spec_invalid`, naming each such pin's parameter.
    """
    pins = pins_without_basis(tree)
    if not pins:
        return
    named = ", ".join(dict.fromkeys(pins))
    raise AnalysisRefused(
        EngineRefusal.op_spec_invalid(
            detail=(
                f"{named} pins a unit at constant prices with no deflation_basis, and a "
                "result is stored only for a pin naming whose prices deflate it (donor, "
                "recipient or national); pin a unit the input's unit_heterogeneous refusal "
                "lists, reading the roots at their current versions where their units name "
                "no basis"
            )
        )
    )


def _held_hashes(recipe: Recipe, written: RecipeWritten | None) -> dict[str, str]:
    """The `normal_form_hash` and `replay_key` the recipe stored at the answered pair includes:
    those its write returned, which are the stored row's where the store keeps a recipe that
    names the same computation under other hashes (`recipe_store.names_same_recipe`), so a
    ref names the hashes a replay finds. `recipe`'s for a publish that wrote none."""
    if written is None:
        return {"normal_form_hash": recipe.normal_form_hash, "replay_key": recipe.replay_key}
    return {"normal_form_hash": written.normal_form_hash, "replay_key": written.replay_key}


_CONFLICT = "publish_conflict"


_LEFT_UNLINKED_EVENT = "datasets_analysis_frame_left_unlinked"


def _log_left_unlinked(stored: StoredFrame, *, answered: FrameRef, artifact_digest: str) -> None:
    """Log one `datasets_analysis_frame_left_unlinked` line: a run answered from the pair
    `answered`, whose frame file is `artifact_digest`, and left the canonical frame and frame
    file it stored at its pair unlinked."""
    logger.info(
        "an analysis run answered from a stored pair and left its own stored frame unlinked "
        "spec_id=%s content_version=%s answered_spec_id=%s answered_content_version=%s "
        "canonical_digest=%s frame_file_digest=%s",
        stored.spec_id,
        stored.content_version,
        answered.spec_id,
        answered.content_version,
        stored.canonical.artifact_digest,
        stored.frame_file.artifact_digest,
        extra={
            JSON_FIELDS_ATTR: {
                "event": _LEFT_UNLINKED_EVENT,
                "spec_id": stored.spec_id,
                "content_version": stored.content_version,
                "answered_spec_id": answered.spec_id,
                "answered_content_version": answered.content_version,
                "answered_frame_file_digest": artifact_digest,
                "canonical_digest": stored.canonical.artifact_digest,
                "frame_file_digest": stored.frame_file.artifact_digest,
            }
        },
    )


def computed_run_warnings(computed: Computed | ComputedFacts) -> RunWarnings | None:
    """The warnings of `computed` under the overlap policy it evaluated with, or `None` when it
    raised none and settles none. A run that checked what its sums count twice settles
    `places_or_donors_overlap` for its frame. Any other run leaves the one stored
    (`RunWarnings.undecided`). Where none is, it stores its own if that names a member two places or
    parties are known to share, which no read that failed can change, and else its warning is of
    its answer alone.

    Raises:
        RunWarningsRefused: The warnings break a bound of a stored warning row
            (`recipe_store.run_warnings_breach`), checked here so the run stores nothing.
    """
    warnings = analysis_warnings(computed.evaluation, computed.roots)
    overlap = frozenset({PLACES_OR_DONORS_OVERLAP})
    checked = computed.overlap_check == "made"
    settled, undecided = (overlap, frozenset()) if checked else (frozenset(), overlap)
    if not checked and (
        (found := computed.evaluation.counted_twice.found) is None or not found.member
    ):
        warnings = [warning for warning in warnings if warning.code != PLACES_OR_DONORS_OVERLAP]
    if not warnings:
        return (
            RunWarnings(
                policy_key=overlap_policy_key(computed.overlapping),
                overlapping_reporters=computed.overlapping,
                summed_reporters=frozenset(),
                warnings=(),
                settled=settled,
            )
            if settled
            else None
        )
    dumped = tuple(warning.model_dump(mode="json") for warning in warnings)
    if (constraint := run_warnings_breach(dumped)) is not None:
        ref = computed.evaluation.ref
        raise RunWarningsRefused(
            spec_id=ref.spec_id, content_version=ref.content_version, constraint=constraint
        )
    evidence = (
        pa.array(
            [REPORTER_SEPARATOR.join(sorted(framed_reporters(computed.evaluation)))], pa.string()
        )
        if warnings[0].code == REPORTERS_COMBINED
        else summed_evidence(computed.evaluation, computed.roots)
    )
    return RunWarnings(
        policy_key=overlap_policy_key(computed.overlapping),
        overlapping_reporters=computed.overlapping,
        summed_reporters=stored_summed_reporters(evidence),
        warnings=dumped,
        settled=settled,
        undecided=undecided,
    )


def _log_divergence(
    refused: Refusal,
    recipe: Recipe,
    stores: AnalysisStores,
    *,
    spec_id: str,
    content_version: str,
) -> None:
    """Log a store's refusal of a run's frame or recipe with the run's identity and the stored
    one."""
    stored = stores.recipe_store.read_recipe(spec_id=spec_id, content_version=content_version)
    logger.error(
        "an analysis run diverges from the frame stored under its pair spec_id=%s "
        "content_version=%s constraint_id=%s run_normal_form_hash=%s run_replay_key=%s "
        "stored_normal_form_hash=%s stored_replay_key=%s detail=%s",
        spec_id,
        content_version,
        getattr(refused, "constraint_id", None),
        recipe.normal_form_hash,
        recipe.replay_key,
        None if stored is None else stored.normal_form_hash,
        None if stored is None else stored.replay_key,
        refused,
    )


def _replayed(
    facts: ComputedFacts, recipe: Recipe, stores: AnalysisStores, *, permit: Permit
) -> tuple[FrameRef, str, str] | None:
    """The pair a recipe of `recipe`'s replay key is stored under, its servable frame file's
    digest and its frame's `cv_`, for a run whose pair has no frame file. The replay key
    identifies the computation over its root versions, and the pair also hashes the root frames'
    pairs, which differ for one computation when a stored run named a root's pair under an
    earlier derivation of `analysis_roots.frame_ref_for`, as dfo-ai's data-mcp does.

    A pair gives up the key when it serves no frame file, has no frame hash to name its frame
    by, or has a frame whose output digest differs from the run's, as a frame computed from root
    frames of another render format does (`versions.RENDER_FORMAT`) under a replay key that
    names the same root versions. Giving it up (`RecipeStore.supersede_replay`) answers `None`, so the run
    publishes at its pair, whose recipe then takes the key. The output digest compares the
    frames, since their bytes differ where a minting step's rows name its pair. Both facts
    come from one read of the pair's stored frame (`_stored_frame_facts`), under a reservation
    taken separately, with no active reservation. A pair with a frame file gives up its key only after
    that comparison completes. A read refused for capacity compares nothing, raises as it does
    and leaves the key with its pair: a read past the caller's class cap, bytes not free, or a
    pair whose only stored frame copy is a frame1 document past this process's decode bound
    (`render.Frame1PastDecodeBound`), which `backfill-frame1` converts. The run then publishes
    nothing, since its pair cannot take a key assigned to another pair
    (`recipe_store.ReplayKeyHeld`). A pair whose recorded frame hash names the run's `cv_`
    serves the same frame, so it answers from that record and reads no frame.

    Raises:
        SnapshotRevoked: The replayed pair is taken down.
        CapacityOverCeiling: `bytes`, the read passes the caller's class cap, or the pair's
            only stored frame copy is a frame1 document past the decode bound
            (`render.Frame1PastDecodeBound`).
        MintBackpressure: The read's bytes are not free.
        StoredFrameUnreadable: As `_read_stored`.
    """
    replayed = stores.recipe_store.read_replay(replay_key=recipe.replay_key)
    if replayed is None:
        return None
    ref = FrameRef(spec_id=replayed.spec_id, content_version=replayed.content_version)
    if ref == facts.evaluation.ref:
        return None
    held = held_file(stores, ref)
    run_cv = facts.frame_content_version
    if held is not None and held.recorded_content_version == run_cv:
        return ref, held.artifact_digest, run_cv
    if held is not None:
        frame_content_version, digest = _stored_frame_facts(
            stores,
            ref,
            permit=permit,
            recorded=held.recorded_frame_sha256,
            facts=facts,
            same_as=run_cv,
        )
        if frame_content_version is not None and (
            frame_content_version == run_cv or digest == facts.output_digest
        ):
            return ref, held.artifact_digest, frame_content_version
    stores.recipe_store.supersede_replay(
        replay_key=recipe.replay_key, spec_id=ref.spec_id, content_version=ref.content_version
    )
    return None
