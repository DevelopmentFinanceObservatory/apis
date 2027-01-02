from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass
from typing import Any, Literal

import rfc8785
from dfo_frame_grammar import Frame
from dfo_frame_grammar.content_version import mint_content_version

from dfo_analysis_engine.identity.execution_identity import current_execution_identity
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.ledger import CapacityOverCeiling
from dfo_apis.datasets.admission.pricing import MAX_OUTPUT_ROWS, Price
from dfo_apis.datasets.analysis.recipes.output_digest import output_digest
from dfo_apis.datasets.analysis.runner.computing import (
    DEFAULT_BOUNDS,
    ComputedFacts,
    Permit,
    evaluated_frames,
    merge_key,
    merged_roots,
    root_reads,
    stored_minted_names,
    tree_steps,
)
from dfo_apis.datasets.analysis.runner.covering import with_left_out
from dfo_apis.datasets.analysis.runner.planning import (
    PlannedRoot,
    plan_recipe,
    roots_under,
)
from dfo_apis.datasets.analysis.runner.requests import (
    ROOT_UNAVAILABLE,
    AnalysisBounds,
    AnalysisStores,
    AnalysisTooLarge,
    DerivedRoot,
    FrameUnavailable,
    LocatedRoot,
    RenderNeeded,
    ResolvedRoot,
    RootSource,
    StatVarsNeeded,
)
from dfo_apis.datasets.render.renditions import (
    frame_file_location,
    is_canonical_frame_rendering,
    linked_stored_frame,
    stored_frame_sha256,
)
from dfo_apis.datasets.runtime.config import Frame1DecodeSettings
from dfo_apis.stores.dataset_records.snapshot import (
    SnapshotNotFound,
    SnapshotRevoked,
    StoredArtifactLocation,
    read_servable_version,
)
from dfo_data_tools.materialise.output.formats import FRAME1_MEDIA_TYPE
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError

__all__ = [
    "UNPRICED",
    "UnavailableRoot",
    "Verification",
    "VerificationCharge",
    "held_file",
    "verify_analysis",
]


@dataclass(frozen=True, kw_only=True)
class UnavailableRoot:
    spec_id: str
    content_version: str
    code: str
    reason: str

    @classmethod
    def of(cls, refused: FrameUnavailable | SnapshotRevoked) -> UnavailableRoot:
        if isinstance(refused, SnapshotRevoked):
            return cls(
                spec_id=refused.id,
                content_version=refused.content_version,
                code=refused.code,
                reason=str(refused),
            )
        return cls(
            spec_id=refused.spec_id,
            content_version=refused.content_version,
            code=refused.code,
            reason=refused.reason,
        )


type VerifyOutcome = Literal[
    "same", "rendering_unproven", "different", "not_stored", "roots_unavailable"
]


@dataclass(frozen=True, kw_only=True)
class Verification:
    """`frame` and the values computed with it are `None` when a root could not be read or the
    computation was refused. `stored_frame_content_version` is `None` when no frame file is served
    for `stored`. `stored_output_digest` is taken only when the two `cv_`s differ.
    """

    outcome: VerifyOutcome
    frame: FrameRef | None
    frame_content_version: str | None
    output_digest: str | None
    stored: FrameRef
    stored_frame_content_version: str | None
    stored_output_digest: str | None
    stored_execution_identity: str | None
    execution_identity: dict[str, str]
    refusal_code: str | None
    refusal_reason: str | None
    unavailable_roots: tuple[UnavailableRoot, ...]
    unproven_roots: tuple[tuple[str, str], ...]


class Unavailable:
    def __init__(self) -> None:
        self._roots: dict[tuple[str, str], UnavailableRoot] = {}

    def add(self, refused: FrameUnavailable | SnapshotRevoked) -> None:
        root = UnavailableRoot.of(refused)
        self._roots.setdefault((root.spec_id, root.content_version), root)

    def __bool__(self) -> bool:
        return bool(self._roots)

    def roots(self) -> tuple[UnavailableRoot, ...]:
        return tuple(self._roots.values())


type _Staged = tuple[PlannedRoot, LocatedRoot | RenderNeeded]


def _needed_key(needed: RenderNeeded) -> tuple[object, ...]:
    """Roots with one key share a rendering, which is made, counted and priced once. Roots waiting
    on their `StatVar`s are bounded again under exact keys once the columns are read.
    """
    if isinstance(needed, StatVarsNeeded):
        return (
            "stat_vars",
            needed.spec_id,
            needed.content_version,
            rfc8785.dumps(needed.options),
        )
    return ("render", needed.spec_id, needed.content_version, rfc8785.dumps(needed.options))


def bounded(staged: Sequence[_Staged], *, cap: int) -> None:
    """Merged roots count once, and so does a rendering, at the largest rows a root under its key
    names.
    """
    rows: dict[tuple[object, ...], int] = {}
    for _, held in staged:
        if isinstance(held, RenderNeeded):
            key = _needed_key(held)
            rows[key] = max(rows.get(key, 0), held.rows)
        else:
            rows.setdefault((merge_key(held),), held.rows or 0)
    recorded = sum(rows.values())
    if recorded > cap:
        raise AnalysisTooLarge(ceiling_kind="analysis_root_rows", count=recorded, cap=cap)


@dataclass(frozen=True, kw_only=True)
class VerificationCharge:
    """`cap` is the most the caller's class may reserve, `None` where no ledger bounds it."""

    cap: int | None
    reserve: Callable[[Price], AbstractContextManager[object]]


UNPRICED = VerificationCharge(cap=None, reserve=lambda _price: nullcontext())
"""For a caller with no ledger. It reserves nothing."""


def _verification_ask(
    working: Mapping[str, Any],
    staged: Sequence[_Staged],
    *,
    bounds: AnalysisBounds,
    charge: VerificationCharge,
) -> Price:
    """The `StatVar`s of `staged` must already be read. A shared rendering is priced once, at its
    highest price, and all roots are added up, since every one is alive while the tree computes.
    """
    reads: dict[tuple[object, ...], pricing.RootRead] = {}
    for _, held in staged:
        if isinstance(held, RenderNeeded):
            assert not isinstance(held, StatVarsNeeded), "StatVars are read before pricing"
            key = _needed_key(held)
            read = pricing.RootRead(rows=held.rows, held=held.charge)
            known = reads.get(key)
            if known is None or (known.held, known.rows) < (read.held, read.rows):
                reads[key] = read
        else:
            reads.setdefault((merge_key(held),), *root_reads([held]))
    return pricing.analysis(
        roots=list(reads.values()),
        steps=tree_steps(working, _staged_rows(working, staged)),
        max_join_rows=bounds.max_join_rows,
        cap=charge.cap,
        kind=pricing.PriceKind.verification,
    )


def _staged_rows(working: Mapping[str, Any], staged: Sequence[_Staged]) -> list[int | None] | None:
    """`None` when `staged` lacks a root, as it does one found unavailable, since its entries then
    differ from the tree's root indices.
    """
    roots = set(roots_under(working)) if working else set()
    if len(staged) != len(roots):
        return None
    return [held.rows for _, held in staged]


def staged_roots(
    roots: Sequence[PlannedRoot],
    *,
    source: RootSource,
    unavailable: Unavailable,
    cap: int,
) -> list[_Staged]:
    """A root that cannot be read is added to `unavailable` and the rest are still resolved. Every
    refusal the records decide comes here, before any reservation.
    """
    staged: list[_Staged] = []
    for root in roots:
        try:
            located = source.locate(source.resolve(root.root, latest=False))
        except RenderNeeded as needed:
            staged.append((root, needed))
            continue
        except ROOT_UNAVAILABLE as refused:
            unavailable.add(refused)
            continue
        staged.append((root, located))
    bounded(staged, cap=cap)
    return staged


def _stat_vars_read(
    staged: Sequence[_Staged], *, source: RootSource, unavailable: Unavailable
) -> list[_Staged]:
    """Each column is read under a separate reservation. A root that cannot be read is added to
    `unavailable`.
    """
    counted: list[_Staged] = []
    for planned, held in staged:
        if isinstance(held, StatVarsNeeded):
            again = _read_needed(held, source=source, unavailable=unavailable)
            if again is not None:
                counted.append((planned, again))
        else:
            counted.append((planned, held))
    return counted


def made_in_memory(
    staged: Sequence[_Staged], *, source: RootSource, unavailable: Unavailable
) -> list[tuple[PlannedRoot, LocatedRoot]]:
    """Make each rendering once and locate it, reading no record. The caller has the reservation
    that prices them. A root that cannot be read is added to `unavailable`.
    """
    located: list[tuple[PlannedRoot, LocatedRoot]] = []
    made_once: dict[tuple[object, ...], ResolvedRoot] = {}
    for planned, held in staged:
        if not isinstance(held, RenderNeeded):
            located.append((planned, held))
            continue
        assert held.read is not None, "a source that defers a rendering says how to make it"
        try:
            key = _needed_key(held)
            made = made_once.get(key)
            if made is None:
                made = made_once[key] = held.read()
            located.append((planned, source.locate(made)))
        except RenderNeeded:
            raise AssertionError(
                f"root {held.spec_id} {held.content_version} still needs a render once rendered"
            ) from None
        except ROOT_UNAVAILABLE as refused:
            unavailable.add(refused)
    return located


def _read_needed(
    needed: StatVarsNeeded, *, source: RootSource, unavailable: Unavailable
) -> LocatedRoot | RenderNeeded | None:
    """`None` once the root is added to `unavailable`."""
    assert needed.read is not None, "a source that defers a read says how to resolve it"
    try:
        return source.locate(needed.read())
    except RenderNeeded as rendering:
        return rendering
    except ROOT_UNAVAILABLE as refused:
        unavailable.add(refused)
        return None


def _distinct_roots(located: Sequence[tuple[PlannedRoot, LocatedRoot]]) -> list[LocatedRoot]:
    first: dict[bytes, LocatedRoot] = {}
    for _, root in located:
        first.setdefault(merge_key(root), root)
    return list(first.values())


def _read_every_root(
    located: Sequence[LocatedRoot], *, source: RootSource, cap: int, unavailable: Unavailable
) -> list[Frame]:
    """Once a root is unavailable the rest are still read, so that each such root is named, but no
    frame is kept, since nothing is computed.
    """
    frames: list[Frame] = []
    read = 0
    for root in located:
        try:
            frame = source.read(root)
        except ROOT_UNAVAILABLE as refused:
            unavailable.add(refused)
            frames.clear()
            continue
        read += frame.num_rows
        if read > cap:
            raise AnalysisTooLarge(ceiling_kind="analysis_root_rows", count=read, cap=cap)
        if not unavailable:
            frames.append(frame)
        del frame
    return frames


def comparable_frame_copies(
    locations: Sequence[StoredArtifactLocation], *, frame1_max_bytes: int
) -> list[StoredArtifactLocation]:
    """The copies a comparison prices. Its read passes over a frame1 document past the bound."""
    return [
        location
        for location in locations
        if is_canonical_frame_rendering(location.rendering)
        or (location.media_type == FRAME1_MEDIA_TYPE and location.size_bytes <= frame1_max_bytes)
    ]


@dataclass(frozen=True)
class HeldFile:
    artifact_digest: str
    recorded_frame_sha256: str | None
    location: StoredArtifactLocation


def held_file(stores: AnalysisStores, ref: FrameRef) -> HeldFile | None:
    """Raises `SnapshotRevoked` when the pair is taken down."""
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
    return HeldFile(
        artifact_digest=location.artifact_digest,
        recorded_frame_sha256=stored.version.frame_sha256,
        location=location,
    )


@dataclass(frozen=True, kw_only=True)
class StoredRead:
    """`names` are the minted variables the output digest is taken over, `None` to take none.
    `same_as` is the `cv_` the caller matches first. `price` is at the most rows a published frame
    has, since a computed pair records none.
    """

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
    frame1_max_bytes = Frame1DecodeSettings.from_env().frame1_decode_max_bytes
    return StoredRead(
        links=links,
        recorded=recorded,
        names=names,
        same_as=same_as,
        frame1_max_bytes=frame1_max_bytes,
        price=pricing.stored_frame_compare(
            comparable_frame_copies(links, frame1_max_bytes=frame1_max_bytes),
            rows=MAX_OUTPUT_ROWS,
            ledger=stores.ledger,
        ),
    )


def _read_stored(stores: AnalysisStores, read: StoredRead) -> tuple[str | None, str | None]:
    """The frame hash and output digest, from one read. The caller has a reservation of at least
    `read.price`.

    Raises:
        StoredFrameUnreadable: A copy of the stored frame does not decode and no other reads.
        Frame1PastDecodeBound: Its only readable copy is a frame1 document past the decode bound.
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


type Compared = tuple[str | None, str | None] | StoredRead
"""A pair's frame `cv_` and output digest, or the read that decides them."""


def compared_from_stored_records(
    stores: AnalysisStores,
    ref: FrameRef,
    *,
    recorded: str | None,
    facts: ComputedFacts | None = None,
    same_as: str | None = None,
) -> Compared:
    """Reads records only. The output digest is `None` when the `cv_` is `same_as`, or when the
    minted variables cannot be named or no copy of the frame is stored.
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
    """The caller has the reservation for the read `compared` may plan."""
    if not isinstance(compared, StoredRead):
        return compared
    sha256, digest = _read_stored(stores, compared)
    return _content_version_of(sha256), digest


def _recorded_execution_identity(stores: AnalysisStores, ref: FrameRef) -> str | None:
    recipe = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    identity = None if recipe is None else recipe.body.get("execution_identity")
    return identity if isinstance(identity, str) else None


def _refusal_of(
    refused: AnalysisRefused | AnalysisTooLarge | OverCeilingError,
) -> tuple[str, str]:
    if isinstance(refused, AnalysisTooLarge | OverCeilingError):
        return "over_ceiling", f"{refused.ceiling_kind}: {refused}"
    return refused.refusal.code.value, refused.refusal.message


def verify_analysis(
    derived: DerivedRoot,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
    charge: VerificationCharge = UNPRICED,
) -> Verification:
    """Compute the recipe of `derived` again and compare it with its stored frame, writing nothing.

    Refusals every instance decides alike (the engine's, and too many root or output rows) become
    the outcome. A refusal for capacity raises, since it is no verdict on the recipe.

    Raises:
        AnalysisTooLarge: The tree has more than `bounds.max_nodes` nodes.
        FrameUnavailable, RecipeFrozen, SnapshotRevoked: `derived` has no recipe or frame to read.
        CapacityOverCeiling, MintBackpressure: No verdict, for capacity.
    """
    unavailable = Unavailable()
    refusal: tuple[str, str] | None = None
    facts: ComputedFacts | None = None
    working, plan = plan_recipe(derived, source=source, max_nodes=bounds.max_nodes)
    try:
        facts = _computed_again(
            working,
            plan.roots,
            source=source,
            bounds=bounds,
            charge=charge,
            unavailable=unavailable,
        )
    except CapacityOverCeiling:
        raise
    except (AnalysisRefused, AnalysisTooLarge, OverCeilingError) as refused:
        refusal = _refusal_of(refused)
    return verified(
        facts,
        named=FrameRef(spec_id=derived.spec_id, content_version=derived.content_version),
        stores=stores,
        permit=charge.reserve,
        unavailable=unavailable,
        refusal=refusal,
        unproven=tuple(plan.shared),
    )


def _computed_again(
    working: dict[str, Any],
    roots: Sequence[PlannedRoot],
    *,
    source: RootSource,
    bounds: AnalysisBounds,
    charge: VerificationCharge,
    unavailable: Unavailable,
) -> ComputedFacts | None:
    """`None` when a root cannot be read. Records are read with no reservation, and at most one
    reservation is taken at a time, priced from records.
    """
    staged = staged_roots(roots, source=source, unavailable=unavailable, cap=bounds.max_root_rows)
    staged = _stat_vars_read(staged, source=source, unavailable=unavailable)
    bounded(staged, cap=bounds.max_root_rows)
    if not staged:
        return None
    with charge.reserve(_verification_ask(working, staged, bounds=bounds, charge=charge)):
        facts = _computed_under(
            working, staged, source=source, bounds=bounds, unavailable=unavailable
        )
    if facts is None:
        return None
    _still_served(roots, source=source, unavailable=unavailable)
    return None if unavailable else facts


def _still_served(
    roots: Sequence[PlannedRoot],
    *,
    source: RootSource,
    unavailable: Unavailable,
) -> None:
    """Add to `unavailable` each root taken down or aged out while the roots were read, so that no
    verdict reports data no longer served. Call it once the computation's reservation is given back.
    """
    for root in roots:
        try:
            source.locate(source.resolve(root.root, latest=False))
        except RenderNeeded:
            continue
        except ROOT_UNAVAILABLE as refused:
            unavailable.add(refused)


def _computed_under(
    working: dict[str, Any],
    staged: Sequence[_Staged],
    *,
    source: RootSource,
    bounds: AnalysisBounds,
    unavailable: Unavailable,
) -> ComputedFacts | None:
    """`None` when a root cannot be read. The caller has the reservation. The roots and every frame
    live only in this call, so what it returns has none of them.
    """
    located = made_in_memory(staged, source=source, unavailable=unavailable)
    if unavailable:
        # Nothing is computed, so the roots are read only to name every one that cannot be.
        _read_every_root(
            _distinct_roots(located),
            source=source,
            cap=bounds.max_root_rows,
            unavailable=unavailable,
        )
        return None
    resolved = [root for _, root in located]
    working = with_left_out(working, resolved, codes=source.code_index)
    working, merged = merged_roots(working, resolved)
    frames = _read_every_root(
        merged, source=source, cap=bounds.max_root_rows, unavailable=unavailable
    )
    if unavailable:
        return None
    return ComputedFacts.of(
        evaluated_frames(
            working,
            merged,
            frames,
            bounds=bounds,
            latest=False,
            codes=source.code_index,
            # A stored result of version 1 is computed as it was.
            rules=None,
        )
    )


def verified(
    facts: ComputedFacts | None,
    *,
    named: FrameRef,
    stores: AnalysisStores,
    permit: Permit,
    unavailable: Unavailable,
    refusal: tuple[str, str] | None,
    unproven: tuple[tuple[str, str], ...],
) -> Verification:
    """Compare the computation, if any, with the frame stored under `named`.

    The output digest decides when the `cv_`s differ, since a stored run that named a root by an
    older rule wrote other variable ids in its rows. A match is `rendering_unproven` when a root is
    marked `RENDERING_SHARED`, since its recorded options may be another request's.

    Raises:
        SnapshotRevoked: `named` is taken down.
        OverCeilingError, MintBackpressure, StoredFrameUnreadable: The stored frame cannot be read.
    """
    frame_content_version = None if facts is None else facts.frame_content_version
    held = held_file(stores, named)
    compared: Compared = (
        (None, None)
        if held is None
        else compared_from_stored_records(
            stores,
            named,
            recorded=held.recorded_frame_sha256,
            facts=facts,
            same_as=frame_content_version,
        )
    )
    with permit(compared.price) if isinstance(compared, StoredRead) else nullcontext():
        stored_cv, stored_digest = decided(stores, compared)
    outcome: VerifyOutcome
    if facts is None and unavailable:
        outcome = "roots_unavailable"
    elif stored_cv is None:
        outcome = "not_stored"
    elif facts is None:
        outcome = "different"
    elif stored_cv == frame_content_version or stored_digest == facts.output_digest:
        outcome = "rendering_unproven" if unproven else "same"
    else:
        outcome = "different"
    return Verification(
        outcome=outcome,
        frame=None if facts is None else facts.evaluation.ref,
        frame_content_version=frame_content_version,
        output_digest=None if facts is None else facts.output_digest,
        stored=named,
        stored_frame_content_version=stored_cv,
        stored_output_digest=None if facts is None else stored_digest,
        stored_execution_identity=_recorded_execution_identity(stores, named),
        execution_identity=asdict(
            current_execution_identity() if facts is None else facts.evaluation.execution_identity
        ),
        refusal_code=None if refusal is None else refusal[0],
        refusal_reason=None if refusal is None else refusal[1],
        unavailable_roots=unavailable.roots() if facts is None else (),
        unproven_roots=unproven,
    )
