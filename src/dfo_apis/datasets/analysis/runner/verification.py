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
    """A root a verification cannot read at the version it names: the Datasets code a run
    refuses it with (`artifact_expired` once its stored frame or file has aged out,
    `snapshot_revoked` once its version is taken down), and why."""

    spec_id: str
    content_version: str
    code: str
    reason: str

    @classmethod
    def of(cls, refused: FrameUnavailable | SnapshotRevoked) -> UnavailableRoot:
        """The root `refused` names."""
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
    """What `verify_analysis` found. `frame` and `frame_content_version` are the pair the
    computation named and its frame's `cv_`, `None` when a root could not be read or the
    computation was refused. `stored` and `stored_frame_content_version` are the pair verified
    and the `cv_` of the frame stored under it, `None` when no frame file is served there;
    `stored_execution_identity` is the execution identity its recipe records.
    `stored_output_digest` is the stored frame's output digest, read when the two `cv_`s
    differ, else `None`. `execution_identity` is the engine's that computed `frame`.
    `refusal_code` and `refusal_reason` are the refusal the computation met, the engine's code
    or `over_ceiling` with its ceiling kind, else `None`. `unproven_roots` are the dataset
    pairs of the roots the recipe marks `RENDERING_SHARED`, whatever the outcome. See `verify_analysis` for the outcome."""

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
    """Every root a verification cannot read, each named once by its pair, in the order met."""

    def __init__(self) -> None:
        self._roots: dict[tuple[str, str], UnavailableRoot] = {}

    def add(self, refused: FrameUnavailable | SnapshotRevoked) -> None:
        """Name the root `refused` names."""
        root = UnavailableRoot.of(refused)
        self._roots.setdefault((root.spec_id, root.content_version), root)

    def __bool__(self) -> bool:
        return bool(self._roots)

    def roots(self) -> tuple[UnavailableRoot, ...]:
        return tuple(self._roots.values())


type _Staged = tuple[PlannedRoot, LocatedRoot | RenderNeeded]
"""A planned root of a verification, located from records, or beside the `RenderNeeded` that
resolves it reading a column or rendering (`staged_roots`)."""


def _needed_key(needed: RenderNeeded) -> tuple[object, ...]:
    """What makes two roots a render resolves one root of the run: the rendering of the
    version they render, which makes one record a run merges (`merge_key`). A rendering is made in memory
    once per key (`made_in_memory`), so it is counted and priced once, at the largest `rows`
    a root under the key names (`bounded`). Roots whose options wait on their version's
    statistical variables (`StatVarsNeeded`) are keyed by the version and their options.
    Each names the fewest rows the records say it can be read
    with (`StatVarsNeeded.rows`), so the bound before any column is read refuses no tree the
    run computes. `_computed_again` bounds them again under exact keys once their `stat_var`
    columns are read (`_stat_vars_read`), before any frame is read (`_computed_under`)."""
    if isinstance(needed, StatVarsNeeded):
        return (
            "stat_vars",
            needed.spec_id,
            needed.content_version,
            rfc8785.dumps(needed.options),
        )
    return ("render", needed.spec_id, needed.content_version, rfc8785.dumps(needed.options))


def bounded(staged: Sequence[_Staged], *, cap: int) -> None:
    """Refuse `staged` when its roots will contain more than `cap` rows: a located root's recorded
    rows, once for the roots `merged_roots` makes one (`merge_key`), and the roots a column
    read or render resolves, once per `_needed_key`, at the largest rows a `RenderNeeded` under
    the key names.

    Raises:
        AnalysisTooLarge: The roots will have more than `cap` rows.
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
    """How a verification prices its reservations (`verify_analysis`). `cap` is the most its
    caller's class may reserve (`pricing.class_cap`), `None` where no ledger bounds it. `reserve`
    takes a reservation of the price it is given."""

    cap: int | None
    reserve: Callable[[Price], AbstractContextManager[object]]


UNPRICED = VerificationCharge(cap=None, reserve=lambda _price: nullcontext())
"""A verification charge for a caller with no ledger: it reserves nothing."""


def _verification_ask(
    working: Mapping[str, Any],
    staged: Sequence[_Staged],
    *,
    bounds: AnalysisBounds,
    charge: VerificationCharge,
) -> Price:
    """The price of a verification's computation of `working` over `staged`, its roots
    located or planned once their statistical variables are read, priced as a run's (`pricing.analysis`):
    each located root's read, once per root the run reads (`merge_key`), and each in-memory
    rendering at its charge (`RenderNeeded.charge`) once per rendering (`_needed_key`),
    the most when two roots share one, since every root is alive while the tree computes,
    with the engine term over their rows (`RenderNeeded.rows`).

    Raises:
        CapacityOverCeiling: `bytes`, when the price passes `charge.cap`.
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
    """The most rows each root of `working` is read with, by its index: a root a render
    resolves at its `RenderNeeded.rows`, a located root at its recorded rows. `None`
    when `staged` leaves a root of `working` out, as it does a root found unavailable, since
    its entries then differ from the tree's root indices."""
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
    """Each root resolved at the version it names with renders deferred and located, reading
    no frame, in `roots`' order, beside the root it was planned as: a root whose options or
    version are known only once a column is read or a rendering made stays as the
    `RenderNeeded` that resolves it (`_stat_vars_read`, `made_in_memory`). A root that
    cannot be read
    (`ROOT_UNAVAILABLE`) is added to `unavailable` and the rest are still resolved. The
    refusals the records decide come here, before any reservation: the source's (a
    rendering's stored render plan, a frame1 document past its decode bound) and the root-row
    bound (`bounded`).

    Raises:
        AnalysisTooLarge: The roots will have more than `cap` rows.
        OverCeilingError: As `RootSource.locate`, or a deferred rendering's bounds.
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
    """`staged` with each root waiting on its version's statistical variables resolved, in order: its
    `stat_var` column read under a separate reservation (`StatVarsNeeded.read`,
    `pricing.stat_var_read`), and the root resolved again from records with nothing, then
    located, or left as the `RenderNeeded` its statistical variables name, whose plan its records gave. A
    root that cannot be read is added to `unavailable`.

    Raises:
        CapacityOverCeiling: `bytes`, a column read's price passes the caller's class cap.
        MintBackpressure: A column read's reservation cannot be taken now.
        OverCeilingError: As the column read's bounds and a deferred rendering's.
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
    """`staged`, each root a rendering resolves made in memory from the plan its records gave
    (`RenderNeeded.read`) and located, reading no record, each beside the root it was planned
    as, in order. Roots of one rendering (`_needed_key`) share the rendering made for
    the first of them. The caller has the verification's reservation, which prices each
    rendering once. A root that cannot be read is added to `unavailable`.

    Raises:
        AssertionError: A rendering made still needs a render, which a source rendering in
            memory never asks for.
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
    """`needed` resolved through its `read` and located, the `RenderNeeded` that read names in
    its place, or `None` once the root is added to `unavailable`."""
    assert needed.read is not None, "a source that defers a read says how to resolve it"
    try:
        return source.locate(needed.read())
    except RenderNeeded as rendering:
        return rendering
    except ROOT_UNAVAILABLE as refused:
        unavailable.add(refused)
        return None


def _distinct_roots(located: Sequence[tuple[PlannedRoot, LocatedRoot]]) -> list[LocatedRoot]:
    """`located`, the roots `merged_roots` makes one read once, in the order first met."""
    first: dict[bytes, LocatedRoot] = {}
    for _, root in located:
        first.setdefault(merge_key(root), root)
    return list(first.values())


def _read_every_root(
    located: Sequence[LocatedRoot], *, source: RootSource, cap: int, unavailable: Unavailable
) -> list[Frame]:
    """The frames of `located`, read in turn, as `read_roots` reads them. A root whose frame
    is gone is added to `unavailable` and the rest are still read, so each is named. Once
    `unavailable` names a root, from this read or from resolving, no frame is kept, since
    nothing is computed: each frame read is dropped before the next read.

    Raises:
        AnalysisTooLarge: The roots read have more than `cap` rows.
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
    """The links of a pair a read of its stored frame may request
    (`render.linked_stored_frame`): its canonical frames, and its frame1 documents within
    `frame1_max_bytes`, which the read passes over unread past it. These are the copies a
    comparison prices (`pricing.stored_frame_compare`)."""
    return [
        location
        for location in locations
        if is_canonical_frame_rendering(location.rendering)
        or (location.media_type == FRAME1_MEDIA_TYPE and location.size_bytes <= frame1_max_bytes)
    ]


@dataclass(frozen=True)
class HeldFile:
    """A recorded pair's servable frame file's digest, the frame hash its version records
    (`StoredVersion.frame_sha256`), and the file's location."""

    artifact_digest: str
    recorded_frame_sha256: str | None
    location: StoredArtifactLocation


def held_file(stores: AnalysisStores, ref: FrameRef) -> HeldFile | None:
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
    return HeldFile(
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
            rows=MAX_OUTPUT_ROWS,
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
    """The frame-grammar `cv_` of the frame the pair `ref` stores, by its frame hash,
    `recorded` when its record has one, and, given the `facts` of a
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


def _recorded_execution_identity(stores: AnalysisStores, ref: FrameRef) -> str | None:
    """The execution identity the recipe stored under the pair `ref` records, `None` when it
    records none."""
    recipe = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    identity = None if recipe is None else recipe.body.get("execution_identity")
    return identity if isinstance(identity, str) else None


def _refusal_of(
    refused: AnalysisRefused | AnalysisTooLarge | OverCeilingError,
) -> tuple[str, str]:
    """The code and reason a verification records for a refused computation: `over_ceiling` for
    a size ceiling, else the engine's code."""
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
    """Compute the recipe of `derived` again at the versions its roots name and compare it with the
    frame stored under `derived`. Writes nothing.

    It runs in phases, and has at most one reservation at a time, each priced from records
    for one phase's peak, and nothing between them (`_computed_again`):

    1. With nothing, the tree is planned and its roots resolve with renders deferred and are
       located from records (`staged_roots`), so every refusal the records decide comes first:
       a rendering's stored render plan, a frame1 document past its decode bound, and the rows
       the roots record past `bounds.max_root_rows`, a root whose options wait on its version's
       statistical variables counted once per rendering.
    2. The `stat_var` column of each such version is read, each under a separate reservation
       (`pricing.stat_var_read`), and the root resolved again from records with nothing,
       its rendering planned (`_stat_vars_read`). The roots are bounded again with exact keys.
    3. With nothing, the computation is priced as a run's (`_verification_ask`): the base,
       each root read from a file, each rendering made in memory at its charge
       (`current.plan_unstored`), and the engine and join terms over their rows. A price past
       `charge.cap` raises `too_many_rows` (`bytes`) before any read.
    4. Under one reservation of that price (`charge.reserve`), taken only if any root will be
       read, each rendering is made in memory from its plan, reading no record
       (`made_in_memory`), the roots are read and the tree is computed. The reservation hands
       on the computation's facts and no frame.
    5. With nothing, every root is resolved again from records (`_still_served`). A root
       taken down or aged out since it was staged makes the verification `roots_unavailable`,
       and the computed facts are dropped.
    6. With nothing, the records of `derived` are read, and its stored frame is planned, read
       only for a pair recording no frame hash or when the `cv_`s differ and the output digest
       decides. It is read under one reservation priced on its links
       (`pricing.stored_frame_compare`) (`verified`).

    Records can change between phases, as a root's frame ages out after its plan, and the later
    phase finds what it reads then: the root is unavailable, or the read refuses. Phase 5 finds
    a root taken down while the roots were read. A reservation that cannot be taken raises as
    it does, so a verification answers no outcome without the reservation its reads need, and
    one refused between phases discards only its computation, since it writes nothing.

    A refusal for capacity is no verdict on the computation, so it raises and the verification
    answers no outcome: a price past the class cap, a frame1 document past the decode bound,
    which the process derives from its flat charge (`render.Frame1PastDecodeBound`), and a
    frame past the fold ceiling, which it derives from its outside class's cap
    (`render.FoldPastCeiling`), each a `ledger.CapacityOverCeiling`, or a `MintBackpressure`. Only a refusal the computation's
    content decides becomes an outcome: the engine's, and the bounds the settings fix alike
    for every instance, never from its memory: `bounds.max_nodes`, `bounds.max_root_rows` and
    `pricing.MAX_OUTPUT_ROWS`.

    The outcome is:

    - `same`: the frame `cv_`s match, or the output digests do, and the recipe marks no root
      `RENDERING_SHARED`. A stored run that named a root under an earlier derivation of
      `analysis_roots.frame_ref_for` wrote its minting steps' rows under other `ops_` ids, so
      its bytes differ from a reproducing computation's while its output digest, which names
      those variables by what was computed, matches.
    - `rendering_unproven`: they match as for `same`, but the recipe marks a root
      `RENDERING_SHARED`, so its recorded options may be another request's, and which rendering
      the stored frame was computed from cannot be proved. Those roots are named in
      `unproven_roots`, and the comparison is kept in the `cv_` and digest fields. It does not
      sign the frame off as reproducing.
    - `different`: neither matches, or the computation is refused (the engine's refusal, or
      `over_ceiling` for roots or an output past their bounds, neither a capacity refusal)
      while a frame is stored under `derived`. The refusal is recorded in
      `refusal_code` and `refusal_reason`.
    - `roots_unavailable`: a root cannot be read at its version, its stored frame or file
      aged out or its version taken down, and nothing is computed. Every root is still
      resolved and read, the frames read dropped, so every such root is named in
      `unavailable_roots`, until the roots pass `bounds.max_root_rows`. Then `refusal_code` is
      `over_ceiling` and the roots past the bound are neither read nor named.
    - `not_stored`: no frame file is served under `derived`.

    Raises:
        AnalysisTooLarge: The tree has more than `bounds.max_nodes` nodes.
        FrameUnavailable: `derived` has no stored recipe, or one that names a rendering this
            runner does not read.
        RecipeFrozen: The recipe is no recipe the runner reads, or is accepted as
            frozen with a root that states a scope (`recipe_roots`).
        SnapshotRevoked: `derived` is taken down.
        CapacityOverCeiling: `bytes` or `rows`, a refusal for capacity, as above,
            `render.Frame1PastDecodeBound` and `render.FoldPastCeiling` among them.
        MintBackpressure: A reservation cannot be taken now.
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
    """The facts of the tree `working` computed again over `roots`, or `None` when a root
    cannot be read, by phases 1 to 5 of `verify_analysis`: the roots staged from records
    with nothing (`staged_roots`), their statistical variables read each under a separate reservation
    (`_stat_vars_read`), the computation priced from records with nothing
    (`_verification_ask`), computed under one reservation of that price (`_computed_under`),
    and every root resolved again from records with nothing (`_still_served`).

    Raises:
        As `staged_roots`, `_stat_vars_read`, `_verification_ask`, `_computed_under` and
        `RootSource.resolve`.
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
    """Add to `unavailable` each of `roots` that cannot resolve from records at the
    version it names, read with nothing once the computation's reservation is given back.
    A root's version taken down or its file aged out while the roots were read (`ROOT_UNAVAILABLE`)
    is found here whether it was read from a file or made in memory, so a verdict never
    reports data unavailable from its roots. A root that resolves with a render deferred is
    still served, and nothing is read or rendered.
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
    """The facts of the tree `working` computed over `staged`, or `None` when a root cannot
    be read. The caller has the verification's reservation: each rendering is made in memory
    from its plan (`made_in_memory`) and every frame is read under it, reading no record. The
    located roots, with any rendering made in memory, the root frames and the computed frame
    live only in this call, so what it returns has none of them.

    Raises:
        As `made_in_memory`, `_read_every_root` and `evaluated_frames`.
    """
    located = made_in_memory(staged, source=source, unavailable=unavailable)
    if unavailable:
        # Nothing is computed, so the roots are read only to name every one that cannot be,
        # each merged root once, as the run reads it.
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
            # A stored result of version 1 is computed as it was, with no question.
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
    """The verification of the computation whose `facts` are given, or of none, against the
    frame stored under `named` (`verify_analysis`). Its records are read with nothing, and the
    stored frame is read at most once, its frame hash and its output digest taken from that one
    read (`compared_from_stored_records`, `decided`) under a reservation of its price. The output
    digest is taken only when the `cv_`s differ. With no computation, `named` is compared by its
    frame `cv_` alone. A match answers `rendering_unproven` when `unproven` names a root the recipe
    marks `RENDERING_SHARED`.

    Raises:
        SnapshotRevoked: `named` is taken down.
        StoredFrameUnreadable: As `_read_stored`.
        OverCeilingError, MintBackpressure: The stored frame's read cannot be reserved, or its
            only readable copy is a frame1 document past the decode cap
            (`render.Frame1PastDecodeBound`).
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
