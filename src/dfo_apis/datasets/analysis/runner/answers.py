from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import timedelta
from typing import Any

import rfc8785
from dfo_client_contract.analysis_summary import envelope_kind

from dfo_analysis_engine.identity.execution_identity import current_execution_identity
from dfo_analysis_engine.run.calls import CarriedFacts
from dfo_analysis_engine.run.evaluate import Evaluation, carried_through, may_add
from dfo_analysis_engine.run.one_year import carries_sums
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import Verb
from dfo_analysis_engine.spec.recipe import RECIPE_SCHEMA_VERSION, pair
from dfo_apis.datasets.analysis.published import store_published_frame
from dfo_apis.datasets.analysis.recipes.forms import recipe_hashes
from dfo_apis.datasets.analysis.recipes.store import AnswerRecord
from dfo_apis.datasets.analysis.runner.computing import (
    ANSWER_FORMAT,
    DEFAULT_BOUNDS,
    OVERLAP_CHECK_FORMAT,
    UNREADABLE_RECORD,
    ComputedFacts,
    Permit,
    evaluated,
    locate_roots,
    merged_roots,
    miss_reason,
    plan_roots,
    record_stands,
    resolve_roots,
    run_price,
    step_call,
)
from dfo_apis.datasets.analysis.runner.covering import (
    holders_digest,
    moved_roots,
    with_left_out,
)
from dfo_apis.datasets.analysis.runner.planning import (
    compact_bytes,
    described_steps,
    left_out_of,
    read_anchors_only,
    recipe_body,
)
from dfo_apis.datasets.analysis.runner.recording import (
    AnsweredFrame,
    Evaluated,
    computed_run_warnings,
    held_file,
    record_run,
    refuse_pins_without_basis,
)
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisBounds,
    AnalysisRequest,
    AnalysisResult,
    AnalysisStores,
    AnalysisTooLarge,
    DerivedRoot,
    LocatedRoot,
    ResolvedRoot,
    RootSource,
    StepNode,
    StoredHead,
    logger,
    request_policy,
    resolved_periods,
    served_exclusions,
    wire_summary,
)
from dfo_apis.datasets.models.manifest import (
    DERIVED_JUDGED,
    FactsKey,
    RecordRead,
    derived_frame_facts,
    facts_row,
)
from dfo_apis.datasets.models.recipe import (
    MAX_RECIPE_BYTES,
    Recipe,
    RecipeAnchor,
    RecipeLeftOut,
)
from dfo_apis.datasets.render.reporter_counts import overlap_policy_key
from dfo_apis.datasets.runtime.timings import phase
from dfo_apis.datasets.store_errors import DatasetsStoreUnavailable
from dfo_apis.stores.dataset_records.snapshot import StoredArtifactLocation
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR

__all__ = [
    "Answered",
    "PreparedAnalysis",
    "answer_prepared",
    "answered_prepared",
    "prepare_analysis",
    "request_key",
    "run_analysis",
    "run_prepared",
    "stored_answer",
    "stored_answered",
    "stored_heads",
]


def evaluation_recipe(evaluation: Evaluation, roots: Sequence[ResolvedRoot]) -> Recipe:
    """The recipe of `evaluation`, its left-out list cut to the room `MAX_RECIPE_BYTES` leaves
    beside the rest of the recipe.

    Raises:
        AnalysisTooLarge: The recipe exceeds `MAX_RECIPE_BYTES` even before listing the observation groups.
    """
    body = recipe_body(evaluation, roots)
    normal_hash, key = recipe_hashes(body)
    fields: dict[str, Any] = {
        "schema_version": RECIPE_SCHEMA_VERSION,
        "normal_form_hash": normal_hash,
        "replay_key": key,
        "execution_identity": body["execution_identity"],
        "tree": body["tree"],
        "roots": list(body["roots"]),
        "anchor": None
        if evaluation.resolved_periods is None
        else RecipeAnchor.model_validate(evaluation.resolved_periods.as_json()),
    }
    # `complete: false` is the longer flag, so the bare size is never under the stored one.
    bare = Recipe.model_construct(**fields, left_out=RecipeLeftOut(series=[], complete=False))
    size = compact_bytes(bare.stored_body())
    if size > MAX_RECIPE_BYTES:
        raise AnalysisTooLarge(
            ceiling_kind="analysis_recipe_bytes", count=size, cap=MAX_RECIPE_BYTES
        )
    return Recipe(**fields, left_out=left_out_of(evaluation, max_bytes=MAX_RECIPE_BYTES - size))


def with_record(summary: Mapping[str, Any], record: RecordRead | None) -> dict[str, Any]:
    """Replace `summary`'s move facts with the derived frame's record read from its link.
    Omit move facts for an empty or unread record. A minimal envelope stays as it is."""
    if envelope_kind(summary) == "minimal":
        return dict(summary)
    if record is None or record.facts is None:
        return {key: value for key, value in summary.items() if key != "move_facts"}
    # In place, so the summary's members keep their order.
    return {**summary, "move_facts": dict(record.facts)}


def _keyed_tree(node: object) -> object:
    """The working tree with each step node as its verb and arguments, the JSON a key hashes."""
    if isinstance(node, StepNode):
        return node.model_dump(mode="json", exclude={"inputs"})
    if isinstance(node, Mapping):
        return {key: _keyed_tree(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_keyed_tree(value) for value in node]
    return node


def _changes_a_sum(node: Mapping[str, Any], *, wanted: bool = False) -> bool:
    """Whether the working tree `node` has a `growth` over an `aggregate`, through any step whose
    sums the engine reads for it (`one_year.carries_sums`), so its answer may state the members
    behind the change. `wanted` is whether the step above reads the sums of `node`."""
    if "root" in node:
        return False
    step = node.get("step")
    verb = node["op_spec"]["verb"] if step is None else step.verb
    if wanted and verb == Verb.AGGREGATE:
        return True
    below = carries_sums(verb, wanted=wanted)
    return any(_changes_a_sum(child, wanted=below) for child in node["inputs"].values())


def request_key(
    working: Mapping[str, Any],
    resolved: Sequence[ResolvedRoot],
    *,
    latest: bool,
    overlapping: frozenset[str],
    holders: str | None = None,
) -> str:
    """The key a run's answer is stored under: the sha256 of the canonical JSON of the working
    tree, each resolved root's record and the version it reads (`ResolvedRoot.version`, with
    the base version a sum read), `latest`, the key of the overlapping reporters the request
    can add (`overlap_policy_key` of `overlapping`, the code index's `request_policy` over the
    roots), the execution identity and `ANSWER_FORMAT`, all a result's numbers read. Two requests under one key compute one frame and answer one body,
    so a body's `derived_roots` names the base each root was read through. The facts each
    root's move facts include (`ResolvedRoot.carried`) decide no number, so they key nothing: a
    stored answer is a hit only while the record of its frame's move facts stands against the
    facts its roots include (`stored_answer`). A release whose code index changes the overlap
    declaration of a dataset the roots read keys the same tree anew, so its request runs again
    and stores the run's warnings under its policy. A change to another dataset's
    declaration keeps the key. What a `leave_out` covers is in the working tree
    (`covering.with_left_out`), so a changed membership keys it anew too. `holders` is the digest
    of what may hold those members (`covering.holders_digest`), which decides whether the run is
    refused: a code index that adds a holder keys the request anew, so no answer stored before it
    is served. A tree checked for none has no `holders` member. A tree with a change over a sum
    (`_changes_a_sum`) keys the newest year each root's datasets report
    (`ResolvedRoot.newest_year`), since its answer says whether the change ends in it
    (`one_year.OneYearMembers.end_is_latest`): a coverage release that reports another year keys
    the request anew. Any other tree has no `newest_years` member, and reads no year.
    A `latest: "stored"` request is keyed with `latest` false, over the versions its roots
    resolved to, so it shares its key with a request naming those versions
    (`prepare_analysis`). A request whose roots pin a file (`ResolvedRoot.pinned`) adds each
    root's pin, so it never shares a key with the request that pins none; a request that
    pins nothing has no `pins` member. Nor has a tree with no step that adds values an
    `overlap_check` member (`OVERLAP_CHECK_FORMAT`)."""
    preimage = {
        "answer_format": ANSWER_FORMAT,
        "tree": _keyed_tree(working),
        "roots": [dict(root.record) for root in resolved],
        "versions": [root.version() for root in resolved],
        "latest": latest,
        "overlap_policy": overlap_policy_key(overlapping),
        "execution_identity": current_execution_identity().canonical_string(),
    }
    if may_add(working, call_of=step_call):
        preimage["overlap_check"] = OVERLAP_CHECK_FORMAT
    if holders is not None:
        preimage["holders"] = holders
    if _changes_a_sum(working):
        preimage["newest_years"] = [
            None if root.newest_year is None else root.newest_year() for root in resolved
        ]
    if any(root.pinned is not None for root in resolved):
        preimage["pins"] = [
            None if root.pinned is None else root.pinned.artifact_digest for root in resolved
        ]
    return hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()  # ty: ignore[invalid-argument-type]  # rfc8785 checks values


@dataclass(frozen=True, kw_only=True)
class PreparedAnalysis:
    """A request planned and resolved, no frame read: its working tree, its roots at the
    versions they are read at, and its request key. `latest` is the engine's policy, true only
    for a `latest: true` request: a `"stored"` request runs as a request naming the versions
    it resolved to does. `stored_recipe` says that the request is a derived root alone, so its
    tree is a stored recipe computed again."""

    working: dict[str, Any]
    resolved: tuple[ResolvedRoot, ...]
    latest: bool
    key: str
    stored_recipe: bool = False


def prepare_analysis(
    request: AnalysisRequest,
    *,
    source: RootSource,
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
    trace_id: str | None = None,
) -> PreparedAnalysis:
    """Plan `request`'s tree, resolve its roots and take its request key, reading no frame.
    Planning and resolving time under the `resolve_roots` phase, the key under `request_key`.

    Raises:
        AnalysisPending: A root is still building.
        SeveralMembers, FrameUnavailable, RecipeNotMigrated, RecipeFrozen, AnalysisTooLarge:
            As their docstrings say.
    """
    with phase("resolve_roots"):
        working, roots = plan_roots(request, source=source, bounds=bounds, stores_answer=True)
        working, roots = read_anchors_only(working, roots)
        resolved = resolve_roots(roots, source=source, latest=request.latest, trace_id=trace_id)
        working = with_left_out(
            working,
            resolved,
            codes=source.code_index,
            moved=() if request.latest is False else moved_roots(roots, resolved),
        )
        working, resolved = merged_roots(working, resolved)
    latest = request.latest is True
    with phase("request_key"):
        key = request_key(
            working,
            resolved,
            latest=latest,
            overlapping=request_policy(source.code_index, resolved),
            holders=holders_digest(working, resolved, codes=source.code_index),
        )
    return PreparedAnalysis(
        working=working,
        resolved=tuple(resolved),
        latest=latest,
        key=key,
        stored_recipe=isinstance(request.tree, DerivedRoot),
    )


def stored_heads(prepared: PreparedAnalysis) -> list[StoredHead]:
    """The stored head of each dataset `prepared`'s roots resolved to under `latest:
    "stored"`, once per dataset, in the order its roots first reach it; empty for any other
    request."""
    heads: dict[str, StoredHead] = {}
    for root in prepared.resolved:
        if root.head is not None:
            heads.setdefault(root.head.spec_id, root.head)
    return list(heads.values())


@dataclass(frozen=True)
class Answered:
    """An answer body and the record of its frame's move facts its summary states, read once,
    so a response embedding the derived manifest states the same record there
    (`doors.analysis._ready`); `None` for a record this build does not read, and for a summary
    cut to its minimal envelope, which states none, whether or not the body has the summary
    (`MINIMAL_SUMMARY`). `recheck` says that a stored answer's check of what its sums count twice
    failed `UNCHECKED_FOR` ago or longer, so a caller runs the tree again, and serves this answer
    where that run cannot start or fails."""

    body: dict[str, Any]
    record: RecordRead | None
    recheck: bool = False


def stored_answer(
    prepared: PreparedAnalysis,
    *,
    stores: AnalysisStores,
    summary: bool = True,
    on_hit: Callable[[str, str, StoredArtifactLocation], None] | None = None,
) -> dict[str, Any] | None:
    """The body of `stored_answered`, else `None`. One due a new check is served as it is.

    Raises:
        As `stored_answered`.
    """
    answered = stored_answered(prepared, stores=stores, summary=summary, on_hit=on_hit)
    return None if answered is None else answered.body


def stored_answered(
    prepared: PreparedAnalysis,
    *,
    stores: AnalysisStores,
    summary: bool = True,
    on_hit: Callable[[str, str, StoredArtifactLocation], None] | None = None,
) -> Answered | None:
    """The body stored under `prepared`'s key, with the record its summary states (`Answered`),
    while its frame file is still served at the digest the body's ref names, its ref names the recipe hashes stored with the pair, and the record
    of the frame's move facts on that file's link, read under the serving stamp
    (`manifest_models.derived_frame_facts`), stands against the request's roots
    (`record_stands`), else `None`. An answer whose check of what its sums count twice failed says
    so once it is `UNCHECKED_FOR` old (`Answered.recheck`). A record that does not stand, unread or
    read, is a miss with or without the summary, logged with its reason. A hit's summary states the record's
    facts (`with_record`). With `summary` false the body is read without its `summary`
    (`RecipeStore.read_answer`). A hit calls `on_hit` with the pair the body names and its
    frame file's location, which the door hands to the renewal of a file near the end of its
    working-tier retention (`operations.renewal.renew_if_expiring`). The read, the file check
    and `on_hit` time under the `stored_answer` phase.

    Raises:
        SnapshotRevoked: The pair the body names is taken down.
    """
    with phase("stored_answer"):
        stored = stores.recipe_store.read_answer(request_key=prepared.key, summary=summary)
        if stored is None:
            return None
        basis = dict(stored.facts_basis or {})
        recheck = False
        if basis.pop(OVERLAP_UNCHECKED, False):
            assert stored.recorded_at is not None  # every row read has one
            recheck = stores.now() - stored.recorded_at >= UNCHECKED_FOR
        held = held_file(
            stores, FrameRef(spec_id=stored.spec_id, content_version=stored.content_version)
        )
        body: dict[str, Any] = dict(stored.body)
        member = body["ref"]["members"][0]
        if held is None or held.artifact_digest != member["artifact"]["digest"]:
            return None
        # A body naming recipe hashes its pair does not contain, as after a rewrite that moved
        # them, would hand out a ref no replay finds, so it is a miss whatever wrote it.
        if stored.recipe is None or dict(member["spec"]["recipe"]) != dict(stored.recipe):
            return None
        record = derived_frame_facts(
            stores.version_writer.read_derived_facts(
                subject_id=stored.spec_id,
                content_version=stored.content_version,
                artifact_digest=held.artifact_digest,
                stamp=stores.facts_stamp,
            ),
            subject_id=stored.spec_id,
            artifact_digest=held.artifact_digest,
        )
        if record is None or not record_stands(record, basis or None, prepared.resolved):
            logger.info(
                "datasets_analysis_facts_miss reason=%s request_key=%s spec_id=%s "
                "content_version=%s",
                miss_reason(record, basis or None),
                prepared.key,
                stored.spec_id,
                stored.content_version,
            )
            return None
        if "summary" in body:
            body["summary"] = wire_summary(with_record(body["summary"], record))
            body |= served_exclusions(body["summary"], body["exclusions"])
        if on_hit is not None:
            on_hit(stored.spec_id, stored.content_version, held.location)
        stated = None if basis.get(MINIMAL_SUMMARY) else record
        return Answered(body=body, record=stated, recheck=recheck)


def run_prepared(
    prepared: PreparedAnalysis,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    trace_id: str | None = None,
) -> AnalysisResult:
    """Compute and store `prepared`'s tree, write the record of its frame's move facts on the
    frame file's link (`_recorded_facts`), then store its body under `prepared.key` with its
    facts basis (`facts_basis`), which a later request under the key checks the record against
    (`stored_answer`). The result has no frame. A caller answering a request takes
    `answer_prepared`.

    Raises:
        AnalysisRefused: The engine refuses the tree.
        AnalysisTooLarge, AnalysisStoreDiverges: As their docstrings say.
        SnapshotRevoked: The pair the tree computes is taken down.
    """
    result, _ = _run_prepared(
        prepared, source=source, stores=stores, bounds=bounds, permit=permit, trace_id=trace_id
    )
    return result


def answer_prepared(
    prepared: PreparedAnalysis,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    trace_id: str | None = None,
) -> dict[str, Any]:
    """The body `run_prepared`'s result answers (`AnalysisResult.body`), the one stored under
    its request key.

    Raises:
        As `run_prepared`.
    """
    return answered_prepared(
        prepared, source=source, stores=stores, bounds=bounds, permit=permit, trace_id=trace_id
    ).body


def answered_prepared(
    prepared: PreparedAnalysis,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    trace_id: str | None = None,
) -> Answered:
    """`answer_prepared`'s body with the record its summary states (`AnalysisResult.record`).

    Raises:
        As `run_prepared`.
    """
    result, body = _run_prepared(
        prepared, source=source, stores=stores, bounds=bounds, permit=permit, trace_id=trace_id
    )
    return Answered(body=body, record=None if _states_minimal(body) else result.record)


def _run_prepared(
    prepared: PreparedAnalysis,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds,
    permit: Permit,
    trace_id: str | None,
) -> tuple[AnalysisResult, dict[str, Any]]:
    """`run_prepared`'s result and its answer body. The run reads its roots, computes and
    stores its frame under `permit` of its price (`run_price`), which refuses past the
    caller's class cap before it reserves, and hands on no frame (`_stored_run`). Every record
    it reads and writes it reads and writes with nothing: the frame and recipe
    (`record_run`), then the record of the frame's move facts (`_recorded_facts`). The body's
    summary states that record as the link has it after the write, so a response states what
    the link has, also when a concurrent run of the same pair wrote last. It stores the body
    under the request key last, with its facts basis (`_stored_basis`)."""
    with phase("locate_roots"):
        located = locate_roots(prepared.resolved, source=source, cap=bounds.max_root_rows)
    price = run_price(prepared.working, located, bounds=bounds, ledger=stores.ledger)
    with permit(price):
        evaluated = _stored_run(prepared, located, source=source, stores=stores, bounds=bounds)
    stored = record_run(evaluated, stores, permit=permit, trace_id=trace_id)
    facts = evaluated.facts
    with phase("record_facts"):
        record = _recorded_facts(facts, stored, stores)
    evaluation = replace(
        facts.evaluation,
        ref=stored.ref,
        tree={**facts.evaluation.tree, "frame": pair(stored.ref)},
        shape=facts.evaluation.shape.model_copy(
            update={
                **pair(stored.ref),
                "frame_content_version": stored.frame_content_version,
            }
        ),
        summary={
            **with_record(facts.evaluation.summary, record),
            **pair(stored.ref),
            "frame_content_version": stored.frame_content_version,
        },
    )
    result = AnalysisResult(
        evaluation=evaluation,
        frame_content_version=stored.frame_content_version,
        output_digest=facts.output_digest,
        artifact_digest=stored.artifact_digest,
        roots=facts.roots,
        resolved_periods=resolved_periods(
            evaluation.tree,
            period=None
            if evaluation.resolved_periods is None
            else evaluation.resolved_periods.period,
            rule=None if evaluation.resolved_periods is None else evaluation.resolved_periods.rule,
        ),
        created=stored.created,
        recipe=stored.recipe,
        record=record,
    )
    body = result.body()
    with phase("write_answer"):
        stores.recipe_store.write_answer(
            AnswerRecord(
                request_key=prepared.key,
                spec_id=stored.ref.spec_id,
                content_version=stored.ref.content_version,
                body=body,
                facts_basis=_stored_basis(facts, record, minimal=_states_minimal(body)),
            )
        )
    return result, body


def _stored_run(
    prepared: PreparedAnalysis,
    located: Sequence[LocatedRoot],
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds,
) -> Evaluated:
    """Read `located`, compute `prepared`'s tree, take its recipe and step list, and store its
    frame at the evaluated pair as its canonical frame and frame file through a deferred view
    of the artefact store (`doors.publish.store_published_frame`), recording nothing. The
    caller has the run's reservation, and the frames read and computed live only in this
    call, so what it returns has none of them.

    Raises:
        AnalysisRefused: The engine refuses the tree, or `op_spec_invalid` for a tree pinning a
            constant-price unit that names no deflation basis (`refuse_pins_without_basis`),
            before anything is stored.
        AnalysisTooLarge: As `evaluated` and `evaluation_recipe`.
    """
    computed = evaluated(
        prepared.working,
        located,
        source=source,
        bounds=bounds,
        latest=prepared.latest,
        enrichment=stores.enrichment,
        adds_ratios=prepared.stored_recipe,
    )
    evaluation, roots = computed.evaluation, computed.roots
    refuse_pins_without_basis(evaluation.tree)
    recipe = evaluation_recipe(evaluation, roots)
    steps = described_steps(evaluation, roots)
    run_warnings = computed_run_warnings(computed)
    with phase("store_frame"):
        stored = store_published_frame(
            frame=evaluation.frame,
            spec_id=evaluation.ref.spec_id,
            content_version=evaluation.ref.content_version,
            artifact_store=stores.artifact_store,
            site=stores.site,
            prepared_at=stores.now(),
        )
    return Evaluated(
        facts=ComputedFacts.of(computed),
        recipe=recipe,
        steps=steps,
        stored=stored,
        run_warnings=run_warnings,
    )


MINIMAL_SUMMARY = "minimal_summary"
"""The member of an answer's facts basis a run sets when the answer's summary is cut to its
minimal envelope, which states no move facts, so a hit read without its summary embeds a
derived manifest stating none as one read with it does (`Answered`)."""


OVERLAP_UNCHECKED = "overlap_unchecked"
"""The member of an answer's facts basis a run sets when its check of what its sums count twice
failed, as when the graph did not answer. It is the one member of the basis of an answer whose
summary states no move facts."""

UNCHECKED_FOR = timedelta(minutes=15)
"""How long an answer marked `OVERLAP_UNCHECKED` is served before a request runs its tree again
(`Answered.recheck`)."""


def _states_minimal(body: Mapping[str, Any]) -> bool:
    """Whether `body`, an answer as computed, contains a summary reduced to its minimal envelope."""
    return envelope_kind(body["summary"]) == "minimal"


def _stored_basis(
    computed: ComputedFacts, record: RecordRead | None, *, minimal: bool
) -> Mapping[str, Any] | None:
    """`computed`'s facts basis, marked `OVERLAP_UNCHECKED` when its check failed,
    `MINIMAL_SUMMARY` when `minimal`, and
    `UNREADABLE_RECORD` with what its result copied from its roots when `record`, its
    record read back, is one this build cannot read."""
    unchecked = {OVERLAP_UNCHECKED: True} if computed.overlap_check == "failed" else {}
    basis = computed.facts_basis
    if basis is None:
        return unchecked or None
    marked = {**basis, **unchecked, **({MINIMAL_SUMMARY: True} if minimal else {})}
    if record is None or record.readable:
        return marked
    carried = carried_through(
        basis["carry"],
        {index: root.carried or CarriedFacts() for index, root in enumerate(computed.roots)},
    )
    return {**marked, UNREADABLE_RECORD: asdict(carried)}


def _recorded_facts(
    computed: ComputedFacts, stored: AnsweredFrame, stores: AnalysisStores
) -> RecordRead | None:
    """Write the record of the move facts of `computed`'s frame, its top step's summary facts,
    for the frame file `stored` names, under the derived stamp, in place of the record under
    that stamp, a read of none for a result stating none
    (`VersionRecordWriter.store_derived_facts`). Return the record as stored after the write
    (`manifest_models.derived_frame_facts`), `None` when none stands this build reads. The
    last run to write under a stamp wins. Logs one `datasets_analysis_facts_record` line: `weak`,
    with `unread`, the roots with no facts whose file a later run may yet read
    (`ResolvedRoot.facts_unread`): a listed bare frame-layout Parquet file with no move facts
    row under the serving key (`move_facts_refill.refill_due`), or a rendering's file with
    none (`recorded.RecordedRenderings.linked_facts`); `full` when there is none; and
    `unwritten` when the version links no such file, so the next request of the answer does not find a
    record and may compute again.

    A failed write is logged and returns `None`: the frame stands and the answer states no
    move facts. The file keeps the record it had, which may be an older run's under the same
    stamp, which the derived manifest route then states; the next request of the answer checks
    that record against its roots (`record_stands`) and computes again when it does not stand.
    """
    ref = stored.ref
    try:
        write = stores.version_writer.store_derived_facts(
            subject_id=ref.spec_id,
            content_version=ref.content_version,
            artifact_digest=stored.artifact_digest,
            move_facts=facts_row(
                artifact_digest=stored.artifact_digest,
                key=FactsKey(stamp=stores.facts_stamp, judged=DERIVED_JUDGED),
                facts=computed.evaluation.summary.get("move_facts"),
            ),
        )
    except DatasetsStoreUnavailable:
        logger.warning(
            "datasets_analysis_facts_record_failed spec_id=%s content_version=%s",
            ref.spec_id,
            ref.content_version,
            exc_info=True,
        )
        return None
    unread = sum(1 for root in computed.roots if root.facts_unread)
    outcome = "unwritten" if write.updated == 0 else "weak" if unread else "full"
    logger.info(
        "datasets_analysis_facts_record outcome=%s spec_id=%s content_version=%s unread=%d",
        outcome,
        ref.spec_id,
        ref.content_version,
        unread,
        extra={
            JSON_FIELDS_ATTR: {
                "event": "datasets_analysis_facts_record",
                "outcome": outcome,
                "spec_id": ref.spec_id,
                "content_version": ref.content_version,
                "unread": unread,
            }
        },
    )
    return derived_frame_facts(
        write.stored,
        subject_id=ref.spec_id,
        artifact_digest=stored.artifact_digest,
        written=True,
    )


def run_analysis(
    request: AnalysisRequest,
    *,
    source: RootSource,
    stores: AnalysisStores,
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    trace_id: str | None = None,
) -> AnalysisResult:
    """Prepare, compute and store `request`'s tree. See the module docstring.

    Raises:
        AnalysisRefused: The engine refuses the tree.
        AnalysisPending: A root is still building.
        SeveralMembers, FrameUnavailable, AnalysisTooLarge: As their docstrings say.
    """
    prepared = prepare_analysis(request, source=source, bounds=bounds, trace_id=trace_id)
    return run_prepared(
        prepared, source=source, stores=stores, bounds=bounds, permit=permit, trace_id=trace_id
    )
