from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, replace
from typing import Any, overload

from dfo_client_contract.analysis_summary import BOUNDED_MEMBER
from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.definition.lines import STAT_VAR_PREFIX
from dfo_analysis_engine.identity.execution_identity import current_execution_identity
from dfo_analysis_engine.kernel.columnar import distinct
from dfo_analysis_engine.kernel.memberships import Memberships
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.refusal import Refusal as EngineRefusal
from dfo_analysis_engine.refusal import RefusalCode as EngineRefusalCode
from dfo_analysis_engine.run.calls import CarriedFacts, facts_stand
from dfo_analysis_engine.run.evaluate import (
    Evaluation,
    Policy,
    RootFrame,
    StepCall,
    carried_through,
    evaluate,
    latest_period_of,
    may_add,
    verb_of,
)
from dfo_analysis_engine.run.one_year import RootRead, newest_known
from dfo_analysis_engine.spec.frame_ref import FrameRef
from dfo_analysis_engine.spec.op_spec import Verb
from dfo_apis.datasets.admission import pricing
from dfo_apis.datasets.admission.ledger import ByteLedger
from dfo_apis.datasets.admission.pricing import Price
from dfo_apis.datasets.analysis.counted_twice import (
    OverlapCheck,
    OverlapReads,
    named_overlaps,
    run_memberships,
)
from dfo_apis.datasets.analysis.published import PUBLISH_MAX_ROWS
from dfo_apis.datasets.analysis.recipes.forms import (
    ROOT_RECORD_MEMBERS,
    anchors_by_record,
    canonical_tree,
    root_merge_key,
    with_root_index,
)
from dfo_apis.datasets.analysis.recipes.output_digest import (
    minted_variable_names,
    output_digest,
    stat_vars,
)
from dfo_apis.datasets.analysis.runner.covering import (
    moved_roots,
    source_core_contributors,
    source_covers,
    with_left_out,
)
from dfo_apis.datasets.analysis.runner.planning import (
    Engine,
    Plan,
    PlannedRoot,
    asked_populations,
    fill_literals,
    fill_populations,
    plan_node,
    renumbered,
    roots_under,
)
from dfo_apis.datasets.analysis.runner.requests import (
    ANCHOR_ROOTS,
    STAT_VAR_WORD,
    AnalysisBounds,
    AnalysisPending,
    AnalysisRequest,
    AnalysisStores,
    AnalysisTooLarge,
    EvaluationFacts,
    HeadsUnsettled,
    Latest,
    LocatedRoot,
    RenderNeeded,
    ResolvedRoot,
    RootSource,
    SourceRules,
    StepNode,
    party_total_members,
)
from dfo_apis.datasets.models.manifest import RecordRead
from dfo_apis.datasets.render.reporter_counts import overlapping_reporters
from dfo_apis.datasets.runtime.timings import phase
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup

__all__ = [
    "ANSWER_FORMAT",
    "Computed",
    "compute_analysis",
    "matched_root_variables",
    "merged_roots",
    "plan_roots",
    "resolve_roots",
]


DEFAULT_BOUNDS = AnalysisBounds()


def plan_roots(
    request: AnalysisRequest,
    *,
    source: RootSource,
    bounds: AnalysisBounds,
    stores_answer: bool = False,
    pinned_records: bool = False,
) -> tuple[dict[str, Any], list[PlannedRoot]]:
    """The working tree of `request` and its roots, derived roots expanded, each request root
    that states no `groupby` with the words the steps over it name (`PlannedRoot`).
    `stores_answer` is whether the run stores its answer (`prepare_analysis`), so it expands a
    derived root, at any depth, when its recipe is `Replayable`, and when it is `Settleable`
    only with `bounds.refuse_unmigrated_recipes` off (`_recipe_roots`). A run
    storing nothing, as `maintenance diff-recipes` and `verify` compute, reads any recipe whose
    roots it reads and none of whose roots states a scope, and with `pinned_records`, as
    archived replay reads it, pins each of those roots to the file its record names.

    Raises:
        SeveralMembers: A ref input has several members.
        FrameUnavailable: A derived root's recipe is not stored, or reads a root in a rendering
            the runner does not reproduce.
        RecipeNotMigrated, RecipeFrozen: As `_recipe_roots` raises them.
        AnalysisTooLarge: The tree has more than `bounds.max_nodes` nodes.
    """
    tree, plan = planned_request(
        request,
        source=source,
        bounds=bounds,
        stores_answer=stores_answer,
        pinned_records=pinned_records,
    )
    return tree, plan.planned()


def planned_request(
    request: AnalysisRequest,
    *,
    source: RootSource,
    bounds: AnalysisBounds,
    stores_answer: bool,
    pinned_records: bool = False,
) -> tuple[dict[str, Any], Plan]:
    """The working tree of `request` and the plan that walked it, as `plan_roots` plans
    them."""
    plan = Plan(
        max_nodes=bounds.max_nodes,
        rolling_tree=request.rolling == "tree",
        stores_answer=stores_answer,
        refuse_unmigrated_recipes=bounds.refuse_unmigrated_recipes,
        sum_selected_codes=bounds.sum_selected_codes,
        pinned_records=pinned_records,
    )
    top = request.tree
    verb = top.verb if isinstance(top, StepNode) else ""
    tree = plan_node(top, plan, source=source, verb=verb, side="data", selection={})
    if request.anchor_roots is not None:
        tree[ANCHOR_ROOTS] = [plan.root(root) for root in request.anchor_roots]
    return tree, plan


def resolve_roots(
    roots: Sequence[PlannedRoot],
    *,
    source: RootSource,
    latest: Latest,
    trace_id: str | None,
) -> list[ResolvedRoot]:
    """Every root at the version it is read at. Every root is resolved before a root that
    cannot be read yet answers, so each head to settle is named, and each rebuild a run waits
    on is submitted, at once. Unsettled heads answer first, then the pending ones, then a root
    needing a frame read, so a run that waits on a rebuild does not take any analysis thread to render;
    a refusal answers as soon as its root meets it.

    Raises:
        HeadsUnsettled: Newest roots' heads need settling, every one named.
        AnalysisPending: A root's dataset is still building.
        RenderNeeded: A root is keyed only once a frame is read, the first one met.
    """
    resolved: list[ResolvedRoot] = []
    pending: list[AnalysisPending] = []
    unsettled: dict[str, str] = {}
    needed: RenderNeeded | None = None
    for planned in roots:
        try:
            resolved.append(resolve(planned, source=source, latest=latest, trace_id=trace_id))
        except AnalysisPending as waiting:
            pending.append(waiting)
        except HeadsUnsettled as heads:
            for served, posted in heads.heads.items():
                unsettled.setdefault(served, posted)
        except RenderNeeded as render:
            needed = needed or render
    if unsettled:
        raise HeadsUnsettled(unsettled)
    if pending:
        raise AnalysisPending(
            # Roots of one dataset wait on one rebuild, named once.
            operations=list(
                dict.fromkeys(operation for waiting in pending for operation in waiting.operations)
            ),
            retry_after_s=max(waiting.retry_after_s for waiting in pending),
        )
    if needed is not None:
        raise needed
    return resolved


def resolve(
    planned: PlannedRoot, *, source: RootSource, latest: Latest, trace_id: str | None
) -> ResolvedRoot:
    """`planned` resolved, its path words passed only when it has them, and marked when they
    name `stat_var`."""
    if planned.path_words is None:
        return source.resolve(planned.root, latest=latest, trace_id=trace_id)
    if planned.codes is None:
        resolved = source.resolve(
            planned.root, latest=latest, trace_id=trace_id, path_words=planned.path_words
        )
    else:
        resolved = source.resolve(
            planned.root,
            latest=latest,
            trace_id=trace_id,
            path_words=planned.path_words,
            codes=planned.codes,
        )
    return marked(planned, resolved)


def marked(planned: PlannedRoot, resolved: ResolvedRoot) -> ResolvedRoot:
    """`resolved`, marked when `planned`'s path words name `stat_var`."""
    if planned.path_words is not None and STAT_VAR_WORD in planned.path_words:
        return replace(resolved, stat_var_named=True)
    return resolved


def merged_roots[R: ResolvedRoot](
    working: dict[str, Any], resolved: Sequence[R]
) -> tuple[dict[str, Any], list[R]]:
    """`working` and `resolved` with the roots that are one root (`merge_key`) made one,
    numbered by first reach. The record gives the frame read, its dataset version and its
    mint options, so two roots containing one record and pinning one file, or none, read one
    frame: one request root reached under two sets of path words (`Plan.root`) whose words
    imply one rendering, as they do for a root of one `StatVar`, two request roots listing the
    same `columns` or `groupby.by` in another order, a sum read for the steps beside the same
    sum stated, a stated rendering beside a stored recipe's root, or a Spec root beside the
    version it reads. The recipe, its ids and the rows read are then those of a tree naming
    the root once, however the request spells it. A pinned and an unpinned root of one record
    stay two, so the pin refuses a replaced file and keys the answer (`request_key`). A
    merged root keeps the
    first `sum_refused` among those it merges, with the `by` it is logged with
    (`sum_refused_by`), the first stored head any of them resolved to (`ResolvedRoot.head`),
    names `stat_var` when any of them did (`ResolvedRoot.stat_var_named`), and is counted alone when
    all of them are (`ResolvedRoot.counted_alone`)."""
    index: dict[int, int] = {}
    kept: list[R] = []
    first: dict[bytes, int] = {}
    for at, root in enumerate(resolved):
        key = merge_key(root)
        if key not in first:
            first[key] = len(kept)
            kept.append(root)
        else:
            held = kept[first[key]]
            kept[first[key]] = replace(
                held,
                sum_refused=held.sum_refused or root.sum_refused,
                sum_refused_by=held.sum_refused_by or root.sum_refused_by,
                stat_var_named=held.stat_var_named or root.stat_var_named,
                head=held.head or root.head,
                counted_alone=held.counted_alone and root.counted_alone,
            )
        index[at] = first[key]
    if len(kept) == len(resolved):
        return working, list(resolved)
    return with_root_index(working, index), kept


def merge_key(root: ResolvedRoot) -> bytes:
    """What `merged_roots` makes one root by: the record `root` resolved to and the file it
    pins (`recipe_store.root_merge_key`), the identity a stored recipe's roots are merged by."""
    return root_merge_key(
        root.record, pin=None if root.pinned is None else root.pinned.artifact_digest
    )


def locate_roots(
    resolved: Sequence[ResolvedRoot], *, source: RootSource, cap: int
) -> list[LocatedRoot]:
    """`resolved`, each located (`RootSource.locate`), once the rows their versions record
    are summed against `cap`. A run calls this right before it takes its ledger reservation,
    so the refusals the records decide come before any wait, and a stored answer, keyed
    before, reads no frame location.

    Raises:
        AnalysisTooLarge: The roots' versions record more than `cap` rows.
        FrameUnavailable, OverCeilingError: As `RootSource.locate`.
    """
    recorded = sum(root.rows or 0 for root in resolved)
    if recorded > cap:
        raise AnalysisTooLarge(ceiling_kind="analysis_root_rows", count=recorded, cap=cap)
    return [source.locate(root) for root in resolved]


def _input_rows(node: Any, rows: Sequence[int | None] | None) -> int | None:
    """The most rows the working subtree `node` writes as records bound them: the rows of
    each root under it (`rows`, by root index) added up, `None` when any is unknown or
    `rows` is `None`. No engine verb writes more rows than its inputs contain in total: a filter,
    rank, growth or aggregate at most its input's, a paired verb at most a row a paired key,
    and a join at most twice its smaller side's (`pricing.join_output_rows`)."""
    if rows is None:
        return None
    total = 0
    for index in roots_under(node):
        held = rows[index] if index < len(rows) else None
        if held is None:
            return None
        total += held
    return total


def tree_steps(node: Any, rows: Sequence[int | None] | None = None) -> list[pricing.Step]:
    """The verb of each step of the working tree `node`, as pricing reads it: a request's step
    (`StepNode`) or a stored op-spec, with whether it keeps periods apart (`per_period`) and
    the greatest row count for each input (`_input_rows`) from `rows`, each root's recorded rows by
    its index, `None` where the caller has none."""
    if not isinstance(node, Mapping) or "root" in node:
        return []
    inputs = node.get("inputs", {})
    input_rows = tuple(_input_rows(child, rows) for child in inputs.values())
    steps: list[pricing.Step] = []
    if "step" in node:
        step: StepNode = node["step"]
        steps.append(
            pricing.Step(
                step.verb,
                per_period=step.arguments.get("per_period") is True,
                input_rows=input_rows,
            )
        )
    elif "op_spec" in node:
        op_spec = node["op_spec"]
        parameters = op_spec.get("parameters") or {}
        steps.append(
            pricing.Step(
                Verb(op_spec["verb"]),
                per_period=parameters.get("per_period") is True,
                input_rows=input_rows,
            )
        )
    for child in inputs.values():
        steps.extend(tree_steps(child, rows))
    for anchor in node.get(ANCHOR_ROOTS, ()):
        steps.extend(tree_steps(anchor, rows))
    return steps


def root_reads(located: Sequence[LocatedRoot]) -> list[pricing.RootRead]:
    """The contents of each item in `located` once read, as a run's price reads it: its recorded rows,
    its read (`LocatedRoot.read_bytes`, else priced by its rows) and its recorded groups."""
    reads = []
    for root in located:
        rows = root.rows or 0
        held = (
            pricing.root_read_bytes(None, rows=rows) if root.read_bytes is None else root.read_bytes
        )
        reads.append(pricing.RootRead(rows=rows, held=held, groups=root.groups))
    return reads


def step_call(node: Mapping[str, Any]) -> StepCall | None:
    """The call of a node of the working tree, `None` for a root."""
    if (step := node.get("step")) is not None:
        return step.verb, step.arguments
    op_spec = node.get("op_spec")
    return None if op_spec is None else (op_spec["verb"], op_spec["parameters"])


UNPRICED_AMOUNT_ROWS = pricing.ANALYSIS_BASE_BYTES // pricing.AMOUNT_BYTES_PER_ROW
"""The amounts a run may hold for the check of what its values count twice, beside those its price
counts (`amount_rows`) and its root rows once, which the engine term covers: 78,033 rows at 1,290
bytes in the 96 MiB the run reserves to store its output, which the check ends before. Above them
all the check is not made, and the answer says so."""


def most_amount_rows(frames: Sequence[Frame], *, priced: int = 0) -> int:
    """The most amounts one sum of a run over `frames` may hold (`Memberships.most_rows`), with the
    `priced` rows its price counts for them. The check compares one sum at a time, and what a share
    or a quotient divides by is a sum of its own, so each side has the root rows once. Beside the
    sum it compares, a run holds twelve bytes for each row of the others, one for each share or
    quotient under the result. The largest sum on `/api`, over the 2,000,000 root rows a run may
    read, has 2,078,033 rows, so a share holds 25 MB of row numbers for each of its two."""
    return UNPRICED_AMOUNT_ROWS + priced + sum(frame.num_rows for frame in frames)


def amount_rows(
    working: Mapping[str, Any], located: Sequence[LocatedRoot], *, memberships: Memberships | None
) -> int:
    """The most rows a run of `working` counts to state what its values add up
    (`dfo_analysis_engine.run.amounts`), 0 where no step adds two results, or a result of another
    step: the price of a step that sums rows covers counting them once
    (`pricing.REDUCER_BYTES_PER_ROW`). Each root counts once for each place the tree reads it at,
    with the rows its own rows add up, and twice under a join, which gives a value the amounts of
    two rows."""
    if memberships is None or not memberships.check:
        return 0
    combines = False

    def under(node: Mapping[str, Any], *, taken: bool) -> tuple[int, bool]:
        """The rows the values of `node` add up, and whether each row is an amount of its own."""
        nonlocal combines
        if "root" in node:
            root = located[node["root"]]
            return max(root.rows or 0, root.amount_rows or 0), root.amount_rows is None
        verb = verb_of(node)
        adds = may_add({**node, "inputs": {}}, call_of=step_call, taken=taken)
        below = taken or verb in (Verb.COMPARE, Verb.GROWTH)
        inputs = [under(child, taken=below) for child in node["inputs"].values()]
        named = all(names for _, names in inputs)
        combines = combines or verb is Verb.SUM_OF or (adds and not named)
        # A filter keeps every column, and any other step may drop one.
        named = named and verb is Verb.FILTER
        return sum(rows for rows, _ in inputs) * (2 if verb is Verb.JOIN else 1), named

    rows, named = under(working, taken=False)
    return rows if combines or (memberships.with_result and not named) else 0


def run_price(
    working: Mapping[str, Any],
    located: Sequence[LocatedRoot],
    *,
    bounds: AnalysisBounds,
    ledger: ByteLedger | None,
    amount_rows: int = 0,
    beside: int = 0,
) -> Price:
    """The price of a run of the working tree `working` over `located` (`pricing.analysis`),
    computed from records before any root is read, with the `amount_rows` the run holds
    (`amount_rows`) and the bytes its caller holds `beside` it.

    Raises:
        CapacityOverCeiling: `bytes`, past the cap of the caller's class
            (`pricing.class_cap`).
    """
    return pricing.analysis(
        roots=root_reads(located),
        steps=tree_steps(working, [root.rows for root in located]),
        max_join_rows=bounds.max_join_rows,
        cap=pricing.class_cap(ledger),
        amount_rows=amount_rows,
        beside=beside,
    )


def with_room(
    located: Sequence[LocatedRoot], price: Price, *, ledger: ByteLedger | None
) -> list[LocatedRoot]:
    """The roots `located`, each with the optional share of its read (`LocatedRoot.optional_bytes`)
    if it fits beside `price` and the shares before it (`pricing.has_room`), else with none."""
    roots = []
    taken = 0
    for root in located:
        if pricing.has_room(price, taken + root.optional_bytes, ledger=ledger):
            taken += root.optional_bytes
            roots.append(root)
        else:
            roots.append(replace(root, optional_bytes=0))
    return roots


type Permit = Callable[[Price], AbstractContextManager[object]]
"""What holds a run's ledger reservation of the price it is given while it reads, computes
and stores (`doors.analysis.analysis_permit`); `nullcontext` where no ledger bounds it."""


@dataclass(frozen=True, kw_only=True)
class Computed[Known]:
    """A tree computed and not stored: the engine's evaluation, the roots it read in the
    recipe's order, the `stat_var` values of each root's frame by its index in the tree, the
    output digest of its frame, the overlapping reporters the engine's policy read
    (`overlapping_reporters`), the facts basis its stored answer keeps (`facts_basis`), and
    whether the check of what its sums count twice was made or failed, `None` where the run makes
    none (`counted_twice.OverlapReads.outcome`)."""

    evaluation: Evaluation[Known]
    roots: tuple[ResolvedRoot, ...]
    root_variables: Mapping[int, frozenset[str]]
    output_digest: str
    overlapping: frozenset[str]
    facts_basis: Mapping[str, Any] | None = None
    overlap_check: OverlapCheck | None = None


@dataclass(frozen=True, kw_only=True)
class ComputedFacts:
    """What a run or a verification keeps of a `Computed` once its frame is freed: the facts
    of its evaluation, its roots without their read handles, the `stat_var` values of each
    root's frame by its index in the tree, the output digest of its frame, the overlapping
    reporters the engine's policy read, the facts basis its stored answer keeps
    (`facts_basis`), and how the check of what its sums count twice went."""

    evaluation: EvaluationFacts
    roots: tuple[ResolvedRoot, ...]
    root_variables: Mapping[int, frozenset[str]]
    output_digest: str
    overlapping: frozenset[str]
    facts_basis: Mapping[str, Any] | None = None
    overlap_check: OverlapCheck | None = None

    @classmethod
    def of(cls, computed: Computed) -> ComputedFacts:
        return cls(
            evaluation=EvaluationFacts.of(computed.evaluation),
            roots=computed.roots,
            root_variables=computed.root_variables,
            output_digest=computed.output_digest,
            overlapping=computed.overlapping,
            facts_basis=computed.facts_basis,
            overlap_check=computed.overlap_check,
        )

    @property
    def frame_content_version(self) -> str:
        """The frame-grammar `cv_` of the computed frame."""
        return self.evaluation.shape.frame_content_version


def read_roots(resolved: Sequence[LocatedRoot], *, source: RootSource, cap: int) -> list[Frame]:
    """The frames of `resolved`, read in turn. `locate_roots` summed the rows the roots'
    versions record, and the rows read so far are summed after each read, so a run over `cap`
    root rows refuses before it reads past it.

    Raises:
        AnalysisTooLarge: The roots have more than `cap` rows.
    """
    frames: list[Frame] = []
    read = 0
    for root in resolved:
        frame = source.read(root)
        read += frame.num_rows
        if read > cap:
            raise AnalysisTooLarge(ceiling_kind="analysis_root_rows", count=read, cap=cap)
        frames.append(frame)
    return frames


def evaluated[Known](
    working: dict[str, Any],
    resolved: Sequence[LocatedRoot],
    *,
    source: RootSource[Known],
    bounds: AnalysisBounds,
    latest: bool,
    memberships: Memberships | None = None,
    overlapping: frozenset[str] | None = None,
    priced_amounts: int = 0,
    enrichment: EnrichmentLookup | None = None,
    adds_ratios: bool = False,
) -> Computed[Known]:
    """Read the resolved roots and evaluate the working tree over them. The caller has the
    run's ledger reservation. With `enrichment`, the result states the places or parties its
    values count twice (`counted_twice.run_memberships`), and its figures are as without.
    `memberships`, for a build of a derived version, decide as well which group totals a sum
    leaves out, by the `rules` of its source (`dfo_analysis_engine.run.policy.Policy`). Its price counts
    `priced_amounts` rows for the check (`amount_rows`). A caller gives one of the two or neither.
    `overlapping` is as `compute_analysis` takes it. With `adds_ratios`, a step may add several
    years of a ratio, whatever `source` says of ratios (`RootSource.is_ratio`): a stored recipe computed
    again on newer data keeps the steps it was stored with.

    Raises:
        AnalysisTooLarge: The roots pass `bounds.max_root_rows`, or the frame passes the rows
            the publish door stores (`PUBLISH_MAX_ROWS`), refused before it is digested.
    """
    frames = read_roots(resolved, source=source, cap=bounds.max_root_rows)
    if memberships is not None:
        memberships = replace(
            memberships, most_rows=most_amount_rows(frames, priced=priced_amounts)
        )
    computed = evaluated_frames(
        working,
        resolved,
        frames,
        bounds=bounds,
        latest=latest,
        codes=source.code_index,
        memberships=memberships,
        overlapping=overlapping,
        enrichment=enrichment,
        rules=source.rules(),
        is_ratio=None if adds_ratios else source.is_ratio,
    )
    if source.code_index is None:
        return computed
    summary = _with_unmatched_codes(computed.evaluation.summary, source.code_index)
    return replace(computed, evaluation=replace(computed.evaluation, summary=summary))


def _with_unmatched_codes(summary: Mapping[str, Any], codes: CodeIndex) -> dict[str, Any]:
    """Add `codes` to each `unmatched_breakdown_values` entry as `[{dcid, label}]` for
    each recorded `labels` value that is a code dcid on that entry's axis."""
    result = summary.get(BOUNDED_MEMBER)
    unmatched = result.get("unmatched_breakdown_values") if isinstance(result, Mapping) else None
    if not unmatched:
        return dict(summary)
    named: list[dict[str, Any]] = []
    for entry in unmatched:
        axis = str(entry["column"]).removeprefix(STAT_VAR_PREFIX)
        held = (codes.code_by_dcid(value) for value in entry["labels"])
        named.append(
            {
                **entry,
                "codes": [
                    {"dcid": row.dcid, "label": row.label}
                    for row in held
                    if row is not None and row.code_system == axis
                ],
            }
        )
    assert isinstance(result, Mapping)
    return {**summary, BOUNDED_MEMBER: {**result, "unmatched_breakdown_values": named}}


def evaluated_frames[Known](
    working: dict[str, Any],
    resolved: Sequence[LocatedRoot],
    frames: Sequence[Frame],
    *,
    bounds: AnalysisBounds,
    latest: bool,
    codes: CodeIndex | None,
    rules: SourceRules[Known] | None,
    memberships: Memberships | None = None,
    overlapping: frozenset[str] | None = None,
    enrichment: EnrichmentLookup | None = None,
    is_ratio: Callable[[UnitCell], bool] | None = None,
) -> Computed[Known]:
    """Evaluate the working tree over `frames`, the frames of `resolved` in its order, a
    stored op-spec's filter values on a breakdown column matched to them through `codes`
    (`Engine.matched`). `memberships`, `overlapping` and `enrichment` are as `evaluated` takes
    them, `rules` are those of the source the frames came from (`RootSource.rules`), and `is_ratio`
    is as `policy.Policy` has it.
    Times under the `evaluate` phase.

    Raises:
        AnalysisTooLarge: The frame passes the rows the publish door stores
            (`PUBLISH_MAX_ROWS`), refused before it is digested.
    """
    with phase("evaluate"):
        return _evaluated_tree(
            working,
            resolved,
            frames,
            bounds=bounds,
            latest=latest,
            codes=codes,
            memberships=memberships,
            overlapping=overlapping,
            enrichment=enrichment,
            rules=rules,
            is_ratio=is_ratio,
        )


def _evaluated_tree[Known](
    working: dict[str, Any],
    resolved: Sequence[LocatedRoot],
    frames: Sequence[Frame],
    *,
    bounds: AnalysisBounds,
    latest: bool,
    codes: CodeIndex | None,
    memberships: Memberships | None,
    overlapping: frozenset[str] | None,
    enrichment: EnrichmentLookup | None,
    rules: SourceRules[Known] | None,
    is_ratio: Callable[[UnitCell], bool] | None,
) -> Computed[Known]:
    """`evaluated_frames` outside its phase."""
    engine = Engine(frames=frames, resolved=resolved, codes=codes)
    # One rule places a recipe's anchor roots, on its top node (`recipe_store.canonical_tree`),
    # before the roots are numbered, so a root only a dropped inner anchor read is not kept.
    # They are numbered in record order (`recipe_store.anchors_by_record`), so a request
    # listing them in another order stores the same recipe.
    translated = engine.tree(working)
    placed = anchors_by_record(
        canonical_tree(translated),
        [root.record for root in resolved],
        pins=[None if root.pinned is None else root.pinned.artifact_digest for root in resolved],
    )
    tree, order = renumbered(dict(placed), len(resolved))
    if ANCHOR_ROOTS in tree and not translated.get(ANCHOR_ROOTS):
        # Derived anchor roots, those of a top node stating none or `[]`, are listed in root
        # order, which numbering has only set.
        tree[ANCHOR_ROOTS] = sorted(tree[ANCHOR_ROOTS], key=lambda node: node["root"])
    ordered = [resolved[index] for index in order]
    frames = [frames[index] for index in order]
    fill_populations(tree, ordered, frames)
    asked = None
    if rules is not None and (latest_asked := rules.latest_asked) is not None:
        asked = replace(
            asked_populations(tree, ordered, frames, latest_asked),
            zero_years=rules.zero_years,
            period=latest_asked.period,
        )
    inputs = {
        index: RootFrame(
            ref=root.frame,
            frame=frame,
            carried=root.carried if root.carried is not None else CarriedFacts(),
            read=RootRead(**root.version()),
            left_out={}
            if rules is None
            else rules.root_left_out(root.frame.content_version, frame),
        )
        for index, (root, frame) in enumerate(zip(ordered, frames, strict=True))
    }
    if engine.lifted:
        anchor = latest_period_of(tree, inputs, asked=asked)
        # A lifted reference sets a rolling overlay, so the tree has a latest period.
        assert anchor is not None
        fill_literals(tree, anchor.period)
    if overlapping is None:
        overlapping = overlapping_reporters(codes)
    overlap_reads = None
    if memberships is None and codes is not None and enrichment is not None:
        overlap_reads = OverlapReads(enrichment=enrichment)
        memberships = replace(
            run_memberships(codes=codes, reads=overlap_reads, roots=ordered, frames=inputs),
            most_rows=most_amount_rows(frames),
        )
    try:
        evaluation = evaluate(
            tree,
            inputs,
            policy=Policy(
                latest=latest,
                max_frame_rows=bounds.max_join_rows,
                overlapping_reporters=overlapping,
                total_members=party_total_members(codes, ordered),
                memberships=memberships,
                is_ratio=is_ratio,
                asked=asked,
                rules=rules,
                covers=source_covers(codes, rules, ordered),
                newest_year=_newest_year(ordered),
                core_contributors=source_core_contributors(codes, rules, ordered),
                root_sums=None if rules is None else rules.root_sums,
                states_sums=rules is not None and rules.states_sums,
            ),
        )
    except AnalysisRefused as refused:
        reads = (
            ordered
            if refused.roots is None
            else [ordered[index] for index in refused.roots if index < len(ordered)]
        )
        if (named := _with_summed_read(refused.refusal, reads)) is None:
            raise
        raise AnalysisRefused(
            named, roots=refused.roots, verb=refused.verb, path=refused.path
        ) from refused
    if codes is not None and overlap_reads is not None:
        evaluation = named_overlaps(evaluation, codes=codes, reads=overlap_reads)
    rows = evaluation.frame.num_rows
    if rows > PUBLISH_MAX_ROWS:
        raise AnalysisTooLarge(
            ceiling_kind="analysis_output_rows", count=rows, cap=PUBLISH_MAX_ROWS
        )
    root_variables = {index: stat_vars(root.frame) for index, root in inputs.items()}
    names = minted_variable_names(evaluation.tree, root_variables)
    return Computed(
        evaluation=evaluation,
        # Without their read handles, so a computed frame has no root's bytes.
        roots=tuple(
            replace(root, source=None, newest_year=None, bilateral_flows_alone=None)
            for root in ordered
        ),
        root_variables=root_variables,
        output_digest=output_digest(evaluation.frame, names),
        facts_basis=facts_basis(evaluation, order),
        overlapping=overlapping,
        overlap_check=None if overlap_reads is None else overlap_reads.outcome,
    )


def _newest_year(roots: Sequence[ResolvedRoot]) -> Callable[[frozenset[int]], int | None]:
    """The newest year any of the roots at the indices given reports, `None` where one of them
    does not know its own (`ResolvedRoot.newest_year`)."""

    def of(indices: frozenset[int]) -> int | None:
        return newest_known(
            [None if (read := roots[index].newest_year) is None else read() for index in indices]
        )

    return of


def facts_basis(evaluation: Evaluation, order: Sequence[int]) -> dict[str, Any] | None:
    """What a stored answer keeps to check the record of its frame's move facts against the
    facts the request's roots include (`record_stands`), `None` when its summary states none:
    `carry`, how the result's facts were read from its roots' (`Evaluation.carry`); `roots`,
    the position among the request's resolved roots of each root index `carry` names
    (`order`); and `periods`, the result's distinct periods, which its
    `periods.complete_through` reads."""
    if evaluation.shape.move_facts is None:
        return None
    return {
        "carry": evaluation.carry,
        "roots": list(order),
        "periods": distinct(evaluation.frame.table, "time_period"),
    }


def derived_facts_stamp(stamp: str) -> str:
    """The stamp a derived frame's move facts record is written and read under: the serving
    facts stamp `stamp` (`move_facts.facts_stamp`), the answer format and the engine's
    execution identity, so a record retires when the code index, the release coverage, the
    facts' shape or the engine moves."""
    identity = current_execution_identity().canonical_string()
    return f"{stamp}+{ANSWER_FORMAT}+{identity}"


def record_stands(
    record: RecordRead, basis: Mapping[str, Any] | None, resolved: Sequence[ResolvedRoot]
) -> bool:
    """Whether `record`, a derived frame's move facts as stored for its frame file, stands against
    `resolved`, the request's roots: a record of none stands where the answer's basis says its
    summary stated none, and facts stand where they state what the roots' facts give through
    the steps `basis` keeps (`dfo_analysis_engine.run.calls.facts_stand`), every fact unknown for a
    root that states none. A record this build cannot read stands, stating none, only where
    the basis says the run that stored the answer read its record back unreadable
    (`UNREADABLE_RECORD`, as when the engine writes facts this build's models do not read)
    and the roots still include what that run's roots copied through the steps, so a repeat
    over it computes nothing; any other unreadable record, as one damaged since, is a miss
    that computes once and writes the record again."""
    if not record.readable:
        if basis is None or UNREADABLE_RECORD not in basis:
            return False
        carried = _carried_result(basis, resolved)
        return carried is not None and asdict(carried) == basis[UNREADABLE_RECORD]
    if record.facts is None or basis is None:
        return record.facts is None and basis is None
    carried = _carried_result(basis, resolved)
    return carried is not None and facts_stand(
        record.facts, carried=carried, periods=basis["periods"]
    )


def miss_reason(record: RecordRead | None, basis: Mapping[str, Any] | None) -> str:
    """Why a stored answer over `record` missed: `unread` for no record read under the serving
    stamp. `unreadable` for a record this build cannot read that the answer's run did not
    read back so (`UNREADABLE_RECORD`). `moved` for one that differs from the
    roots' facts, an unreadable record its run marked included."""
    if record is None:
        return "unread"
    if not record.readable and (basis is None or UNREADABLE_RECORD not in basis):
        return "unreadable"
    return "moved"


UNREADABLE_RECORD = "unreadable_record"
"""The member of an answer's facts basis a run sets when the record it wrote read back as one
this build cannot read, holding the facts its result carried from its roots
(`calls.CarriedFacts`), which `record_stands` checks a later request's roots against."""


def _carried_result(
    basis: Mapping[str, Any], resolved: Sequence[ResolvedRoot]
) -> CarriedFacts | None:
    """The facts a result includes from `resolved`, roots in the order `basis["roots"]` places
    them, through the steps `basis` keeps; `None` when a position falls past `resolved`."""
    if any(position >= len(resolved) for position in basis["roots"]):
        return None
    roots = {
        index: resolved[position].carried or CarriedFacts()
        for index, position in enumerate(basis["roots"])
    }
    return carried_through(basis["carry"], roots)


SUMMED_READ: Mapping[str, Any] = {"by": ["time_period"], "op": "sum"}
"""The root rendering groupby that sums a reading's StatVars when it is read, keeping its roles
and periods. A summable axis named in `by` beside `time_period` stays apart as
`stat_var_<axis>`."""


_SUMMED_READ_ADVICE = (
    " Read the root summed: name no 'stat_var' in the steps over it, so DFO sums its"
    ' StatVars when it is read, or give it the rendering groupby {"by": ["time_period"],'
    ' "op": "sum"}, adding a summable axis such as crsPurpose to by to keep it apart.'
)


# The advice for a root left unsummed by anything but its steps naming `stat_var`: a filter on
# observations below it, a stored recipe's root, or a stated groupby.
_STATED_SUMMED_READ_ADVICE = (
    ' Read the root summed: give it the rendering groupby {"by": ["time_period"],'
    ' "op": "sum"}, adding a summable axis such as crsPurpose to by to keep it apart.'
)


def _with_summed_read(
    refusal: EngineRefusal, roots: Sequence[ResolvedRoot]
) -> EngineRefusal | None:
    """`refusal`, a `stat_var_unresolved` over several statistical variables of `roots`, the roots the
    refused step reads, with the read that answers it, else `None`. A refusal over no
    statistical variables, as for a window that has no row, names none: a summed read would not answer it.

    When a sum the planner implied for one of `roots` was refused by the datasets door, the
    refusal identifies each such sum in its message and its `fix` as `groupby_refused`
    (`{spec_id, content_version, axis, precondition}`), and does not offer any summed read, which would
    refuse again. Otherwise it names the summed read in its message and `fix["groupby"]`
    (`SUMMED_READ`)."""
    if refusal.code is not EngineRefusalCode.STAT_VAR_UNRESOLVED:
        return None
    if len(refusal.fix.get("distinct_stat_vars") or ()) < 2:
        return None
    sums = [
        {
            "spec_id": root.dataset.spec_id,
            "content_version": root.dataset.content_version,
            **root.sum_refused,
        }
        for root in roots
        if root.sum_refused is not None
    ]
    if sums:
        preconditions = ", ".join(f"{one['axis']}: {one['precondition']}" for one in sums)
        message = (
            f"{refusal.message} DFO could not read it summed: the sum refused "
            f"rollup_not_summable ({preconditions})."
        )
        return replace(refusal, message=message, fix={**refusal.fix, "groupby_refused": sums})
    return replace(
        refusal,
        message=refusal.message
        + (
            _SUMMED_READ_ADVICE
            if any(root.stat_var_named for root in roots)
            else _STATED_SUMMED_READ_ADVICE
        ),
        fix={**refusal.fix, "groupby": copy.deepcopy(dict(SUMMED_READ))},
    )


@overload
def compute_analysis[Known](
    request: AnalysisRequest,
    *,
    source: RootSource[Known],
    bounds: AnalysisBounds = ...,
    permit: Permit = ...,
    ledger: ByteLedger | None = ...,
    trace_id: str | None = ...,
    memberships: Memberships | None = ...,
    overlapping: frozenset[str] | None = ...,
    beside: int = ...,
) -> Computed[Known]: ...


@overload
def compute_analysis[Known, T](
    request: AnalysisRequest,
    *,
    source: RootSource[Known],
    bounds: AnalysisBounds = ...,
    permit: Permit = ...,
    ledger: ByteLedger | None = ...,
    trace_id: str | None = ...,
    memberships: Memberships | None = ...,
    overlapping: frozenset[str] | None = ...,
    beside: int = ...,
    then: Callable[[Computed[Known]], T],
) -> T: ...


def compute_analysis[Known](
    request: AnalysisRequest,
    *,
    source: RootSource[Known],
    bounds: AnalysisBounds = DEFAULT_BOUNDS,
    permit: Permit = nullcontext,
    ledger: ByteLedger | None = None,
    trace_id: str | None = None,
    memberships: Memberships | None = None,
    overlapping: frozenset[str] | None = None,
    beside: int = 0,
    then: Callable[[Computed[Known]], object] | None = None,
) -> object:
    """Compute `request`'s tree as `run_analysis` does, storing nothing, under `permit` of its
    price, bounded by the class cap of `ledger`, and by none without one (`run_price`). Planning, resolving and locating the roots
    read records and run before `permit` is entered. `maintenance diff-recipes` compares what
    this computes with a stored frame, so an expanded recipe's roots each pin the file their
    record names (`plan_roots`, `pinned_records`).

    `memberships` gives the parties inside each group total, by which a sum over a flow role
    treats its totals (`dfo_analysis_engine.kernel.party_totals`), and what its result counts
    twice. `None` sums as version 1 does and checks nothing. `overlapping` are the reporting
    organisations whose rows a value counts when it adds them (`overlapping_reporters`), read from
    the source's code index where it is `None`. The price counts
    what the run holds to state what its values add up (`amount_rows`), and the `beside` bytes
    its caller holds.

    `then`, when given, runs on the `Computed` inside `permit` and its value is returned, so a
    caller that keeps only facts of the frame does not return any frame past its reservation. Without
    `then` the `Computed` itself is returned.

    Raises:
        As `run_analysis`.
    """
    working, roots = plan_roots(request, source=source, bounds=bounds, pinned_records=True)
    resolved = resolve_roots(roots, source=source, latest=request.latest, trace_id=trace_id)
    working = with_left_out(
        working,
        resolved,
        codes=source.code_index,
        rules=source.rules(),
        moved=() if request.latest is False else moved_roots(roots, resolved),
    )
    working, resolved = merged_roots(working, resolved)
    located = locate_roots(resolved, source=source, cap=bounds.max_root_rows)
    held = amount_rows(working, located, memberships=memberships)
    price = run_price(
        working, located, bounds=bounds, ledger=ledger, amount_rows=held, beside=beside
    )
    located = with_room(located, price, ledger=ledger)
    price = pricing.with_shares(price, sum(root.optional_bytes for root in located))
    with permit(price):
        computed = evaluated(
            working,
            located,
            source=source,
            bounds=bounds,
            latest=request.latest is True,
            memberships=memberships,
            overlapping=overlapping,
            priced_amounts=held,
        )
        if then is None:
            return computed
        facts = then(computed)
        # Freed before `permit` is given back, which a `return` inside it would not do.
        del computed
    return facts


# The format of a stored answer's body (`AnalysisResult.body`), part of every request key, so
# only a body of this format is answered. Raise it whenever the body changes. Format 4 includes
# code dcids in `stat_var_<axis>` cells (`dfo_apis.datasets.frames.decode`). Format 5 reads a party's kind
# on a declared composite's root rows over the composite's component tables
# (`dfo_data_tools.indexes.code_index.model.types.PartyRow.kinds_over`), so a verb leaves out a party those tables declare a
# total, as it leaves out any total. Format 6 keys no root's move facts and keeps the facts basis
# beside the body (`facts_basis`), whose summary facts are read again under the roots' facts.
# Format 7 states the summary's move facts in their version 2 shape, the calls the engine
# checked in place of each role's rank code (`dfo_analysis_engine.run.move_facts`).
# Format 8 states the summary's engine result bounded, under `bounded` with the caps it is
# bounded by (`dfo_client_contract.analysis_summary`), in place of the full `result`, so no
# answer stored with a full summary is served, and states `exclusions` null with
# `exclusion_counts` beside a summary in its minimal envelope (`served_exclusions`).
# Format 9 states the unchecked facts of a result past the facts' cell cap or budget
# (`MoveFacts.checked`), where format 8 stated none. Format 10 states the move facts the record
# on the frame file's link has (`derived_facts_stamp`), and a stored body is a hit only while
# that record stands against the request's roots, so every stored answer misses once and its
# recompute writes the record. Format 11 includes `warnings` (`analysis_warnings`) and keys the
# overlap policy of the request's roots (`request_policy`). Format 12 states a summed rank's
# `pooled_parties` (`dfo_analysis_engine.verbs.rank.RankResult`). Format 13 states
# `reporters_combined` where the frame sets two or more reporting organisations side by side
# (`framed_reporters`), which no answer of format 12 states. Format 14 states a rank's block and
# partition totals (`ranked_total`, `kept_total`, `negative_count`, `ranked_count`) where its
# engine states `entities_summable` (`dfo_client_contract.analysis_summary`), which no answer
# of format 13 states. Format 15 states `series_points` beside a per-period list's cut
# (`dfo_client_contract.analysis_summary`). On dev, the build at 64c4ca3 also stored format 14
# answers that state them, which a build older than it would serve on a rollback. Format 16
# states `one_year_members` for a change over a sum (`dfo_analysis_engine.run.one_year`).
# Format 17 leaves out a dimension that follows from another, as a recipient's type does.
# The format is a member of every request key and of the derived facts stamp
# (`derived_facts_stamp`), so every stored answer, of every verb, misses once and is computed
# again, and every derived frame's move facts record is written again under the new stamp.
ANSWER_FORMAT = "analysis_answer/17"

OVERLAP_CHECK_FORMAT = 2
"""The format of what an answer states of the amounts its sums count twice
(`dfo_apis.datasets.analysis.counted_twice`). It is a member of the request key of a tree whose
values may add two amounts (`dfo_analysis_engine.run.evaluate.may_add`) and of no other, so raising
it computes those answers again and leaves the rest stored. Format 2 states the amounts taken away
twice."""


def matched_root_variables(
    records: Sequence[Mapping[str, Any]], computed: Computed | ComputedFacts
) -> dict[int, frozenset[str]] | None:
    """The `stat_var` values of each root of a stored recipe, by its index in the stored tree,
    taken from the root the computation read under the same record, or `None` when a record
    has no such root. The run numbers its roots in its order (`renumbered`), which need
    not be the stored one, and verification and the recipe replay
    (`recipe_replay.replay_recipe`) both match by this. Records are matched without their
    `frame` pair, which a stored run may have named under an earlier derivation of
    `analysis_roots.frame_ref_for`.

    A record matches the root read under the identity roots are merged by
    (`recipe_store.root_merge_key`), else the first read under the members the runner records
    (`recipe_store.ROOT_RECORD_MEMBERS`). Archived replay reads the stored records themselves,
    so each stored root matches the root read under its record, and two copies of one
    record naming two files each match theirs. A run of the route records only the members
    the runner writes, so a stored root with the `read_options` the recipe sweep recorded
    (`root_options.READ_OPTIONS`) or a copied `artifact_digest` matches the root read under its
    runner members. Members neither identity has, such as a mint record's `stat_var_count`,
    name how a root was judged and are left out."""

    def unnamed(record: Mapping[str, Any]) -> bytes:
        return root_merge_key({key: value for key, value in record.items() if key != "frame"})

    def recorded(record: Mapping[str, Any]) -> bytes:
        return unnamed({key: record[key] for key in ROOT_RECORD_MEMBERS if key in record})

    read = [(unnamed(root.record), recorded(root.record)) for root in computed.roots]
    variables: dict[int, frozenset[str]] = {}
    for index, record in enumerate(records):
        exact, runner = unnamed(record), recorded(record)
        at = next((at for at, (held, _) in enumerate(read) if held == exact), None)
        if at is None:
            at = next((at for at, (_, held) in enumerate(read) if held == runner), None)
        if at is None:
            return None
        variables[index] = computed.root_variables[at]
    return variables


def stored_minted_names(
    stores: AnalysisStores, ref: FrameRef, computed: Computed | ComputedFacts
) -> Mapping[str, str] | None:
    """The minted variables of the frame stored under the pair `ref`, named by its stored
    recipe's tree over the variables of the roots `computed` read
    (`output_digest.minted_variable_names`), or `None` when the pair has no recipe or a
    recipe root matches no root read. Reads records only."""
    recipe = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    if recipe is None:
        return None
    body: Mapping[str, Any] = recipe.body
    variables = matched_root_variables(body["roots"], computed)
    if variables is None:
        return None
    return minted_variable_names(body["tree"], variables)
