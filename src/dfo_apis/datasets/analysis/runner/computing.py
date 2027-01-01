from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, replace
from typing import Any, overload

from dfo_frame_grammar import Frame
from dfo_frame_grammar.grammar import UnitCell

from dfo_analysis_engine.kernel.memberships import Memberships
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.refusal import Refusal as EngineRefusal
from dfo_analysis_engine.refusal import RefusalCode as EngineRefusalCode
from dfo_analysis_engine.run.calls import CarriedFacts
from dfo_analysis_engine.run.evaluate import (
    Evaluation,
    Policy,
    RootFrame,
    StepCall,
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
from dfo_apis.datasets.admission.pricing import MAX_OUTPUT_ROWS, Price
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
    PlannedRoot,
    asked_populations,
    fill_literals,
    fill_populations,
    plan_recipe,
    renumbered,
    roots_under,
)
from dfo_apis.datasets.analysis.runner.requests import (
    ANCHOR_ROOTS,
    AnalysisBounds,
    AnalysisStores,
    AnalysisTooLarge,
    DerivedRoot,
    EvaluationFacts,
    Latest,
    LocatedRoot,
    RenderNeeded,
    ResolvedRoot,
    RootSource,
    SourceRules,
    party_total_members,
)
from dfo_apis.datasets.render.reporter_counts import overlapping_reporters
from dfo_apis.datasets.runtime.timings import phase
from dfo_data_tools.indexes.code_index.model.query import CodeIndex

__all__ = [
    "Computed",
    "compute_analysis",
    "matched_root_variables",
    "merged_roots",
    "resolve_roots",
]


DEFAULT_BOUNDS = AnalysisBounds()


def resolve_roots(
    roots: Sequence[PlannedRoot], *, source: RootSource, latest: Latest
) -> list[ResolvedRoot]:
    """Every root at the version it is read at. Every root is resolved before one that needs a
    frame read answers, so a refusal answers first.

    Raises:
        RenderNeeded: A root's version is known only once a frame is read, the first one met.
    """
    resolved: list[ResolvedRoot] = []
    needed: RenderNeeded | None = None
    for planned in roots:
        try:
            resolved.append(source.resolve(planned.root, latest=latest))
        except RenderNeeded as render:
            needed = needed or render
    if needed is not None:
        raise needed
    return resolved


def merged_roots[R: ResolvedRoot](
    working: dict[str, Any], resolved: Sequence[R]
) -> tuple[dict[str, Any], list[R]]:
    """`working` and `resolved` with the roots that are one root (`merge_key`) made one,
    numbered by first reach. The record gives the frame read, its dataset version and its
    mint options, so two roots containing one record read one frame: two roots listing the same `columns` or `groupby.by` in another order, or a sum stated
    beside the same sum its source reads. The recipe, its
    ids and the rows read are then those of a tree naming the root once. Two records naming
    two files stay two. A merged root is counted alone
    when all of those it merges are (`ResolvedRoot.counted_alone`)."""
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
                held, counted_alone=held.counted_alone and root.counted_alone
            )
        index[at] = first[key]
    if len(kept) == len(resolved):
        return working, list(resolved)
    return with_root_index(working, index), kept


def merge_key(root: ResolvedRoot) -> bytes:
    """What `merged_roots` makes one root by: the record `root` resolved to
    (`recipe_store.root_merge_key`), the identity a stored recipe's roots are merged by."""
    return root_merge_key(root.record)


def locate_roots(
    resolved: Sequence[ResolvedRoot], *, source: RootSource, cap: int
) -> list[LocatedRoot]:
    """`resolved`, each located (`RootSource.locate`), once the rows their versions record
    are summed against `cap`. A run calls this right before it takes its ledger reservation,
    so the refusals the records decide come before any wait.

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
    """The verb of each step of the working tree `node`, as pricing reads it, with whether it keeps periods apart (`per_period`) and
    the greatest row count for each input (`_input_rows`) from `rows`, each root's recorded rows by
    its index, `None` where the caller has none."""
    if not isinstance(node, Mapping) or "root" in node:
        return []
    inputs = node.get("inputs", {})
    input_rows = tuple(_input_rows(child, rows) for child in inputs.values())
    op_spec = node["op_spec"]
    steps = [
        pricing.Step(
            Verb(op_spec["verb"]),
            per_period=op_spec["parameters"].get("per_period") is True,
            input_rows=input_rows,
        )
    ]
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
    op_spec = node.get("op_spec")
    return None if op_spec is None else (op_spec["verb"], op_spec["parameters"])


UNPRICED_AMOUNT_ROWS = pricing.ANALYSIS_BASE_BYTES // pricing.AMOUNT_BYTES_PER_ROW
"""The amounts a run may hold for the check of what its values count twice, beside those its price
counts (`amount_rows`) and its root rows once, which the engine term covers: 78,033 rows at 1,290
bytes in the 96 MiB the run reserves beside its frames. Above them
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
"""What holds a run's ledger reservation of the price it is given while it reads and computes
(`analysis.runner.runtime.analysis_permit`); `nullcontext` where no ledger bounds it."""


@dataclass(frozen=True, kw_only=True)
class Computed[Known]:
    """A tree computed and not stored: the engine's evaluation, the roots it read in the
    recipe's order, the `stat_var` values of each root's frame by its index in the tree, and the
    output digest of its frame."""

    evaluation: Evaluation[Known]
    roots: tuple[ResolvedRoot, ...]
    root_variables: Mapping[int, frozenset[str]]
    output_digest: str


@dataclass(frozen=True, kw_only=True)
class ComputedFacts:
    """What a verification keeps of a `Computed` once its frame is freed: the facts of its
    evaluation, its roots without their read handles, the `stat_var` values of each root's
    frame by its index in the tree, and the output digest of its frame."""

    evaluation: EvaluationFacts
    roots: tuple[ResolvedRoot, ...]
    root_variables: Mapping[int, frozenset[str]]
    output_digest: str

    @classmethod
    def of(cls, computed: Computed) -> ComputedFacts:
        return cls(
            evaluation=EvaluationFacts.of(computed.evaluation),
            roots=computed.roots,
            root_variables=computed.root_variables,
            output_digest=computed.output_digest,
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
    is_ratio: Callable[[UnitCell], bool] | None = None,
) -> Computed[Known]:
    """Evaluate the working tree over `frames`, the frames of `resolved` in its order, a
    stored op-spec's filter values on a breakdown column matched to them through `codes`
    (`Engine.matched`). `memberships`, for a build of a derived version, decide which group totals
    a sum leaves out, by the `rules` of its source (`dfo_analysis_engine.run.policy.Policy`), and
    what its result counts twice. `overlapping` are the reporting organisations whose rows a value
    counts when it adds them, read from `codes` where it is `None` (`overlapping_reporters`).
    `rules` are those of the source the frames came from (`RootSource.rules`), and `is_ratio`
    is as `policy.Policy` has it.
    Times under the `evaluate` phase.

    Raises:
        AnalysisTooLarge: The frame passes `MAX_OUTPUT_ROWS` rows, refused before it is digested.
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
    rules: SourceRules[Known] | None,
    is_ratio: Callable[[UnitCell], bool] | None,
) -> Computed[Known]:
    """`evaluated_frames` outside its phase."""
    engine = Engine(frames=frames, codes=codes)
    # One rule places a recipe's anchor roots, on its top node (`recipe_store.canonical_tree`),
    # before the roots are numbered, so a root only a dropped inner anchor read is not kept.
    # They are numbered in record order (`recipe_store.anchors_by_record`), so
    # listing them in another order gives the same recipe.
    translated = engine.tree(working)
    placed = anchors_by_record(
        canonical_tree(translated),
        [root.record for root in resolved],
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
        if (named := _with_summed_read(refused.refusal)) is None:
            raise
        raise AnalysisRefused(
            named, roots=refused.roots, verb=refused.verb, path=refused.path
        ) from refused
    rows = evaluation.frame.num_rows
    if rows > MAX_OUTPUT_ROWS:
        raise AnalysisTooLarge(ceiling_kind="analysis_output_rows", count=rows, cap=MAX_OUTPUT_ROWS)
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
    )


def _newest_year(roots: Sequence[ResolvedRoot]) -> Callable[[frozenset[int]], int | None]:
    """The newest year any of the roots at the indices given reports, `None` where one of them
    does not know its own (`ResolvedRoot.newest_year`)."""

    def of(indices: frozenset[int]) -> int | None:
        return newest_known(
            [None if (read := roots[index].newest_year) is None else read() for index in indices]
        )

    return of


SUMMED_READ: Mapping[str, Any] = {"by": ["time_period"], "op": "sum"}
"""The root rendering groupby that sums a reading's StatVars when it is read, keeping its roles
and periods. A summable axis named in `by` beside `time_period` stays apart as
`stat_var_<axis>`."""


_SUMMED_READ_ADVICE = (
    ' Read the root summed: give it the rendering groupby {"by": ["time_period"],'
    ' "op": "sum"}, adding a summable axis such as crsPurpose to by to keep it apart.'
)


def _with_summed_read(refusal: EngineRefusal) -> EngineRefusal | None:
    """`refusal`, a `stat_var_unresolved` over several statistical variables of the roots the refused
    step reads, naming the read that answers it in its message and `fix["groupby"]`
    (`SUMMED_READ`), else `None`. A refusal over no statistical variables, as for a window that has
    no row, names none: a summed read would not answer it."""
    if refusal.code is not EngineRefusalCode.STAT_VAR_UNRESOLVED:
        return None
    if len(refusal.fix.get("distinct_stat_vars") or ()) < 2:
        return None
    return replace(
        refusal,
        message=refusal.message + _SUMMED_READ_ADVICE,
        fix={**refusal.fix, "groupby": copy.deepcopy(dict(SUMMED_READ))},
    )


@overload
def compute_analysis[Known](
    derived: DerivedRoot,
    *,
    source: RootSource[Known],
    latest: Latest = ...,
    permit: Callable[[], AbstractContextManager[object]] = ...,
) -> Computed[Known]: ...


@overload
def compute_analysis[Known, T](
    derived: DerivedRoot,
    *,
    source: RootSource[Known],
    latest: Latest = ...,
    permit: Callable[[], AbstractContextManager[object]] = ...,
    then: Callable[[Computed[Known]], T],
) -> T: ...


def compute_analysis[Known](
    derived: DerivedRoot,
    *,
    source: RootSource[Known],
    latest: Latest = False,
    permit: Callable[[], AbstractContextManager[object]] = nullcontext,
    then: Callable[[Computed[Known]], object] | None = None,
) -> object:
    """Compute the stored recipe of `derived` again, storing nothing, within `DEFAULT_BOUNDS`.
    Planning, resolving and locating the roots read records and run before `permit` is entered.
    `maintenance diff-recipes` compares what this computes with a stored frame, so the recipe's
    roots each pin the file their record names (`plan_recipe`, `pinned`).

    `then`, when given, runs on the `Computed` inside `permit` and its value is returned, so a
    caller that keeps only facts of the frame does not return any frame past its reservation. Without
    `then` the `Computed` itself is returned.

    Raises:
        AnalysisRefused: The engine refuses the tree.
        FrameUnavailable, RecipeFrozen, AnalysisTooLarge: As their docstrings say.
    """
    bounds = DEFAULT_BOUNDS
    working, plan = plan_recipe(derived, source=source, max_nodes=bounds.max_nodes, pinned=True)
    resolved = resolve_roots(plan.roots, source=source, latest=latest)
    rules = source.rules()
    working = with_left_out(
        working,
        resolved,
        codes=source.code_index,
        rules=rules,
        moved=moved_roots(plan.roots, resolved) if latest else (),
    )
    working, resolved = merged_roots(working, resolved)
    located = locate_roots(resolved, source=source, cap=bounds.max_root_rows)
    with permit():
        computed = evaluated_frames(
            working,
            located,
            read_roots(located, source=source, cap=bounds.max_root_rows),
            bounds=bounds,
            latest=latest,
            codes=source.code_index,
            rules=rules,
            is_ratio=source.is_ratio,
        )
        if then is None:
            return computed
        facts = then(computed)
        # Freed before `permit` is given back, which a `return` inside it would not do.
        del computed
    return facts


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
    record naming two files each match theirs. A run of the v1 API recorded only the members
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
