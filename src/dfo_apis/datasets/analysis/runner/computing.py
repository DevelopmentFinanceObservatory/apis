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
    """Every root is resolved before a `RenderNeeded` is raised, so a refusal answers first."""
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
    """`working` and `resolved` with the roots of one record made one, numbered by first reach, so
    the recipe, its ids and the rows read are those of a tree naming the root once. A merged root is
    `counted_alone` only when all it merges are.
    """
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
    """It must be the identity a stored recipe's roots are merged by."""
    return root_merge_key(root.record)


def locate_roots(
    resolved: Sequence[ResolvedRoot], *, source: RootSource, cap: int
) -> list[LocatedRoot]:
    """Call it right before the run's ledger reservation, so the refusals the records decide come
    before any wait.
    """
    recorded = sum(root.rows or 0 for root in resolved)
    if recorded > cap:
        raise AnalysisTooLarge(ceiling_kind="analysis_root_rows", count=recorded, cap=cap)
    return [source.locate(root) for root in resolved]


def _input_rows(node: Any, rows: Sequence[int | None] | None) -> int | None:
    """The most rows `node` writes, or `None` when a root's recorded rows are unknown. No engine
    verb writes more rows than its inputs have in total.
    """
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
    reads = []
    for root in located:
        rows = root.rows or 0
        held = (
            pricing.root_read_bytes(None, rows=rows) if root.read_bytes is None else root.read_bytes
        )
        reads.append(pricing.RootRead(rows=rows, held=held, groups=root.groups))
    return reads


UNPRICED_AMOUNT_ROWS = pricing.ANALYSIS_BASE_BYTES // pricing.AMOUNT_BYTES_PER_ROW
"""The amounts a run may have for the double-count check beyond those its price counts and one count
of its root rows. They fit in the bytes a run reserves beside its frames.
"""


def most_amount_rows(frames: Sequence[Frame], *, priced: int = 0) -> int:
    """The most amounts one sum of a run may have before the double-count check is skipped. The
    check compares one sum at a time, and what a share or a quotient divides by is a separate sum,
    so each side may have the root rows once.
    """
    return UNPRICED_AMOUNT_ROWS + priced + sum(frame.num_rows for frame in frames)


def amount_rows(
    working: Mapping[str, Any], located: Sequence[LocatedRoot], *, memberships: Memberships | None
) -> int:
    """The most rows a run counts to state what its values add up. It is 0 where no step adds two
    results or a result of another step, since the price of a step that sums rows covers counting
    them once. A join counts twice, since it gives a value the amounts of two rows.
    """
    if memberships is None or not memberships.check:
        return 0
    combines = False

    def under(node: Mapping[str, Any], *, taken: bool) -> tuple[int, bool]:
        """The rows the values of `node` add up, and whether each row is one separate amount."""
        nonlocal combines
        if "root" in node:
            root = located[node["root"]]
            return max(root.rows or 0, root.amount_rows or 0), root.amount_rows is None
        verb = verb_of(node)
        adds = may_add({**node, "inputs": {}}, taken=taken)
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
    """`beside` is the bytes the caller has in memory beside the run.

    Raises:
        CapacityOverCeiling: The price passes the cap of the caller's class.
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
    """Each root keeps its `optional_bytes` only if they fit beside `price` and the shares before
    it.
    """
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


@dataclass(frozen=True, kw_only=True)
class Computed[Known]:
    """`root_variables` has the `stat_var` values of each root's frame by its index in the tree."""

    evaluation: Evaluation[Known]
    roots: tuple[ResolvedRoot, ...]
    root_variables: Mapping[int, frozenset[str]]
    output_digest: str


@dataclass(frozen=True, kw_only=True)
class ComputedFacts:
    """What a verification keeps of a `Computed` once its frame is freed."""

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
        return self.evaluation.shape.frame_content_version


def read_roots(resolved: Sequence[LocatedRoot], *, source: RootSource, cap: int) -> list[Frame]:
    """The rows are summed after each read, so a run over `cap` refuses before it reads further."""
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
    """`memberships`, given for a build of a derived version, decide which group totals a sum leaves
    out and what its result counts twice. `overlapping`, read from `codes` when `None`, are the
    reporting organisations whose rows a value counts when it adds them.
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
    engine = Engine(frames=frames, codes=codes)
    # Anchor roots are placed before the roots are numbered, so a root only a dropped inner anchor
    # read is not kept, and in record order, so listing them in another order gives the same recipe.
    translated = engine.tree(working)
    placed = anchors_by_record(
        canonical_tree(translated),
        [root.record for root in resolved],
    )
    tree, order = renumbered(dict(placed), len(resolved))
    if ANCHOR_ROOTS in tree and not translated.get(ANCHOR_ROOTS):
        # Anchor roots derived for a top node stating none or `[]` are listed in root order, which
        # only the numbering sets.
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
    """`None` where one of the roots does not know its newest year."""

    def of(indices: frozenset[int]) -> int | None:
        return newest_known(
            [None if (read := roots[index].newest_year) is None else read() for index in indices]
        )

    return of


SUMMED_READ: Mapping[str, Any] = {"by": ["time_period"], "op": "sum"}
"""The groupby that sums a root's `StatVar`s and keeps its roles and periods."""


_SUMMED_READ_ADVICE = (
    ' Read the root summed: give it the rendering groupby {"by": ["time_period"],'
    ' "op": "sum"}, adding a summable axis such as crsPurpose to by to keep it apart.'
)


def _with_summed_read(refusal: EngineRefusal) -> EngineRefusal | None:
    """`refusal` with the summed read that answers it, or `None` when such a read would not, as for
    a window with no row, which names no statistical variable.
    """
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
    """Compute the stored recipe of `derived` again, storing nothing. Each root pins the file its
    record names, since the result is compared with a stored frame. `then` runs inside `permit`, so
    a caller that keeps only facts returns no frame past it.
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
    """The `stat_var` values of each root of a stored recipe, by its index in the stored tree, or
    `None` when a record matches no root the computation read.

    Records match without their `frame` pair, which an older run may have named differently. They
    match by `root_merge_key`, so two copies naming two files each match theirs, else by the members
    the runner records, since a stored record may have `read_options` or an `artifact_digest` that
    the root read lacks.
    """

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
    """`None` when `ref` has no recipe or a recipe root matches no root `computed` read."""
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
