"""The derive form of route 5: the checks a derived definition must pass before it is stored.

A stored id is permanent, so every check the definition alone decides runs before the store,
cheapest first, and one that depends on the data is left to the build. A dataset known only by a
definition row is promoted once every check has passed, since the stored derive names it for good. A
restore checks the definition as written, since its bytes must hash to its id.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from dfo_frame_grammar import FrameError, parse_time_period
from dfo_spec_kit.identity import IdentityError
from pydantic import ValidationError

from dfo_analysis_engine.definition import lines as line_rules
from dfo_analysis_engine.definition.lines import PARTY_WORDS, VALUE, Lines
from dfo_analysis_engine.definition.periods import PERIOD, bound_offset, years_operation
from dfo_analysis_engine.definition.values import Use
from dfo_analysis_engine.kernel.common import member_columns
from dfo_analysis_engine.refusal import RefusalCode
from dfo_analysis_engine.vocabulary.place_type import (
    ATTRIBUTE_WORDS,
    CLASS_WORDS,
    PARTY_CLASSES,
)
from dfo_apis.contract import derive_name_fits, input_bounds
from dfo_apis.datasets.analysis.builds import base_definitions
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable, StoredInputs
from dfo_apis.datasets.analysis.builds.tree import InputVersion, StepRefused, check_steps
from dfo_apis.datasets.execution.definition import sdmx_deadline
from dfo_apis.datasets.execution.step_refusals import (
    ratio_detail,
    ratio_wholes_detail,
    ratio_years_detail,
)
from dfo_apis.datasets.wire.codes.derive_steps import derive_step_problem
from dfo_apis.stores.database import pinned_map, v2_versions
from dfo_apis.stores.database.store import Transaction
from dfo_apis.stores.specs.derived import (
    DERIVED,
    PAIRED,
    StepInvalid,
    canonical_pairing,
    column_name,
)
from dfo_apis.stores.specs.inputs import recorded_inputs, resolved_inputs
from dfo_apis.stores.specs.node_names import canonical_id, node_names
from dfo_apis.stores.specs.runtime import enabled_rules, unread_members
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_apis.v2.builds import promote_definition, quarantined
from dfo_apis.v2.datasets import between_parties, stored_definition
from dfo_apis.v2.edit_checks import (
    GRAPH_ERRORS,
    NODE_ID,
    graph_unavailable,
    is_listed_party,
    omitted_of,
    unknown_codes,
)
from dfo_apis.v2.known import (
    DatasetMoved,
    DefinitionQuarantined,
    KnownDefinition,
    check_moved,
    definition_at_id,
)
from dfo_apis.v2.problems import ProblemError, next_request
from dfo_apis.v2.runtime import DatasetsRuntime
from dfo_apis.v2.versions import version_unknown, withdrawal_problem
from dfo_data_tools.datacommons.graph.errors import GraphCapExceededError
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import level_axes
from dfo_data_tools.materialise.reads.enrichment import request_refused
from dfo_data_tools.materialise.reads.graph import GraphReader

_SPEC_ID = r"^spec_[0-9a-f]{32}$"
_OPS_ID = r"^ops_[0-9a-f]{32}$"
_CV_ID = r"^cv_[0-9a-f]{32}$"
_FIXED = frozenset({"dataset", "version"})
_DERIVE = frozenset({"inputs", "steps"})
_DCID = "dcid:"
_READ_ALONE = 16
"""As many as the graph client sends together."""
_NAMED_CODES = 3

type _Target = tuple[str, str | None]
type _Bound = Mapping[str, frozenset[str]]


@dataclass(slots=True)
class _Tree:
    """What the walk of one derive has read, so that it reads each dataset once.

    `between_parties` is needed because a definition naming a variable does not say whether it is
    observed between parties.
    """

    between_parties: Callable[[str], bool]
    targets: dict[_Target, _Target] = field(default_factory=dict)
    known: dict[str, KnownDefinition] = field(default_factory=dict)
    definitions: dict[str, dict[str, Any] | None] = field(default_factory=dict)
    defined: set[str] = field(default_factory=set)
    lines: dict[_Target, Lines] = field(default_factory=dict)
    recorded: dict[str, dict[str, tuple[str, str]]] = field(default_factory=dict)
    bound: dict[_Target, _Bound] = field(default_factory=dict)

    def target(self, tx: Transaction, value: str | dict[str, str]) -> _Target:
        """A stored fixed input can still name a version of its original dataset. A following input
        with the same id always reads the mapped dataset.
        """
        key = _dataset_of(value), None if isinstance(value, str) else value["version"]
        if key not in self.targets:
            resolved = resolved_inputs(tx, {"input": value})["input"]
            self.targets[key] = (
                _dataset_of(resolved),
                None if isinstance(resolved, str) else resolved["version"],
            )
        return self.targets[key]

    def at_id(self, tx: Transaction, dataset_id: str) -> KnownDefinition:
        """Read a resolved id without redirecting the owner of a recorded version."""
        if dataset_id not in self.known:
            try:
                found = definition_at_id(tx, dataset_id)
            except DefinitionQuarantined:
                raise quarantined(dataset_id) from None
            if not found.registered:
                self.defined.add(found.dataset.id)
            self.known[dataset_id] = found
        return self.known[dataset_id]

    def definition(self, known: KnownDefinition) -> dict[str, Any] | None:
        dataset_id = known.dataset.id
        if dataset_id not in self.definitions:
            self.definitions[dataset_id] = stored_definition(known)
        return self.definitions[dataset_id]

    def children(
        self, tx: Transaction, definition: Mapping[str, Any], version_id: str | None
    ) -> Mapping[str, _Target]:
        inputs = definition["inputs"]
        if version_id is None:
            return {name: self.target(tx, value) for name, value in inputs.items()}
        if version_id not in self.recorded:
            recorded = recorded_inputs(tx, version_id)
            if recorded.keys() != inputs.keys():
                raise ProblemError(
                    "version_unknown", detail=f"Version {version_id} lacks a recorded input."
                )
            self.recorded[version_id] = recorded
        return self.recorded[version_id]

    def bound_of(self, tx: Transaction, target: _Target) -> _Bound:
        if target not in self.bound:
            dataset_id, version_id = target
            known = self.at_id(tx, dataset_id)
            definition = self.definition(known)
            if definition is None:
                definition = {} if known.stored is None else known.stored.identity
            if "steps" in definition:
                children = self.children(tx, definition, version_id).values()
                self.bound[target] = _together(self.bound_of(tx, child) for child in children)
            else:
                self.bound[target] = base_definitions.bound_members(
                    definition, aliases=enabled_rules().aliases
                )
        return self.bound[target]

    def lines_of(self, tx: Transaction, target: _Target) -> Lines:
        if target not in self.lines:
            dataset_id, version_id = target
            known = self.at_id(tx, dataset_id)
            definition = self.definition(known)
            if definition is None:
                definition = {} if known.stored is None else known.stored.identity
            if "steps" in definition:
                inputs = {
                    name: self.lines_of(tx, child)
                    for name, child in self.children(tx, definition, version_id).items()
                }
                self.lines[target] = line_rules.output_lines(definition, inputs)
            else:
                if definition.get("identity_version") == 2 and unread_members(definition):
                    raise ProblemError(
                        "requested_option_unavailable",
                        detail=(
                            f"No version of {dataset_id} can build, as its definition states "
                            f"{' and '.join(unread_members(definition))}. Post it without."
                        ),
                    )
                aliases = enabled_rules().aliases
                self.lines[target] = base_definitions.base_lines(
                    definition,
                    between_parties=self.between_parties,
                    name=lambda word: column_name(word, aliases),
                )
        return self.lines[target]


def _together(each: Iterable[_Bound]) -> _Bound:
    together: dict[str, frozenset[str]] = {}
    for bound in each:
        for word, ids in bound.items():
            together[word] = together.get(word, frozenset()) | ids
    return together


def _tree(runtime: DatasetsRuntime) -> _Tree:
    return _Tree(between_parties=between_parties(runtime))


def derive_definition(runtime: DatasetsRuntime, derive: object) -> tuple[str, bytes]:
    """The id and canonical bytes of the body's `derive` member, with old input ids replaced and
    each `share` by `by` stating its `match`. Raises `ProblemError`.
    """
    pointer = "/derive"
    inputs, steps = _checked_form(derive, pointer=pointer)
    _check_names(inputs, steps, pointer=pointer)
    tree = _tree(runtime)
    with runtime.store.transaction() as tx:
        resolved = {
            name: _resolved_input(tx, value, pointer=f"{pointer}/inputs/{name}", tree=tree)
            for name, value in inputs.items()
        }
    definition = {"identity_version": 2, "inputs": resolved, "steps": steps}
    _, canonical = _canonical(definition, pointer=pointer)
    document = json.loads(canonical)
    bound = _check_lines(
        runtime, document, posted=steps, tree=tree, pointer=pointer, restored=False
    )
    _check_members(runtime, document["steps"], pointer=pointer, bound=bound)
    dataset_id, canonical = _canonical(document, pointer=pointer)
    _promote(runtime, tree)
    return dataset_id, canonical


def check_restored(
    runtime: DatasetsRuntime, definition: Mapping[str, Any], *, registered: bool
) -> None:
    """Check a restored derived definition as written.

    The canonicaliser and id check run where the restore is stored. `registered` says whether the
    registry has the id. Raises `ProblemError`.
    """
    pointer = "/definition"
    members = {key: value for key, value in definition.items() if key != "identity_version"}
    inputs, steps = _checked_form(members, pointer=pointer)
    _check_names(inputs, steps, pointer=pointer)
    tree = _restored_inputs(runtime, inputs, pointer=pointer, registered=registered)
    try:
        _, canonical = prepare_definition(definition, rules=enabled_rules())
    except IdentityError:
        return
    document = json.loads(canonical)
    bound = _check_lines(runtime, document, posted=steps, tree=tree, pointer=pointer, restored=True)
    _check_members(runtime, document["steps"], pointer=pointer, bound=bound)
    _promote(runtime, tree)


def check_held_inputs(runtime: DatasetsRuntime, definition: Mapping[str, Any]) -> None:
    """Check only the inputs and depth of a derived definition whose bytes the registry has.

    It reads no rule, line or step, so that later changes to them leave it restorable. Raises
    `ProblemError`.
    """
    tree = _restored_inputs(runtime, definition["inputs"], pointer="/definition", registered=True)
    _promote(runtime, tree)


def _restored_inputs(
    runtime: DatasetsRuntime, inputs: Mapping[str, Any], *, pointer: str, registered: bool
) -> _Tree:
    tree = _tree(runtime)
    with runtime.store.transaction() as tx:
        for name, value in inputs.items():
            _resolved_input(
                tx,
                value,
                pointer=f"{pointer}/inputs/{name}",
                tree=tree,
                restored=True,
                registered=registered,
            )
    return tree


def _checked_form(derive: object, *, pointer: str) -> tuple[dict[str, Any], list[Any]]:
    if not isinstance(derive, dict):
        raise _invalid("A derive is a JSON object of inputs and steps.", pointer=pointer)
    if extra := sorted(frozenset(derive) - _DERIVE):
        raise _invalid("A derive has inputs and steps.", pointer=f"{pointer}/{extra[0]}")
    inputs, steps = derive.get("inputs"), derive.get("steps")
    bounds = input_bounds()
    if not isinstance(inputs, dict) or not inputs:
        raise _invalid("The inputs are a JSON object of named inputs.", pointer=f"{pointer}/inputs")
    if len(inputs) > bounds["derive_inputs"]:
        raise _invalid(
            f"A derive takes at most {bounds['derive_inputs']} inputs.",
            pointer=f"{pointer}/inputs",
        )
    if not isinstance(steps, list) or not steps:
        raise _invalid("The steps are a list of at least one step.", pointer=f"{pointer}/steps")
    if len(steps) > bounds["derive_steps"]:
        raise _invalid(
            f"A derive takes at most {bounds['derive_steps']} steps.", pointer=f"{pointer}/steps"
        )
    for name, value in inputs.items():
        if not _input_form(value):
            raise _invalid(
                "An input is a dataset id or {dataset, version}.",
                pointer=f"{pointer}/inputs/{name}",
            )
    for index, step in enumerate(steps):
        if not isinstance(step, dict):
            raise _invalid("A step is a JSON object.", pointer=f"{pointer}/steps/{index}")
    return inputs, steps


def _check_names(
    inputs: Mapping[str, Any], steps: Sequence[Mapping[str, Any]], *, pointer: str
) -> None:
    """Every reader of the definition gets its names back, a language model among them."""
    most = input_bounds()["derive_name_characters"]
    rule = (
        f"A name of an input or a step has at most {most} characters, each a letter from a to z, a "
        "digit, or one of _ . -"
    )
    if not all(map(derive_name_fits, inputs)):
        raise _invalid(rule, pointer=f"{pointer}/inputs")
    for index, step in enumerate(steps):
        name = step.get("as")
        if isinstance(name, str) and not derive_name_fits(name):
            raise _invalid(rule, pointer=f"{pointer}/steps/{index}/as")


def _input_form(value: object) -> bool:
    if isinstance(value, str):
        return _dataset_id_form(value)
    return (
        isinstance(value, dict)
        and frozenset(value) == _FIXED
        and isinstance(value["dataset"], str)
        and _dataset_id_form(value["dataset"])
        and isinstance(value["version"], str)
        and re.fullmatch(_CV_ID, value["version"]) is not None
    )


def _dataset_id_form(value: str) -> bool:
    return bool(re.fullmatch(_SPEC_ID, value) or re.fullmatch(_OPS_ID, value))


def _resolved_input(
    tx: Transaction,
    value: object,
    *,
    pointer: str,
    tree: _Tree,
    restored: bool = False,
    registered: bool = False,
) -> object:
    """The input as it is stored, after its existence and depth are checked.

    A calculation the registry has (`registered`) still follows a dataset the importer set aside,
    and a new one does not.
    """
    if isinstance(value, str):
        known = _known(tx, value, pointer=pointer, tree=tree, carried_over=not registered)
        _check_depth(tx, known, pointer=pointer, tree=tree)
        return known.dataset.id
    assert isinstance(value, dict)
    known = _known(
        tx, value if restored else value["dataset"], pointer=f"{pointer}/dataset", tree=tree
    )
    dataset_id, version_id = _fixed_version(
        tx, dataset_id=known.dataset.id, version_id=value["version"], pointer=f"{pointer}/version"
    )
    if dataset_id != known.dataset.id:
        known = _known(tx, dataset_id, pointer=f"{pointer}/dataset", tree=tree)
    _check_depth(tx, known, pointer=pointer, tree=tree, version_id=version_id)
    return {"dataset": known.dataset.id, "version": version_id}


def _known(
    tx: Transaction,
    value: str | dict[str, str],
    *,
    pointer: str,
    tree: _Tree,
    carried_over: bool = False,
) -> KnownDefinition:
    """The input dataset, following a move unless a restored version still belongs to it.

    `carried_over` refuses a dataset the importer set aside. Raises `ProblemError` (`404` or `410`).
    """
    dataset_id = _dataset_of(value)
    try:
        if carried_over or re.fullmatch(_OPS_ID, dataset_id):
            with contextlib.suppress(DatasetMoved):
                check_moved(tx, dataset_id)
                if re.fullmatch(_OPS_ID, dataset_id):
                    raise ProblemError("dataset_unknown", detail=f"No dataset {dataset_id}.")
        return tree.at_id(tx, tree.target(tx, value)[0])
    except ProblemError as problem:
        problem.pointer = pointer
        raise


def _fixed_version(
    tx: Transaction, *, dataset_id: str, version_id: str, pointer: str
) -> tuple[str, str]:
    """`version_id` where it has a row of `dataset_id`, else the version the pinned map keeps for
    it.

    Raises `ProblemError` (`410`, or `404 version_unknown`).
    """
    withdrawal = v2_versions.get_withdrawal(tx, version_id)
    if withdrawal is not None:
        raise withdrawal_problem(tx, withdrawal, pointer=pointer)
    version = v2_versions.get_version(tx, version_id)
    if version is not None and version.dataset_id == dataset_id:
        return dataset_id, version_id
    mapping = pinned_map.pinned_version_under(tx, dataset_id, version_id)
    kept = None if mapping is None else v2_versions.get_version(tx, mapping.new_version)
    if kept is not None:
        return kept.dataset_id, kept.version_id
    raise version_unknown(version_id, dataset_id, pointer=pointer)


def _check_depth(
    tx: Transaction,
    known: KnownDefinition,
    *,
    pointer: str,
    tree: _Tree,
    version_id: str | None = None,
) -> None:
    limit = input_bounds()["derive_depth"]
    depth = _depth(tx, known, tree=tree, budget=limit, version_id=version_id, pointer=pointer)
    if depth >= limit:
        raise _invalid(
            f"Derived inputs nest to a depth of at most {limit}, and {known.dataset.id} is "
            f"derived {limit} deep or more.",
            pointer=pointer,
        )


def _depth(
    tx: Transaction,
    known: KnownDefinition,
    *,
    tree: _Tree,
    budget: int,
    version_id: str | None,
    pointer: str,
) -> int:
    """The depth of `known`, capped at `budget`.

    A live derive in the tree rebuilds from its fixed inputs, so a withdrawn one raises its `410` as
    the build would. A fixed version of a derive is read as built.
    """
    if budget == 0:
        return 0
    definition = tree.definition(known)
    if definition is None or "inputs" not in definition:
        return 0
    deepest = 0
    for owner, version in tree.children(tx, definition, version_id).values():
        if version_id is None and version is not None:
            withdrawal = v2_versions.get_withdrawal(tx, version)
            if withdrawal is not None:
                raise withdrawal_problem(tx, withdrawal, pointer=pointer)
        inner = tree.at_id(tx, owner)
        deepest = max(
            deepest,
            _depth(tx, inner, tree=tree, budget=budget - 1, version_id=version, pointer=pointer),
        )
        if deepest == budget - 1:
            break
    return 1 + deepest


def _canonical(definition: Mapping[str, Any], *, pointer: str) -> tuple[str, bytes]:
    _check_references(definition, pointer=pointer)
    try:
        DERIVED.validate_python(definition, strict=True)
    except ValidationError as error:
        at = _schema_pointer(error, pointer=pointer)
        years = any(
            at.startswith(f"{pointer}/steps/{index}/period") and step["op"] == "aggregate"
            for index, step in enumerate(definition["steps"])
        )
        raise _invalid(
            "The derive does not match the derived definition schema."
            if not years
            else "An aggregate's period is all alone. To aggregate some of the years, add a "
            "filter step on period before it.",
            pointer=at,
        ) from None
    rules = enabled_rules()
    for index, step in enumerate(definition["steps"]):
        if step["op"] not in PAIRED or "by" not in step:
            continue
        at = f"{pointer}/steps/{index}"
        try:
            canonical_pairing(step["by"], rules.aliases)
        except IdentityError as exc:
            raise _invalid(f"{exc}.", pointer=f"{at}/by") from None
        if isinstance(step["by"], dict) and step.get("match") == "pooled":
            raise _invalid(
                "A share by a map of columns divides each line by its own line of of, so it is "
                "keyed.",
                pointer=f"{at}/match",
            )
    try:
        return prepare_definition(definition, rules=rules)
    except StepInvalid as exc:
        raise _invalid(f"{exc}.", pointer=f"{pointer}/steps/{exc.step}/{exc.member}") from None
    except IdentityError as exc:
        raise _invalid(str(exc), pointer=pointer) from None


def _schema_pointer(error: ValidationError, *, pointer: str) -> str:
    """The deepest member every refusal of `error` shares, as a JSON pointer.

    A union reports one location per branch, with the branch's name after the members the caller
    wrote, and a step's location has its `op` tag, which is no member. Only the first failing step
    counts.
    """
    locations = [tuple(item["loc"]) for item in error.errors()]
    if locations[0][:1] == ("steps",):
        locations = [parts for parts in locations if parts[:2] == locations[0][:2]]
    shared = []
    for parts in zip(*locations, strict=False):
        if len(set(parts)) > 1:
            break
        shared.append(parts[0])
    if shared[:1] == ["steps"] and len(shared) > 2:
        del shared[2]
    return "/".join([pointer, *(str(part) for part in shared)])


def _check_references(definition: Mapping[str, Any], *, pointer: str) -> None:
    available = set(definition["inputs"])
    for index, step in enumerate(definition["steps"]):
        at = f"{pointer}/steps/{index}"
        if not isinstance(step, dict):
            raise _invalid("A step is a JSON object.", pointer=at)
        for member in ("input", "of"):
            name = step.get(member)
            if isinstance(name, str) and name not in available:
                raise _invalid(
                    f"{member} names {name!r}, which is neither an input nor an earlier step.",
                    pointer=f"{at}/{member}",
                )
        name = step.get("as")
        if isinstance(name, str):
            if name in available:
                raise _invalid(f"{name!r} names an input or step already.", pointer=f"{at}/as")
            available.add(name)


def _check_lines(
    runtime: DatasetsRuntime,
    document: dict[str, Any],
    *,
    posted: Sequence[Any],
    tree: _Tree,
    pointer: str,
    restored: bool,
) -> dict[str, _Bound]:
    """Run the line, tree and build checks on the canonical derived `document`, whose steps are the
    `posted` ones in canonical form, and state each share's `match` in it. Returns what each input
    binds.
    """
    with runtime.store.transaction() as tx:
        lines, bound = {}, {}
        for name, value in document["inputs"].items():
            try:
                target = tree.target(tx, value)
                lines[name] = tree.lines_of(tx, target)
                bound[name] = tree.bound_of(tx, target)
            except ProblemError as problem:
                problem.pointer = f"{pointer}/inputs/{name}"
                raise

    def code_index() -> CodeIndex:
        with runtime.request_scope():
            return runtime.definition_deps().code_index

    def at_one_date() -> frozenset[str]:
        """An input with no version yet, or one that cannot be read, says nothing."""
        versions = {}
        with runtime.store.transaction() as tx:
            for name, value in document["inputs"].items():
                dataset_id, version_id = tree.target(tx, value)
                if version_id is None and (row := v2_versions.get_dataset(tx, dataset_id)):
                    version_id = row.latest_version
                if version_id is not None:
                    versions[name] = InputVersion(dataset_id=dataset_id, version_id=version_id)
        try:
            return StoredInputs(store=runtime.store, code_index=code_index()).held_at_one_date(
                versions
            )
        except InputUnreadable:
            return frozenset()

    try:
        _check_steps(
            document,
            lines,
            posted=posted,
            pointer=pointer,
            restored=restored,
            code_index=code_index,
            at_one_date=at_one_date,
        )
    except _PartyUnstated as refused:
        if (request := _opened(refused, document, tree=tree)) is not None:
            refused.detail = f"{refused.detail} The request in next opens it."
            refused.next_requests = [request]
        raise
    return bound


def _opened(
    refused: _PartyUnstated, document: Mapping[str, Any], *, tree: _Tree
) -> dict[str, Any] | None:
    """The request that stores the base input with the party opened, or `None` where its definition
    can open none.
    """
    inputs = {step["as"]: step["input"] for step in document["steps"]}
    name = refused.name
    while name in inputs:
        name = inputs[name]
    dataset_id = _dataset_of(document["inputs"][name])
    definition = tree.definitions.get(dataset_id) or {}
    opened = sorted({*definition.get("open_roles", ()), refused.word})
    try:
        prepare_definition({**definition, "open_roles": opened}, rules=enabled_rules())
    except IdentityError:
        return None
    return next_request(
        "POST", "/v2/datasets", body={"base": dataset_id, "set": {"open_roles": opened}}
    )


def _check_steps(
    document: dict[str, Any],
    inputs: Mapping[str, Lines],
    *,
    posted: Sequence[Any],
    pointer: str,
    restored: bool,
    code_index: Callable[[], CodeIndex],
    at_one_date: Callable[[], Collection[str]] = frozenset,
) -> None:
    """The line checks, which state each share's `match` in `document`. A `restored` one states it
    already. Raises `ProblemError` at the posted member.
    """
    aliases = enabled_rules().aliases
    lines = dict(inputs)
    steps = document["steps"]
    for index, step in enumerate(steps):
        at = f"{pointer}/steps/{index}"
        source = lines[step["input"]]
        posted_step = posted[index]
        _check_amounts(step, lines, at=at)
        match step["op"]:
            case "growth":
                _check_periods(step, source, at=at)
            case "rank":
                _check_periods(step, source, at=at)
                _check_partition(step, source, at=at)
            case "aggregate":
                _check_aggregate(
                    step, posted_step, source, at=at, aliases=aliases, code_index=code_index
                )
            case "share":
                _check_share(step, lines, at=at, restored=restored)
            case "compare":
                _check_compare(step, lines, at=at, restored=restored)
            case "join":
                _check_pairs(step, lines, at=at)
            case "filter":
                column = step["where"]["column"]
                if column not in {PERIOD, VALUE, *source.attributes}:
                    _check_column(column, source, name=step["input"], pointer=f"{at}/where/column")
                _check_classes(step["where"], pointer=f"{at}/where/in")
        _check_ratios(step, lines, document, at=at, at_one_date=at_one_date)
        if not restored:
            _check_two_amounts(step, source, document, at=at)
        lines[step["as"]] = line_rules.step_lines(step, lines)
    _check_tree(steps, pointer=pointer)
    try:
        check_steps(document, lines=inputs)
    except StepRefused as refused:
        index = next(i for i, step in enumerate(steps) if step["as"] == refused.step)
        at = f"{pointer}/steps/{index}"
        problem = derive_step_problem(refused.code.value)
        raise ProblemError(
            problem["code"],
            cause=problem.get("cause"),
            detail=refused.refusal.message,
            pointer=at if refused.member is None else f"{at}/{refused.member}",
        ) from None
    except ValidationError as error:
        raise _invalid(
            "The derive compiles to an analysis request its schema refuses: "
            f"{error.errors()[0]['msg']}",
            pointer=f"{pointer}/steps",
        ) from None


def _check_amounts(step: Mapping[str, Any], lines: Mapping[str, Lines], *, at: str) -> None:
    for side in ("input", "of"):
        if side in step and lines[step[side]].ordinal and line_rules.barred(step, side, lines):
            raise ProblemError(
                "derive_step_invalid",
                cause="derived_input_ordinal",
                detail=(
                    f"The values of {step[side]} are positions in a ranking, which can be "
                    "subtracted and not added, ranked, divided or read as a relative change. Read the "
                    "input of the rank step, or give the rank step a limit for amounts."
                ),
                pointer=f"{at}/{side}",
            )


def _check_ratios(
    step: Mapping[str, Any],
    lines: Mapping[str, Lines],
    definition: Mapping[str, Any],
    *,
    at: str,
    at_one_date: Callable[[], Collection[str]],
) -> None:
    """Refused in the words a build would use."""
    for side in ("input", "of"):
        if side not in step or not (barred := line_rules.barred(step, side, lines)):
            continue
        code = (
            RefusalCode.QUOTIENT_OF_SIDE_UNIT_UNSUPPORTED
            if Use.DIVIDE in barred
            else RefusalCode.COMPOSED_UNIT_SUM_UNSUPPORTED
        )
        if Use.ADD_YEARS in barred:
            detail = ratio_years_detail(step["as"], definition, at_one_date=at_one_date())
        elif barred == {Use.ADD_WHOLES}:
            detail = ratio_wholes_detail(step["as"], definition)
        else:
            detail = ratio_detail(code, step)
        raise ProblemError(
            "derive_step_invalid",
            cause=code.value,
            detail=detail,
            pointer=f"{at}/{side}",
        )


def _check_partition(step: Mapping[str, Any], source: Lines, *, at: str) -> None:
    if not source.names:
        raise _invalid(
            f"{step['input']} has one line, so there is nothing to rank. Rank a step that keeps a "
            "column besides period.",
            pointer=f"{at}/input",
        )
    within = frozenset(step.get("partition_by", ()))
    for word in sorted(within):
        _check_column(word, source, name=step["input"], pointer=f"{at}/partition_by")
    if within and source.keys <= within:
        raise _invalid(
            f"partition_by names every key column of {step['input']}, {_listed(source.keys)}, so "
            "each group has one line and nothing to rank. Leave out the column to rank.",
            pointer=f"{at}/partition_by",
        )


def _check_classes(where: Mapping[str, Any], *, pointer: str) -> None:
    if where["column"] not in CLASS_WORDS:
        return
    if unknown := [value for value in where.get("in", ()) if value not in PARTY_CLASSES]:
        raise ProblemError(
            "derive_step_invalid",
            cause=RefusalCode.FILTER_PREDICATE_TYPE_MISMATCH.value,
            detail=(
                f"{where['column']} has no class {', '.join(unknown[:_NAMED_CODES])}. Its classes: "
                f"{', '.join(PARTY_CLASSES)}."
            ),
            pointer=pointer,
        )


def _check_periods(step: Mapping[str, Any], source: Lines, *, at: str) -> None:
    """A `rank` over a span ranks each line by its one whole span, which `latest` names."""
    if source.kind == "span" and step["op"] == "growth":
        raise ProblemError(
            "derive_step_invalid",
            cause="derived_input_unusable",
            detail=(
                f"{step['input']} labels each line with one span of periods, so a growth "
                "over it has no period to read."
            ),
            pointer=f"{at}/input",
        )
    if source.kind == "span" and step["period"] != "latest":
        raise ProblemError(
            "derive_step_invalid",
            cause="derived_input_unusable",
            detail=(
                f"{step['input']} labels each line with one span of periods, so a rank over "
                "it ranks each whole span and states no period."
            ),
            pointer=f"{at}/period",
        )
    if step["op"] != "growth":
        return
    start, end = step["period"].get("from"), step["period"]["to"]
    if isinstance(start, int) and isinstance(end, int):
        ordered = start < end
    else:
        first, last = bound_offset(start), bound_offset(end)
        ordered = first is None or last is None or first < last
    if not ordered:
        raise _invalid("A growth's from comes before its to.", pointer=f"{at}/period")


def _check_aggregate(
    step: Mapping[str, Any],
    posted: Any,
    source: Lines,
    *,
    at: str,
    aliases: Mapping[str, str],
    code_index: Callable[[], CodeIndex],
) -> None:
    _check_left_out(step, source, at=at)
    for item in step["by"]:
        word = item["role"] if line_rules.is_level(item) else item
        item_at = _by_pointer(posted, word, at=at, aliases=aliases)
        if word != PERIOD and not source.groups_by(word):
            _check_column(word, source, name=step["input"], pointer=item_at)
        if not line_rules.is_level(item):
            continue
        if not source.base:
            raise ProblemError(
                "rollup_not_summable",
                detail=(
                    f"{step['input']} is no base dataset's frame, so its codes cannot be "
                    "rolled up by level. Aggregate by level directly over an input that is a "
                    "base dataset."
                ),
                pointer=item_at,
            )
        index = code_index()
        allowed = level_axes(index.declarations)
        if word not in allowed:
            raise ProblemError(
                "rollup_not_summable",
                detail=(
                    f"{item['role']} has no code hierarchy whose codes add up to their "
                    f"ancestors. Roles that roll up by level: {', '.join(sorted(allowed))}."
                ),
                pointer=item_at,
            )
        if step["operation"] != "sum":
            raise ProblemError(
                "rollup_not_summable",
                detail="A role at a level rolls its codes up by sum alone.",
                pointer=f"{at}/operation",
            )
        _check_level(word, item["level"], source, index=index, pointer=item_at)


def _check_left_out(step: Mapping[str, Any], source: Lines, *, at: str) -> None:
    pointer = f"{at}/leave_out"
    slots = source.slots | source.codes
    named = source.names | source.codes if source.base else source.names
    read = member_columns(
        {line_rules.engine_column(word, slots=slots) for word in named},
        {line_rules.engine_column(word, slots=slots) for word in line_rules.by_words(step)},
    )
    for entry in step.get("leave_out", ()):
        word = entry["column"]
        if line_rules.engine_column(word, slots=slots) not in read:
            _check_column(word, source, name=step["input"], pointer=pointer)
            raise ProblemError(
                "derive_step_invalid",
                cause="role_ambiguous",
                detail=f"{step['as']} does not read {word} by its members, so none is left out.",
                pointer=pointer,
            )


type _Stated = tuple[str, str, str, list[str]]
"""The request member, whether it is kept or left out, its column and its ids."""


def _check_members(
    runtime: DatasetsRuntime,
    steps: Sequence[Mapping[str, Any]],
    *,
    pointer: str,
    bound: Mapping[str, _Bound] = MappingProxyType({}),
) -> None:
    """Refuse a period, or a member to keep or leave out, that neither the release nor its graph
    has.

    Else the definition would state whatever a caller wrote, and the texts of its versions quote no
    id without a name. An id an input binds is accepted, since the data can have it.
    """
    stated: list[_Stated] = []
    held = dict(bound)
    aliases = enabled_rules().aliases

    def unbound(step: Mapping[str, Any], word: str, values: Iterable[str]) -> list[str]:
        known = held.get(step["input"], {}).get(word, frozenset())
        ids = (canonical_id(value.removeprefix(_DCID), aliases) for value in values)
        return [ref for ref in ids if ref not in known]

    for number, step in enumerate(steps):
        at = f"{pointer}/steps/{number}"
        held[step["as"]] = _together(
            held.get(step[side], {}) for side in ("input", "of") if side in step
        )
        where = step.get("where", {})
        if where.get("column") == PERIOD:
            if not all(map(_is_period, where.get("in", ()))):
                raise _invalid(
                    "A period is YYYY, YYYY-MM or YYYY-MM-DD, or two of them joined by /.",
                    pointer=f"{at}/where/in",
                )
        elif "in" in where and where["column"] == VALUE:
            raise _invalid(
                "A filter compares value with a number. An in names members of another column.",
                pointer=f"{at}/where/in",
            )
        elif "in" in where:
            word = where["column"]
            stated.append((f"{at}/where/in", "filter", word, unbound(step, word, where["in"])))
        stated += (
            (
                f"{at}/leave_out",
                "leave_out",
                entry["column"],
                unbound(step, entry["column"], entry["values"]),
            )
            for entry in step.get("leave_out", ())
        )
    if not any(ids for *_, ids in stated):
        return
    with runtime.request_scope():
        deps = runtime.definition_deps()
        index = deps.code_index
        unlisted: list[_Stated] = []
        most = input_bounds()["derive_graph_members"]
        counted: set[str] = set()
        for at, verb, word, ids in stated:
            if word in PARTY_WORDS:
                ids = _not_listed(ids, index=index)
                unlisted.append((at, verb, word, ids))
            elif unknown := unknown_codes(ids, word, index=index):
                raise _code_unknown(unknown, word, verb=verb, index=index, pointer=at)
            if word in PARTY_WORDS or word not in index.declarations:
                counted.update(ids)
            if len(counted) > most:
                raise _invalid(
                    f"The steps name more than {most} members that the API does not list. Name "
                    "fewer.",
                    pointer=at,
                )
        absent = _not_in_graph(
            deps.graph,
            unlisted,
            deadline=sdmx_deadline(runtime.settings.definition_timeout_seconds),
            pointer=f"{pointer}/steps",
        )
    for at, verb, word, ids in unlisted:
        if unknown := [ref for ref in ids if ref in absent]:
            detail = (
                f"No {word} has the id {', '.join(unknown[:_NAMED_CODES])}. Name a {word} by its "
                "id, such as country/KEN."
            )
            raise _member_unknown(verb, "invalid_role_ref", detail=detail, pointer=at)


def _is_period(value: str) -> bool:
    try:
        parse_time_period(value)
    except FrameError:
        return False
    return True


def _code_unknown(
    unknown: Sequence[str], word: str, *, verb: str, index: CodeIndex, pointer: str
) -> ProblemError:
    example = next((row.dcid for row in index.codes_by_system.get(word, ())), None)
    return _member_unknown(
        verb,
        "requested_option_unavailable",
        detail=(
            f"{word} has no code with the id {', '.join(unknown[:_NAMED_CODES])}. A {verb} "
            "names a code by its id" + ("." if example is None else f", such as {example}.")
        ),
        pointer=pointer,
    )


def _member_unknown(verb: str, kept: str, *, detail: str, pointer: str) -> ProblemError:
    if verb == "leave_out":
        return ProblemError(
            "derive_step_invalid",
            cause=RefusalCode.LEFT_OUT_MEMBER_ABSENT.value,
            detail=detail,
            pointer=pointer,
        )
    return ProblemError(kept, detail=detail, pointer=pointer)


def _not_listed(ids: Sequence[str], *, index: CodeIndex) -> list[str]:
    aliases = enabled_rules().aliases
    return [
        ref
        for ref in ids
        if not any(is_listed_party(index, name) for name in node_names(ref, aliases))
    ]


def _not_in_graph(
    graph: GraphReader, stated: Sequence[_Stated], *, deadline: float, pointer: str
) -> set[str]:
    """Ids of `stated` that are no node of `graph` under any name.

    The graph can leave a node empty in a read of several, so a name counts as no node only where a
    read of it alone says so. The first id with no other name ends those reads. Raises
    `ProblemError` (`400`, or a retryable `503`).
    """
    aliases = enabled_rules().aliases
    names = {
        ref: list(filter(NODE_ID.fullmatch, node_names(ref, aliases)))
        for _, _, _, ids in stated
        for ref in ids
    }
    if impossible := {ref for ref, known in names.items() if not known}:
        return impossible
    if not names:
        return set()

    def read(asked: list[str], *, alone: bool) -> tuple[set[str], set[str]]:
        """A name left out of a read that is `alone` ends it, with nothing known of the others."""
        try:
            types = graph.node_arcs_many(
                asked,
                properties=("typeOf",),
                individual_probe_budget=None if alone else 0,
                deadline=deadline,
            )
        except (*GRAPH_ERRORS, GraphCapExceededError) as exc:
            if request_refused(exc):
                raise _invalid(
                    "The graph refuses to read the members that the steps name by id together, "
                    "and does not say which it refuses. Name fewer of them to find it.",
                    pointer=pointer,
                ) from None
            if not (omitted := omitted_of(exc).intersection(asked)):
                raise graph_unavailable() from None
            return set(), set(omitted)
        empty = {name for name in asked if types.get(name) is None}
        return {*asked} - empty, empty

    nodes, _ = read(sorted({name for known in names.values() for name in known}), alone=False)
    doubted = {ref: known for ref, known in names.items() if nodes.isdisjoint(known)}
    left = list(dict.fromkeys(name for known in doubted.values() for name in known))
    absent: set[str] = set()
    while left:
        found, empty = read(left[:_READ_ALONE], alone=True)
        absent |= empty
        if unknown := {ref for ref, known in doubted.items() if absent.issuperset(known)}:
            return unknown
        left = [name for name in left if name not in found and name not in empty]
    return set()


def _check_level(column: str, level: int, source: Lines, *, index: CodeIndex, pointer: str) -> None:
    """Refuse a `level` above a code the dataset binds, which it has only in part."""
    bound = source.bound.get(column, frozenset())
    held = {code for each in bound for code in index.expansion(each)}

    def in_part(depth: int) -> list[str]:
        above = {code: index.ancestor_at_depth(code, depth) for code in bound}
        return sorted(code for code, over in above.items() if over is not None and over not in held)

    if not (cut := in_part(level)):
        return
    deepest = max(_levels_above(code, index=index) for code in held)
    whole = [str(depth) for depth in range(level + 1, deepest + 1) if not in_part(depth)]
    named = ", ".join(
        f"{code} (level {_levels_above(code, index=index)})" for code in cut[:_NAMED_CODES]
    )
    more = f" and {len(cut) - _NAMED_CODES} more" if len(cut) > _NAMED_CODES else ""
    raise ProblemError(
        "rollup_not_summable",
        detail=(
            f"The dataset binds {column} to {named}{more}, and level {level} lies above. A line "
            "there would have the name of a code and only part of its amounts. "
            f"Send level {' or '.join(whole)}, or {column} alone for a line for each code."
        ),
        pointer=pointer,
    )


def _levels_above(code: str, *, index: CodeIndex) -> int:
    depth = 0
    while index.ancestor_at_depth(code, depth + 1) is not None:
        depth += 1
    return depth


def _check_pairs(step: Mapping[str, Any], lines: Mapping[str, Lines], *, at: str) -> None:
    for left, right in line_rules.pairs_of(step["by"]).items():
        for side, word in ((step["input"], left), (step["of"], right)):
            _check_column(word, lines[side], name=side, pointer=f"{at}/by")


def _check_compare(
    step: dict[str, Any], lines: Mapping[str, Lines], *, at: str, restored: bool
) -> None:
    source, of = lines[step["input"]], lines[step["of"]]
    stated = "by" in step
    if stated:
        _check_pairs(step, lines, at=at)
    if line_rules.unpaired_keys(step, lines):
        raise ProblemError(
            "derive_step_invalid",
            cause="role_ambiguous",
            detail=(
                f"{step['input']} has the key columns {_listed(source.keys)} and "
                f"{step['of']} has {_listed(of.keys)}. A compare matches every key column of "
                f"both sides. {_compare_edit(step, lines)}"
            ),
            pointer=f"{at}/by" if stated else f"{at}/of",
        )
    if stated and not isinstance(step["by"], dict) and source.keys == of.keys:
        if line_rules.pairs_of(step["by"]).keys() != source.keys:
            return
        if restored:
            raise _invalid(
                "A stored compare on every key column of both sides states no by.",
                pointer=f"{at}/by",
            )
        del step["by"]


def _compare_edit(step: Mapping[str, Any], lines: Mapping[str, Lines]) -> str:
    sides = sorted((step["input"], step["of"]), key=lambda side: len(lines[side].keys))
    fewer, more = (lines[side].keys for side in sides)
    if len(fewer) == len(more):
        return (
            "Send a by that maps each key column of the input to the column of of with the same "
            "members."
        )
    if not fewer:
        return (
            f"Add an aggregate step over {sides[1]} by period alone, and compare that step with "
            "no by."
        )
    if fewer < more:
        return (
            f"Add an aggregate step over {sides[1]} by {_listed(fewer)}, and compare that step "
            "with no by."
        )
    return (
        f"Add an aggregate step over {sides[1]} that keeps {len(fewer)} of its key columns, and "
        "compare that step by a map of each key column of the input to the column of of with the "
        "same members."
    )


def _check_share(
    step: dict[str, Any],
    lines: Mapping[str, Lines],
    *,
    at: str,
    restored: bool,
) -> None:
    pairs = line_rules.pairs_of(step.get("by"))
    if not pairs:
        if "match" in step:
            raise _invalid("A share with no by states no match.", pointer=f"{at}/match")
        return
    source, of = lines[step["input"]], lines[step["of"]]
    for word in sorted(pairs.keys() & source.unstated):
        raise _PartyUnstated(
            word, name=step["input"], pointer=f"{at}/by", cause="share_of_key_unknown"
        )
    if unknown := pairs.keys() - source.names:
        raise ProblemError(
            "derive_step_invalid",
            cause="share_of_key_unknown",
            detail=(
                f"{step['input']} has no column {_listed(frozenset(unknown))}. Its columns: "
                f"{_listed(source.names)}.{_edit_for(unknown, source, name=step['input'])}"
            ),
            pointer=f"{at}/by",
        )
    if restored and "match" not in step:
        raise _invalid("A stored share by a column states its match.", pointer=f"{at}/match")
    match = step.get("match") or line_rules.share_match(step, lines)
    lacking = frozenset(pairs.values()) - of.names
    if lacking and isinstance(step["by"], dict):
        raise ProblemError(
            "derive_step_invalid",
            cause="share_of_key_unknown",
            detail=(
                f"{step['of']} has no column {_listed(lacking)}. Its columns: {_listed(of.names)}."
                f"{_edit_for(lacking, of, name=step['of'])}"
            ),
            pointer=f"{at}/by",
        )
    if match is None or (match == "keyed" and lacking):
        unkeyed = _listed(frozenset(pairs.values()) - of.keys)
        # A map needs a column of `of` for each of `by`, one of them under another name.
        mapped = (
            f"a by that maps each column of the input to the column of {step['of']} with the same "
            "members, "
            if len(of.names) >= len(pairs) and of.names - pairs.keys()
            else ""
        )
        raise ProblemError(
            "derive_step_invalid",
            cause="share_of_key_unknown",
            detail=(
                f"{step['of']} has no key column {unkeyed}. Its key columns: {_listed(of.keys)}. "
                f'Its other columns: {_listed(of.columns)}. Send match "pooled" to divide every '
                f"line by the total of {step['of']}, {mapped}or an of with a line for each "
                f"{unkeyed}."
            ),
            pointer=f"{at}/of",
        )
    step["match"] = match


def _check_two_amounts(
    step: Mapping[str, Any], source: Lines, document: Mapping[str, Any], *, at: str
) -> None:
    if step["op"] not in ("compare", "share") or step.get("match") == "pooled":
        return
    by = line_rules.pairs_of(step.get("by"))
    if not _reads_itself(step, document, by=source.keys if step["op"] == "compare" else by.keys()):
        return
    if step["op"] == "compare":
        raise _invalid(
            f"Both sides have the amounts of {step['input']}. A compare takes two different "
            "inputs or steps.",
            pointer=f"{at}/of",
        )
    detail = f"{step['of']} has the amounts of {step['input']}, so each is divided by itself."
    refused = ProblemError(
        "derive_step_invalid", cause="share_of_itself", detail=detail, pointer=f"{at}/of"
    )
    if columns := sorted(by or source.keys):
        pooled = {**step, "by": columns if len(columns) > 1 else columns[0], "match": "pooled"}
        steps = [pooled if each is step else each for each in document["steps"]]
        derive = {"inputs": document["inputs"], "steps": steps}
        refused.next_requests = [next_request("POST", "/v2/datasets", body={"derive": derive})]
        refused.detail = (
            f'{detail} The request in next sends match "pooled", which gives the share of each '
            f"{' and '.join(columns)} in the total."
        )
    raise refused


def _reads_itself(
    step: Mapping[str, Any], document: Mapping[str, Any], *, by: Collection[str]
) -> bool:
    pairs = line_rules.pairs_of(step.get("by"))
    if any(left != right for left, right in pairs.items()):
        return False
    source, of = (_reads(step[side], document, by=by) for side in ("input", "of"))
    return source == of


def _reads(name: str, document: Mapping[str, Any], *, by: Collection[str]) -> object:
    """The input or step under each sum that keeps the `by` columns and leaves nobody out."""
    steps = {step["as"]: step for step in document["steps"]}
    while (
        (step := steps.get(name)) is not None
        and step["op"] == "aggregate"
        and step["operation"] == "sum"
        and years_operation(step) is None
        and "leave_out" not in step
        and {*by} <= {item for item in step["by"] if isinstance(item, str)}
    ):
        name = step["input"]
    return document["inputs"].get(name, name)


class _PartyUnstated(ProblemError):
    """A step names a party that its base definition neither binds nor opens."""

    def __init__(
        self, word: str, *, name: str, pointer: str, cause: str = "role_ambiguous"
    ) -> None:
        super().__init__(
            "derive_step_invalid",
            cause=cause,
            detail=(
                f"The definition of {name} says nothing of its {word}, so no step can name it. "
                f"Derive from a dataset whose definition opens or names the {word}."
            ),
            pointer=pointer,
        )
        self.word = word
        self.name = name


def _check_column(word: str, lines: Lines, *, name: str, pointer: str) -> None:
    party = ATTRIBUTE_WORDS.get(word, word)
    if party in lines.unstated:
        raise _PartyUnstated(party, name=name, pointer=pointer)
    if word not in lines.names:
        raise ProblemError(
            "derive_step_invalid",
            cause="role_ambiguous",
            detail=(
                f"{name} has no column {word}. Its columns: {_listed(lines.names)}."
                f"{_edit_for({word}, lines, name=name)}"
            ),
            pointer=pointer,
        )


def _edit_for(words: Collection[str], lines: Lines, *, name: str) -> str:
    """Empty where no code, class or type column of `words` can be opened."""
    for word in sorted(words):
        if word in lines.attributes:
            return (
                f" An aggregate step over {name} by {word} and each other column to keep gives it "
                "one, and a filter step can keep its members by it. Read that step here."
            )
        held = lines.bound.get(word)
        states = f" The dataset under {name} " + (
            f"binds {word} to one code" if held else f"leaves {word} out"
        )
        if word in lines.codes:
            return (
                f"{states}. Add an aggregate step directly over that dataset by {word} and each "
                "other column to keep, and read that step here."
            )
        if word in lines.overlapping:
            why = (
                f"the codes of {word} do not add up"
                if held
                else "its codes do not add up to the dataset's total"
            )
            return (
                f"{states}, and {why}. Set shape.slots.{word} of that dataset to a set of codes "
                "for a line for each."
            )
    return ""


def _check_tree(steps: Sequence[Mapping[str, Any]], *, pointer: str) -> None:
    read = {name for step in steps for name in (step["input"], step.get("of")) if name}
    for index, step in enumerate(steps[:-1]):
        if step["as"] not in read:
            raise _invalid(
                f"No later step reads {step['as']}. Every step but the last is read.",
                pointer=f"{pointer}/steps/{index}",
            )
    limit = input_bounds()["derive_nodes"]
    if (nodes := line_rules.expanded_nodes(steps)) > limit:
        raise _invalid(
            f"The steps expand to {nodes} analysis nodes, a step read twice counted twice, "
            f"and a derive expands to at most {limit}.",
            pointer=f"{pointer}/steps",
        )


def _by_pointer(posted: Any, word: str, *, at: str, aliases: Mapping[str, str]) -> str:
    by = posted.get("by") if isinstance(posted, dict) else None
    if not isinstance(by, list):
        return f"{at}/by"
    for position, item in enumerate(by):
        named = item.get("role") if isinstance(item, dict) else item
        if isinstance(named, str) and column_name(named, aliases) == word:
            return f"{at}/by/{position}"
    return f"{at}/by"


def _dataset_of(value: Any) -> str:
    return value if isinstance(value, str) else value["dataset"]


def _listed(words: frozenset[str]) -> str:
    return ", ".join(sorted(words)) or "none"


def _promote(runtime: DatasetsRuntime, tree: _Tree) -> None:
    for dataset_id in tree.defined:
        promote_definition(runtime.store, dataset_id)


def _invalid(detail: str, *, pointer: str) -> ProblemError:
    return ProblemError("request_invalid", detail=detail, pointer=pointer)


__all__ = ["check_held_inputs", "check_restored", "derive_definition"]
