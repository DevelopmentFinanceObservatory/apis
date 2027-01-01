"""Check 2 of an `ops_` recipe's proof (`ops_proof.rows_digests`): the legacy tree read live
and its decompiled definition, computed by the analysis runner over the same input versions,
give one output digest, and another digest when the rows read differ. Which stored recipes share
a normal form's proof (`ops_proof.ineligible`, `ops_proof.live_recipe`)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import nullcontext
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any, cast

import pytest
from dfo_frame_grammar import Frame
from dfo_spec_kit.identity import IdentityError

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.kernel.memberships import Memberships, PartyCells
from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_analysis_engine.spec.recipe import (
    derived_nodes,
    normal_form,
    normal_form_hash,
    rolling_places,
)
from dfo_apis.datasets.analysis.builds import ops_proof, step_columns
from dfo_apis.datasets.analysis.builds.ops_decompile import (
    HeldReason,
    MappedRoot,
    Proven,
    structural_proof,
)
from dfo_apis.datasets.analysis.builds.ops_proof import (
    Inputs,
    OpsProver,
    ProofReason,
    Unproven,
    ineligible,
    live_recipe,
    rows_digests,
)
from dfo_apis.datasets.analysis.builds.plan import compute_plan
from dfo_apis.datasets.analysis.builds.run import Shared
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import InputVersion, calculation_plan
from dfo_apis.datasets.analysis.recipes.forms import FROZEN_MARK, PINNED_FILE, RECIPE_FORM
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.analysis.runner.planning import recipe_body
from dfo_apis.datasets.analysis.runner.requests import (
    AnalysisRequest,
    AnalysisTooLarge,
    DerivedRoot,
    LatestAsked,
    LocatedRoot,
    RecipeFrozen,
    RecipeNotMigrated,
    RootRecipeMissing,
    RootRenderingUnreadable,
)
from dfo_apis.datasets.frames.query_options import QueryOptionsInvalid
from dfo_apis.datasets.serving.builds.engine_query import DefinitionNotBuildable
from dfo_apis.datasets.wire.codes.materialise import CapabilityUnavailable
from dfo_apis.stores.database.ops_proofs import StoredRecipe
from dfo_apis.stores.specs.v2 import prepare_definition
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.materialise.output.reshape import ColumnUnknownError, RollupNotSummableError
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from tests.apis.datasets._analysis_doubles import CellRules
from tests.apis.datasets._frame_chunks import frame_of_rows
from tests.apis.datasets.analysis.builds._inputs import OwnInputs, no_store
from tests.apis.datasets.analysis.builds.test_absent_years import _REPORTED as AID_REPORTED
from tests.apis.datasets.analysis.builds.test_absent_years import _ROWS as AID_ROWS
from tests.apis.datasets.analysis.builds.test_absent_years import _source as aid_source
from tests.apis.datasets.analysis.builds.test_build import _Flows as FlowVersions
from tests.apis.datasets.analysis.builds.test_build import flow_source
from tests.apis.datasets.analysis.builds.test_ops_decompile import (
    _BY_RECIPIENT,
    _TWO,
    A2,
    B2,
    RULES,
    A,
    B,
    _canonical,
    _definition,
    _frame,
    _Frames,
)

_LEGACY_CV = "cv_" + "c" * 32
_HEAD = "cv_" + "f" * 32
_PAIR = DerivedRoot(spec_id="ops_" + "1" * 32, content_version="ocv_" + "1" * 32)
_DEFINITION = _canonical(
    _definition(
        {"as": "step0", "op": "compare", "input": "in0", "of": "in1"},
        {
            "as": "step1",
            "op": "rank",
            "input": "step0",
            "by": "value",
            "limit": 1,
            "period": {"last": 2},
        },
        inputs=_TWO,
    )
)
_ROWS = {
    "A": [
        ("country/KEN", "2019", 4.0),
        ("country/KEN", "2020", 10.0),
        ("country/UGA", "2019", 1.0),
        ("country/UGA", "2020", 30.0),
    ],
    "B": [
        ("country/KEN", "2019", 1.0),
        ("country/KEN", "2020", 3.0),
        ("country/UGA", "2019", 1.0),
        ("country/UGA", "2020", 5.0),
    ],
}
_INPUTS = Inputs(
    roots={
        A: MappedRoot(dataset_id=A2, lines=_BY_RECIPIENT, columns=("recipient",)),
        B: MappedRoot(dataset_id=B2, lines=_BY_RECIPIENT, columns=("recipient",)),
    },
    heads={A2: _HEAD, B2: _HEAD},
)


def _legacy_recipe() -> dict:
    """The recipe the runner records for `_DEFINITION` read from the legacy roots `A`, `B`."""
    request = calculation_plan(
        _DEFINITION,
        versions={
            name: InputVersion(dataset_id=dataset, version_id=_LEGACY_CV)
            for name, dataset in _DEFINITION["inputs"].items()
        },
        lines=dict.fromkeys(_DEFINITION["inputs"], _BY_RECIPIENT),
    )
    frames = {A: _frame(_ROWS["A"]), B: _frame(_ROWS["B"])}
    computed = compute_plan(request, source=_Frames(frames))
    return dict(recipe_body(computed.evaluation, computed.roots))


@dataclass
class _Reread(CellRules, _Frames):
    """`_Frames` whose frames move after `moves` reads, as a store whose rows changed between
    the two runs of check 2 would."""

    moved: dict[str, Frame] | None = None
    moves: int = 0
    latest_asked: LatestAsked | None = None
    memberships = Memberships(
        parties=lambda _ref: None,
        places=lambda _refs: (),
        party=lambda *_: PartyCells(),
        series=None,
        single=lambda _role, _ref: False,
        inside=lambda _role, _ref, _total: False,
    )

    def read(self, root: LocatedRoot) -> Frame:
        self.reads.append(root.dataset.spec_id)
        if self.moved is not None and len(self.reads) > self.moves:
            return self.moved[root.dataset.spec_id]
        return super().read(root)


def _stored(source: _Frames) -> StoredVersions:
    """`source` as the prover's versions, which adds no column of its own."""
    stored = cast(Any, source)
    stored.reading = lambda definition, *, lines: source
    # No input is a calculation, so none is computed again.
    stored.compares, stored.shared = False, Shared()
    stored.strict_replay = False
    stored.stored_inputs = no_store()
    stored.version = lambda version_id: SimpleNamespace(inputs={})
    stored.asked_for = lambda root, columns, *, without_party_totals: source.read(root)
    return stored


def _proven_definition() -> dict:
    return _canonical({**_DEFINITION, "inputs": {"in0": A2, "in1": B2}})


def test_check_2_gives_one_digest_for_the_legacy_tree_and_its_definition():
    recipe = _legacy_recipe()
    source = _Reread(frames={A2: _frame(_ROWS["A"]), B2: _frame(_ROWS["B"])})

    legacy, candidate = rows_digests(
        _PAIR, recipe, _proven_definition(), inputs=_INPUTS, source=_stored(source)
    )

    assert legacy == candidate
    assert legacy.startswith("out_")
    # Both runs read the mapped datasets at their heads, never the legacy roots.
    assert sorted(set(source.reads)) == [A2, B2]


def test_a_recipe_is_proven_at_its_own_latest_year_where_its_definition_names_places():
    """One of the two places stops in 2019, so a build of the definition would count from there."""
    rows = [
        ("country/KEN", "2019", 4.0),
        ("country/KEN", "2020", 1.0),
        ("country/UGA", "2019", 9.0),
    ]
    source = _Reread(frames={A2: _frame(rows), B2: _frame(rows)})
    source.latest_asked = LatestAsked(named=dict.fromkeys((A2, B2), frozenset({"destination"})))

    legacy, candidate = rows_digests(
        _PAIR, _legacy_recipe(), _proven_definition(), inputs=_INPUTS, source=_stored(source)
    )

    assert legacy == candidate


def test_an_input_is_mapped_with_its_one_year_and_its_group_totals(monkeypatch):
    columns = ("stat_var", "recipient", "time_period", "value", "unit")
    monkeypatch.setattr(ops_proof, "_mapped_dataset", lambda tx, old: {A: A2, B: B2}[old])
    monkeypatch.setattr(
        ops_proof, "input_lines", lambda tx, definition, **_: dict.fromkeys((A2, B2), _BY_RECIPIENT)
    )
    definitions = {
        A2: {
            "open_roles": ["recipient"],
            "party_totals": "kept",
            "window": {"kind": "range", "from": 2022, "to": 2022},
        },
        B2: {
            "open_roles": ["place"],
            "party_totals": "kept",
            "window": {"kind": "range", "from": 2015, "to": 2022},
        },
    }
    monkeypatch.setattr(
        ops_proof,
        "read_stored_definitions",
        lambda tx, ids: (
            None,
            {name: SimpleNamespace(identity_bytes=json.dumps(definitions[name])) for name in ids},
        ),
    )
    source = SimpleNamespace(
        groupby_index=None,
        stored_frame=lambda version: frame_of_rows(
            columns, [("dcid:SV", "country/KEN", "2020", 1.0, "USD")]
        ),
    )
    prover = OpsProver(
        store=cast(Any, SimpleNamespace(transaction=nullcontext)),
        source=cast(Any, source),
        release="r",
        serving=cast(Any, None),
        rules=cast(Any, None),
    )
    monkeypatch.setattr(prover, "_head", lambda tx, name: SimpleNamespace(version_id=name))

    inputs = prover.inputs(_legacy_recipe())

    assert isinstance(inputs, Inputs)
    assert {name: root.year for name, root in inputs.roots.items()} == {A: 2022, B: None}
    # A derived build reads an input without group totals unless its definition opens a party
    # and keeps that party's totals.
    assert {name: root.without_party_totals for name, root in inputs.roots.items()} == {
        A: False,
        B: True,
    }


@pytest.mark.parametrize(
    ("asked", "totals"),
    [((True, True), "left_out"), ((True, False), "kept"), ((False, False), "kept")],
    ids=["every-root-without", "one-root-without", "no-root-without"],
)
def test_a_root_read_without_group_totals_is_mapped_to_the_dataset_that_leaves_them_out(
    monkeypatch, asked, totals
):
    flow = {
        "identity_version": 2,
        "open_roles": ["provider", "recipient"],
        "shape": {
            "measure": "amount",
            "population_type": "FinancialFlow",
            "stat_type": "measuredValue",
        },
        "window": {"kind": "all"},
    }
    ids = {}
    definitions = {}
    for state in ("kept", "left_out"):
        ids[state], canonical = prepare_definition({**flow, "party_totals": state}, rules=RULES)
        definitions[ids[state]] = SimpleNamespace(identity_bytes=canonical)
    assert ids["kept"] != ids["left_out"]
    recipe = {**_legacy_recipe(), "schema_version": RECIPE_FORM}
    [root, *_] = recipe["roots"]
    recipe["roots"] = [
        {**root, "options": {**root["options"], **({"without_party_totals": True} if cut else {})}}
        for cut in asked
    ]
    monkeypatch.setattr(ops_proof, "_mapped_dataset", lambda tx, old: ids["kept"])
    # The registry may hold no row yet for the dataset without the totals.
    monkeypatch.setattr(
        ops_proof,
        "read_stored_definitions",
        lambda tx, names: (None, dict.fromkeys(names, definitions[ids["kept"]])),
    )
    monkeypatch.setattr(
        ops_proof,
        "input_lines",
        lambda tx, definition, **_: dict.fromkeys(definition["inputs"], _BY_RECIPIENT),
    )
    monkeypatch.setattr(
        ops_proof.ops_proofs, "recipes_of", lambda tx, names: [SimpleNamespace(body=recipe)]
    )
    store = cast(Any, SimpleNamespace(transaction=nullcontext))
    rows = frame_of_rows(
        ("stat_var", "recipient", "time_period", "value", "unit"),
        [("dcid:SV", "country/KEN", "2020", 1.0, "USD")],
    )
    source = SimpleNamespace(groupby_index=None, stored_frame=lambda version: rows)
    prover = OpsProver(
        store=store,
        source=cast(Any, source),
        release="r",
        serving=cast(Any, None),
        rules=RULES,
    )
    monkeypatch.setattr(prover, "_head", lambda tx, name: SimpleNamespace(version_id=name))

    inputs = prover.inputs(recipe)

    assert isinstance(inputs, Inputs)
    [mapped] = inputs.roots.values()
    assert mapped.dataset_id == ids[totals]
    assert mapped.without_party_totals == (totals == "left_out")
    # An operator builds these before a run.
    read = ops_proof.parents(store, [_PAIR.spec_id], rules=RULES)
    assert read == {ids[totals]: json.loads(definitions[ids[totals]].identity_bytes)}

    def no_family(*_: object, **__: object) -> None:
        raise IdentityError("invalid_identity", "Choose a family")

    monkeypatch.setattr(ops_proof, "prepare_definition", no_family)
    if totals == "left_out":
        assert prover.inputs(recipe) == Unproven(HeldReason.DEFINITION_INVALID, at="roots.0")
        assert ops_proof.parents(store, [_PAIR.spec_id], rules=RULES) == {}


def test_check_2_gives_two_digests_when_the_rows_read_differ():
    recipe = _legacy_recipe()
    moved = {A2: _frame([*_ROWS["A"][:3], ("country/UGA", "2020", 2.0)]), B2: _frame(_ROWS["B"])}
    source = _Reread(frames={A2: _frame(_ROWS["A"]), B2: _frame(_ROWS["B"])}, moved=moved, moves=2)

    legacy, candidate = rows_digests(
        _PAIR, recipe, _proven_definition(), inputs=_INPUTS, source=_stored(source)
    )

    assert legacy != candidate


@pytest.mark.parametrize(
    ("columns", "agree"),
    [(["party_kind"], False), (["party_kind", "party_class", "party_whole"], True)],
    ids=["kinds-alone", "kinds-classes-and-wholes"],
)
def test_check_2_reads_the_columns_the_recipe_asked_for_and_no_other(columns, agree):
    # Official donors gave 30 and a private one 1. Version 1 leaves a total out beside a party
    # whose class it was not told, so the first recipe gave 1, and a derived build gives 31.
    flows = [("DACOfficialDonors", "2020", 30.0), ("ArcusFoundation", "2020", 1.0)]
    source = flow_source(("financingProvider",), flows, dataset_id=A2)
    by_provider = Lines(keys=frozenset({"provider"}), base=True)
    definition = _canonical(
        _definition(
            {
                "as": "step0",
                "op": "aggregate",
                "input": "in0",
                "by": ["period"],
                "operation": "sum",
            },
            inputs={"in0": A2},
        )
    )
    request = calculation_plan(
        definition,
        versions={"in0": InputVersion(dataset_id=A, version_id=_LEGACY_CV)},
        lines={"in0": by_provider},
    )
    root = cast(Any, SimpleNamespace(source="cv", rendering={}))
    frames = {A: source.asked_for(root, columns, without_party_totals=False)}
    computed = compute_plan(request, source=_Frames(frames))
    recipe = dict(recipe_body(computed.evaluation, computed.roots))
    for root in recipe["roots"]:
        root["options"] = {"columns": columns}

    legacy, candidate = rows_digests(
        _PAIR,
        recipe,
        definition,
        inputs=Inputs(
            roots={A: MappedRoot(dataset_id=A2, lines=by_provider, columns=("provider",))},
            heads={A2: _HEAD},
        ),
        source=source,
    )

    assert (legacy == candidate) is agree


class _TwoDonors(OwnInputs, FlowVersions):
    """Aid of two donors to two recipients, whose definition no run reads."""

    def _definition(self, dataset_id: str) -> Mapping[str, Any]:
        return {}


_FRA, _DEU, _KEN, _UGA = (f"country/{code}" for code in ("FRA", "DEU", "KEN", "UGA"))
_BY = ("financingProvider", "financingRecipient")
_PROVIDER, _RECIPIENT = _BY
_BETWEEN = [
    (_FRA, _KEN, "2019", 4.0),
    (_FRA, _KEN, "2020", 10.0),
    (_FRA, _UGA, "2019", 1.0),
    (_FRA, _UGA, "2020", 30.0),
    (_DEU, _KEN, "2019", 2.0),
    (_DEU, _KEN, "2020", 7.0),
    (_DEU, _UGA, "2019", 5.0),
    (_DEU, _UGA, "2020", 9.0),
    (_FRA, "DACAfrica", "2020", 99.0),
    (_DEU, "DACAfrica", "2020", 99.0),
]
_KEPT = ["party_kind", "party_class", "party_whole"]
_DONORS = ({_PROVIDER: _FRA}, {_PROVIDER: _DEU})
_LATEST = {"anchor": "latest", "offset": 0}


def _call(
    verb: str,
    *,
    data: Mapping[str, Any] | None = None,
    other: Mapping[str, Any] | None = None,
    **arguments: Any,
) -> dict[str, Any]:
    """A version 1 call of `verb` over `data`, the stored dataset where it is left out, and `other`."""
    inputs = {"data": data or {"spec_id": A, "content_version": _LEGACY_CV}}
    if other is not None:
        inputs["other"] = other
    return {"verb": verb, "arguments": arguments, "inputs": inputs}


_IN_KENYA = {"kind": "category_match", "column": _RECIPIENT, "values": [_KEN]}


def _ordered(column: str, op: str, value: object) -> dict[str, Any]:
    return {"kind": "ordered_threshold", "column": column, "op": op, "value": value}


_OF_FRANCE = _call(
    "filter", predicates=[{"kind": "category_match", "column": _PROVIDER, "values": [_FRA]}]
)
_EACH = _call("aggregate", group_by=[_RECIPIENT, "time_period"], aggregation="sum")
# What each recipient was given, in one line that names it.
_GIVEN = {
    recipient: _call(
        "filter",
        data=_EACH,
        predicates=[{"kind": "category_match", "column": _RECIPIENT, "values": [recipient]}],
    )
    for recipient in (_KEN, _UGA)
}


@pytest.mark.parametrize(
    ("verb", "arguments", "steps"),
    [
        ("aggregate", {"group_by": [_RECIPIENT], "aggregation": "sum", "unit": "USD"}, 1),
        (
            "filter",
            {
                "predicates": [
                    _IN_KENYA,
                    _ordered("time_period", "gte", "2020"),
                    _ordered("value", "gt", 8),
                ]
            },
            3,
        ),
        ("filter", {"predicates": [_IN_KENYA, _ordered("time_period", "eq", _LATEST)]}, 2),
        ("compare", {"on": [_RECIPIENT], "left_entity": _DONORS[0], "right_entity": _DONORS[1]}, 5),
        ("sum_of", {"on": [_RECIPIENT], "left_entity": _DONORS[0], "right_entity": _DONORS[1]}, 5),
        (
            "compare",
            {
                "left_entity": {**_DONORS[0], _RECIPIENT: _KEN},
                "right_entity": {**_DONORS[0], _RECIPIENT: _UGA},
            },
            6,
        ),
        ("share_of", {"numerator_by": [_RECIPIENT]}, 1),
        ("share_of", {"numerator_by": [_RECIPIENT], "numerator_entity": _DONORS[0]}, 2),
        ("share_of", {"numerator_by": [], "numerator_entity": _DONORS[0]}, 2),
        (
            "rank",
            {
                "data": _OF_FRANCE,
                "rank_by": [_RECIPIENT],
                "window_start": "2020",
                "window_end": "2020",
            },
            3,
        ),
        (
            "growth",
            {
                "data": _OF_FRANCE,
                "entity_by": [_RECIPIENT],
                "window_start": "2019",
                "window_end": "2020",
            },
            3,
        ),
        ("sum_of", {"data": _GIVEN[_KEN], "other": _GIVEN[_UGA]}, 6),
        (
            "join",
            {
                "data": _EACH,
                "other": _call("share_of", numerator_by=[_RECIPIENT]),
                "join_keys": [_RECIPIENT],
                "right_keys": {_RECIPIENT: _RECIPIENT},
            },
            3,
        ),
        ("rank", {"rank_by": [_RECIPIENT], "aggregation": "sum"}, 2),
        ("rank", {"rank_by": [_RECIPIENT], "aggregation": "max"}, 2),
        (
            "rank",
            {
                "rank_by": [_RECIPIENT],
                "aggregation": "mean",
                "window_start": _LATEST,
                "window_end": _LATEST,
            },
            2,
        ),
        ("rank", {"rank_by": [_RECIPIENT], "aggregation": "mean", "per_period": True}, 2),
        ("rank", {"rank_by": list(_BY), "aggregation": "sum"}, 1),
        ("rank", {"rank_by": [_RECIPIENT], "aggregation": "mean"}, 2),
        (
            "rank",
            {
                "rank_by": [_RECIPIENT],
                "aggregation": "mean",
                "window_start": {"anchor": "latest", "offset": -1},
                "window_end": _LATEST,
            },
            4,
        ),
        (
            "compare",
            {
                "data": _call("quotient_of", numerator_by=list(_BY)),
                "on": [_RECIPIENT],
                "left_entity": _DONORS[0],
                "right_entity": _DONORS[1],
            },
            6,
        ),
    ],
    ids=[
        "unit",
        "predicates",
        "predicates-latest",
        "compare-donors",
        "add-donors",
        "compare-two-series",
        "share-of-its-own-total",
        "share-of-one-donor",
        "one-donor-of-the-total",
        "rank-beside-one-donor",
        "growth-beside-one-donor",
        "add-two-recipients",
        "join-by-pairs-of-one-name",
        "rank-of-sums",
        "rank-of-highest",
        "rank-of-means-in-one-year",
        "rank-each-year",
        "rank-every-column",
        "rank-of-means-over-years",
        "rank-of-means-over-the-last-years",
        "compare-ratios",
    ],
)
def test_a_version_1_call_is_proven_as_the_steps_that_do_what_it_does(verb, arguments, steps):
    """`steps` is how many the definition has."""
    version: Any = SimpleNamespace(dataset_id=A2, inputs={})
    source = _TwoDonors(
        stored_inputs=no_store(versions={_HEAD: version}, definitions={A2: None}),
        reads={},
        enrichment=cast(Any, None),
        groupby_index=current_release().views.code_index,
    )
    _TwoDonors.roles, _TwoDonors.flows, _TwoDonors.dataset_id = _BY, _BETWEEN, A2
    asked = _call(verb, **arguments)
    root = cast(Any, SimpleNamespace(source="cv", rendering={}))
    frame = source.asked_for(root, _KEPT, without_party_totals=False)
    computed = compute_analysis(
        AnalysisRequest.model_validate({"tree": asked}), source=_Frames({A: frame})
    )
    recipe = json.loads(json.dumps(recipe_body(computed.evaluation, computed.roots)))
    for record in recipe["roots"]:
        record["options"] = {"columns": _KEPT}
    lines = Lines(keys=frozenset({"provider", "recipient"}), base=True)
    mapped = MappedRoot(dataset_id=A2, lines=lines, columns=_BY, frame_columns=tuple(frame.columns))

    proof = structural_proof(recipe, {A: mapped}, rules=RULES)

    assert isinstance(proof, Proven)
    assert len(proof.definition["steps"]) == steps
    legacy, candidate = rows_digests(
        _PAIR,
        recipe,
        proof.definition,
        inputs=Inputs(roots={A: mapped}, heads={A2: _HEAD}),
        source=source,
    )
    assert legacy == candidate


@pytest.mark.parametrize(
    ("operation", "agree"), [("mean", False), ("max", True)], ids=["average", "highest"]
)
def test_check_2_counts_a_year_without_aid_as_zero_where_the_build_does(operation, agree):
    """Angola has amounts in two of the five years its donor reported, which version 1 averaged."""
    source = aid_source(AID_ROWS, AID_REPORTED)
    step = {"as": "step0", "op": "aggregate", "input": "in0", "by": ["recipient"]}
    definition = _canonical(
        _definition({**step, "period": "all", "operation": operation}, inputs={"in0": A})
    )
    lines = Lines(keys=frozenset({"provider", "recipient"}), base=True)
    request = calculation_plan(
        definition,
        versions={"in0": InputVersion(dataset_id=A, version_id=_LEGACY_CV)},
        lines={"in0": lines},
    )
    columns = ["party_class", "party_kind", "party_whole"]
    root = cast(Any, SimpleNamespace(source="cv", rendering={}))
    frames = {A: source.asked_for(root, columns, without_party_totals=False)}
    computed = compute_plan(request, source=_Frames(frames))
    recipe = dict(recipe_body(computed.evaluation, computed.roots))
    for record in recipe["roots"]:
        record["options"] = {"columns": columns}
    mapped = MappedRoot(dataset_id=A, lines=lines, columns=("provider", "recipient"))

    legacy, candidate = rows_digests(
        _PAIR,
        recipe,
        definition,
        inputs=Inputs(roots={A: mapped}, heads={A: _HEAD}),
        source=source,
    )

    assert (legacy == candidate) is agree


@pytest.mark.parametrize("unread", [0, 1, 9], ids=["read", "once-unread", "types-unread"])
def test_a_recipe_that_keeps_a_level_of_place_is_proven_where_the_types_are_read(
    monkeypatch, unread
):
    flows = [("country/KEN", "2020", 30.0), ("africa", "2020", 50.0)]
    source = flow_source(("financingRecipient",), flows, dataset_id=A2)
    types = {"country/KEN": "Country", "africa": "UNGeoRegion"}
    monkeypatch.setattr(
        step_columns,
        "read_entity_fields",
        lambda enrichment, refs, *, deadline: {ref: {"type": types[ref]} for ref in refs},
    )
    where = {"column": "recipient", "place_level": "Country"}
    definition = _canonical(
        _definition(
            {"as": "step0", "op": "filter", "input": "in0", "where": where},
            # The latest year is counted over the places at that level.
            {"as": "step1", "op": "rank", "input": "step0", "by": "value"},
        )
    )
    request = calculation_plan(
        definition,
        versions={"in0": InputVersion(dataset_id=A, version_id=_LEGACY_CV)},
        lines={"in0": _BY_RECIPIENT},
    )
    root = cast(Any, SimpleNamespace(source="cv", rendering={}))
    columns = ["financingRecipient_type", "party_class", "party_kind", "party_whole"]
    frames = {A: source.asked_for(root, columns, without_party_totals=False)}
    computed = compute_plan(request, source=_Frames(frames))
    assert [row["value"] for row in computed.evaluation.frame.table.to_pylist()] == [30.0]
    body = {**recipe_body(computed.evaluation, computed.roots), "schema_version": RECIPE_FORM}
    for record in body["roots"]:
        record["options"] = {**record["options"], "columns": columns}
    recipe = StoredRecipe(
        subject_id=_PAIR.spec_id,
        content_version=_PAIR.content_version,
        normal_form_hash=normal_form_hash(normal_form(body["tree"], body["roots"])),
        body=body,
    )

    stored = {"open_roles": ["recipient"], "party_totals": "kept", "window": {"kind": "all"}}
    source.stored_inputs.definitions[A2] = stored
    monkeypatch.setattr(ops_proof, "_mapped_dataset", lambda tx, old: A2)
    monkeypatch.setattr(ops_proof, "input_lines", lambda tx, definition, **_: {A2: _BY_RECIPIENT})
    monkeypatch.setattr(
        ops_proof,
        "read_stored_definitions",
        lambda tx, ids: (None, {A2: SimpleNamespace(identity_bytes=json.dumps(stored))}),
    )
    prover = OpsProver(
        store=cast(Any, SimpleNamespace(transaction=nullcontext)),
        source=source,
        release="r",
        serving=cast(Any, None),
        rules=RULES,
    )
    monkeypatch.setattr(prover, "_head", lambda tx, name: SimpleNamespace(version_id=_HEAD))
    monkeypatch.setattr(prover, "_stored", lambda proof, structure, *, at: proof)
    if unread:
        reads = step_columns.read_entity_fields
        failures = iter(range(unread))

        def failing(enrichment, refs, *, deadline):
            if next(failures, None) is not None:
                raise GraphReadError("the graph answered 503")
            return reads(enrichment, refs, deadline=deadline)

        monkeypatch.setattr(step_columns, "read_entity_fields", failing)
    monkeypatch.setattr(ops_proof.ops_proofs, "recipes_of", lambda tx, ids: [recipe])

    [outcome] = prover.prove([recipe.subject_id])

    if unread > 1:
        assert outcome.unproven is not None
        assert outcome.unproven.reason == ProofReason.INPUT_UNREADABLE
    else:
        assert outcome.dataset_id is not None and outcome.unproven is None


def _governed(tree: dict) -> list[object]:
    """Every literal period a rolling reference governs in `tree`, `None` for one left out."""
    return [
        holder.get(key)
        for node in derived_nodes(tree)
        for holder, key, _ in rolling_places(node["op_spec"]["parameters"])
    ]


def test_a_live_recipe_names_each_mapped_dataset_at_its_head_and_leaves_rolling_periods_to_fill():
    recipe = _legacy_recipe()
    recipe["roots"][0]["artifact_digest"] = "sha256:" + "0" * 64
    assert _governed(recipe["tree"]) == ["2020", "2019"]

    live = live_recipe(recipe, _INPUTS)

    assert sorted(tuple(root["dataset"].values()) for root in live["roots"]) == [
        (A2, _HEAD),
        (B2, _HEAD),
    ]
    assert all("frame" not in root and "artifact_digest" not in root for root in live["roots"])
    assert A not in str(live["tree"]) and B not in str(live["tree"])
    assert _governed(live["tree"]) == [None, None]
    assert _governed(recipe["tree"]) == ["2020", "2019"]


def _refused(kind: type[Exception]) -> Exception:
    """An instance of `kind` without its constructor's arguments, which the prover only
    classifies."""
    return kind.__new__(kind)


@pytest.mark.parametrize(
    ("refusal", "reason"),
    [
        (AnalysisRefused, ProofReason.RUN_REFUSED),
        (RootRenderingUnreadable, ProofReason.ROOT_RENDERING_UNREADABLE),
        (RootRecipeMissing, ProofReason.ROOT_RECIPE_MISSING),
        (RecipeNotMigrated, ProofReason.RECIPE_NOT_MIGRATED),
        (RecipeFrozen, ProofReason.RECIPE_FROZEN),
        (DefinitionNotBuildable, ProofReason.DEFINITION_NOT_BUILDABLE),
        (RollupNotSummableError, ProofReason.RESHAPE_REFUSED),
        (ColumnUnknownError, ProofReason.RESHAPE_REFUSED),
        (QueryOptionsInvalid, ProofReason.RESHAPE_REFUSED),
        (CapabilityUnavailable, ProofReason.RESHAPE_REFUSED),
        (AnalysisTooLarge, ProofReason.OVER_CEILING),
        (OverCeilingError, ProofReason.OVER_CEILING),
        (GraphReadError, ProofReason.INPUT_UNREADABLE),
    ],
)
def test_a_recipe_the_runner_or_the_grouping_refuses_is_unproven_with_its_reason(
    refusal: type[Exception], reason: ProofReason
):
    def refusing(request, source):
        raise _refused(refusal)

    prover = OpsProver(
        store=cast(Any, None),
        source=cast(Any, SimpleNamespace(reading=lambda definition, *, lines: None)),
        release="rel",
        serving=cast(Any, None),
        rules=cast(Any, None),
        compute=refusing,
    )
    recipe = StoredRecipe(
        subject_id=_PAIR.spec_id,
        content_version=_PAIR.content_version,
        normal_form_hash="rnf_" + "1" * 32,
        body=_legacy_recipe(),
    )

    proof = prover._rows_proof(recipe, Proven(definition=_proven_definition()), _INPUTS, at="x")

    assert proof == Unproven(reason, at="x")


def test_any_other_failure_of_check_2_propagates():
    def failing(request, source):
        raise RuntimeError("storage answered 503")

    prover = OpsProver(
        store=cast(Any, None),
        source=cast(Any, SimpleNamespace(reading=lambda definition, *, lines: None)),
        release="rel",
        serving=cast(Any, None),
        rules=cast(Any, None),
        compute=failing,
    )
    recipe = StoredRecipe(
        subject_id=_PAIR.spec_id,
        content_version=_PAIR.content_version,
        normal_form_hash="rnf_" + "1" * 32,
        body=_legacy_recipe(),
    )

    with pytest.raises(RuntimeError):
        prover._rows_proof(recipe, Proven(definition=_proven_definition()), _INPUTS, at="x")


_OTHER_CV = "cv_" + "9" * 32


def _sibling(change) -> StoredRecipe:
    """A stored recipe of `_PAIR`, its body `_legacy_recipe()` in the canonical form, changed
    by `change`, and its row's `normal_form_hash` that of the changed body."""
    body: dict[str, Any] = {**_legacy_recipe(), "schema_version": RECIPE_FORM}
    change(body)
    return StoredRecipe(
        subject_id=_PAIR.spec_id,
        content_version=_PAIR.content_version,
        normal_form_hash=normal_form_hash(normal_form(body["tree"], body["roots"])),
        body=body,
    )


def _index_of(body: dict, spec_id: str) -> int:
    [index] = [i for i, root in enumerate(body["roots"]) if root["dataset"]["spec_id"] == spec_id]
    return index


def _two_versions(body: dict) -> None:
    """Point the root of `B` at another version of `A`, the dataset the other root reads."""
    body["roots"][_index_of(body, B)]["dataset"] = {"spec_id": A, "content_version": _OTHER_CV}


def _anchored_at(content_version: str):
    """Name an anchor root on the top node: `A`, the dataset the tree reads, at
    `content_version`, a root record the tree does not reach."""

    def change(body: dict) -> None:
        record = json.loads(json.dumps(body["roots"][_index_of(body, A)]))
        record["dataset"]["content_version"] = content_version
        body["roots"].append(record)
        body["tree"]["anchor_roots"] = [{"root": len(body["roots"]) - 1}]

    return change


def _unparsed_rolling_entry() -> StoredRecipe:
    """A recipe whose top rank's overlay has a window entry anchored where no rolling reference
    may be, which no normal form is computed for, so its row keeps the hash it was stored
    under."""
    recipe = _sibling(lambda body: None)
    body = json.loads(json.dumps(recipe.body))
    rolling = body["tree"]["op_spec"]["parameters"]["rolling"]
    rolling["window_end"] = {"anchor": "earliest", "offset": 0, "rule": "half1"}
    return replace(recipe, body=body)


def _rehashed() -> StoredRecipe:
    """A recipe whose row names another normal form than its body's, as a body rewritten
    without its column would."""
    return replace(_sibling(lambda body: None), normal_form_hash="rnf_" + "2" * 32)


@pytest.mark.parametrize(
    ("recipe", "reason"),
    [
        (
            lambda: _sibling(lambda body: body.update({FROZEN_MARK: "never replays"})),
            ProofReason.NOT_REPLAYABLE,
        ),
        (lambda: _sibling(_two_versions), HeldReason.SEVERAL_VERSIONS),
        (lambda: _sibling(_anchored_at(_OTHER_CV)), HeldReason.SEVERAL_VERSIONS),
        (_rehashed, ProofReason.NORMAL_FORM_MISMATCH),
        (_unparsed_rolling_entry, ProofReason.NOT_REPLAYABLE),
    ],
    ids=[
        "frozen",
        "two-versions",
        "anchor-at-another-version",
        "normal-form-mismatch",
        "unparsed-rolling-entry",
    ],
)
def test_a_recipe_its_normal_form_does_not_describe_is_ineligible(recipe, reason):
    assert ineligible(_sibling(lambda body: None)) is None

    outcome = ineligible(recipe())

    assert isinstance(outcome, Unproven)
    assert outcome.reason == reason


def _versioned(body: dict) -> None:
    for record in body["roots"]:
        record["dataset"]["content_version"] = _OTHER_CV


def _earlier_periods(body: dict) -> None:
    """Fill each governed literal from 2015 as its latest period, as a run in 2015 did."""
    for node in derived_nodes(body["tree"]):
        for holder, key, reference in rolling_places(node["op_spec"]["parameters"]):
            holder[key] = str(2015 + reference.offset)


def _framed(body: dict) -> None:
    for record in body["roots"]:
        record["frame"] = {"spec_id": "spec_" + "7" * 32, "content_version": _OTHER_CV}


def _pinned(body: dict) -> None:
    body["roots"][0][PINNED_FILE] = "sha256:" + "7" * 64


def _left_out(body: dict) -> None:
    for node in derived_nodes(body["tree"]):
        for holder, key, _ in list(rolling_places(node["op_spec"]["parameters"])):
            holder.pop(key)


@pytest.mark.parametrize(
    ("first", "second", "held"),
    [
        (lambda body: None, _versioned, False),
        (_anchored_at(_LEGACY_CV), _anchored_at(_OTHER_CV), True),
        (lambda body: None, _earlier_periods, False),
        (lambda body: None, _left_out, False),
        (lambda body: None, _framed, False),
        (lambda body: None, _pinned, False),
    ],
    ids=[
        "root-version",
        "anchor-version",
        "rolling-literal",
        "rolling-literal-left-out",
        "frame-pair",
        "pinned-file",
    ],
)
def test_recipes_of_one_normal_form_share_one_live_recipe_or_are_held(first, second, held):
    """Two bodies that differ only in one thing the normal form drops either read alike live,
    byte for byte, or the second is ineligible, so a proof of one normal form over one set of
    inputs holds for every eligible recipe of it."""
    one, other = _sibling(first), _sibling(second)
    assert one.normal_form_hash == other.normal_form_hash
    assert ineligible(one) is None

    assert (ineligible(other) is not None) == held
    if not held:
        assert json.dumps(live_recipe(one.body, _INPUTS), sort_keys=True) == json.dumps(
            live_recipe(other.body, _INPUTS), sort_keys=True
        )
