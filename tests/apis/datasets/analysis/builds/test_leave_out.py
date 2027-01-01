"""A sum of a derived build that leaves members out: what each name covered is kept with the
version, a rebuild sums the same rows by it, and a new version reads it again."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

from dfo_analysis_engine.definition.lines import Lines
from dfo_analysis_engine.kernel.memberships import Checked
from dfo_analysis_engine.refusal import AnalysisRefused, Refusal, RefusalCode
from dfo_apis.datasets.analysis.builds.build import DerivedBuild
from dfo_apis.datasets.analysis.builds.calculation_facts import one_year_entries, one_year_facts
from dfo_apis.datasets.analysis.builds.inputs_again import read_inputs_again
from dfo_apis.datasets.analysis.builds.ops_decompile import MappedRoot
from dfo_apis.datasets.analysis.builds.ops_proof import Inputs, rows_digests
from dfo_apis.datasets.analysis.builds.plan import CalculationPlan, compute_plan
from dfo_apis.datasets.analysis.builds.resolved_periods import Recorded
from dfo_apis.datasets.analysis.builds.stored_inputs import InputUnreadable
from dfo_apis.datasets.analysis.builds.stored_versions import StoredVersions
from dfo_apis.datasets.analysis.builds.tree import InputVersion, calculation_plan
from dfo_apis.datasets.analysis.runner.computing import compute_analysis
from dfo_apis.datasets.analysis.runner.requests import SLOTS, DerivedRoot
from dfo_apis.datasets.execution.step_refusals import step_refusal_detail
from dfo_apis.datasets.execution.v2_jobs import step_refused_problem
from dfo_apis.stores.database.stored_facts import BuildFacts
from dfo_apis.stores.database.version_id import derived_version_id
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.materialise.frames.content_version import stream_frame_sha256
from tests.apis.datasets.analysis.builds._inputs import inputs_of
from tests.apis.datasets.analysis.builds.test_build import (
    _A,
    _PROVIDER,
    _Row,
    _sum,
    canonical_definition,
    flow_source,
)
from tests.apis.datasets.analysis.runner.test_analysis_leave_out import _index
from tests.apis.datasets.support.stand_ins import version_stand_in
from tests.apis.v2.support import facts_of

_TWO_BODIES = _index(bodies=("UKOfficeA", "UKOfficeB"))
_ONE_BODY = CodeIndex(
    stamp=_TWO_BODIES.stamp,
    declarations=tuple(_TWO_BODIES.declarations.values()),
    codes=_TWO_BODIES.codes,
    statvars=(),
    parties=tuple(
        replace(party, parent=None) if party.dcid == "UKOfficeB" else party
        for party in _TWO_BODIES.parties.values()
    ),
)
_UK_BODIES: list[_Row] = [
    ("country/GBR", "2023", 1.0),
    ("UKOfficeA", "2023", 2.0),
    ("UKOfficeB", "2023", 4.0),
    ("country/FRA", "2023", 8.0),
]
_B = InputVersion(dataset_id="spec_" + "b" * 32, version_id="cv_" + "b" * 32)
_LINES = {"a": Lines(keys=frozenset({"provider"}), base=True)}


def _without(*members: str) -> dict:
    return {**_sum(), "leave_out": [{"column": "provider", "values": list(members)}]}


def _run(
    flows: list[_Row],
    *steps: dict,
    index: CodeIndex = _TWO_BODIES,
    recorded: Recorded | None = None,
) -> tuple[Any, StoredVersions, dict[str, Any]]:
    """`steps` over `flows` as a derived build computes them, the source it read, and their
    definition."""
    definition = canonical_definition(
        {"identity_version": 2, "inputs": {"a": _A.dataset_id}, "steps": list(steps)}
    )
    held = replace(
        flow_source(_PROVIDER, flows),
        groupby_index=index,
        recorded_left_out=(recorded or Recorded()).left_out,
    )
    source = held.reading(definition)
    computed = compute_plan(
        calculation_plan(definition, versions={"a": _A}, lines=_LINES),
        source=source,
        memberships=source.memberships,
    )
    return computed.evaluation, source, definition


def _values(evaluation: Any) -> dict[str, float]:
    table = evaluation.frame.table
    return dict(
        zip(table.column("time_period").to_pylist(), table.column("value").to_pylist(), strict=True)
    )


def _version_id(evaluation: Any, source: StoredVersions) -> str:
    return derived_version_id(
        dataset_id="spec_" + "f" * 32,
        rows_sha256=stream_frame_sha256(iter((evaluation.frame,))),
        inputs={"a": _A.version_id},
        resolved_periods=None,
        left_out=[each.document for each in source.left_out],
    )


def _stored(evaluation: Any, source: StoredVersions) -> Recorded:
    """What a rebuild reads of the version, from its facts as a row holds them."""
    row = SimpleNamespace(
        version_id=_version_id(evaluation, source),
        facts=facts_of(build=BuildFacts(left_out=source.left_out)),
        resolved_periods=None,
    )
    return Recorded.of(cast(Any, row))


def _computed_again(
    evaluation: Any, source: StoredVersions, definition: dict[str, Any]
) -> dict[str, float]:
    """The values of the version of `definition` as a build that reads it as an input computes it
    again, once `_ONE_BODY` is the index."""
    calculated = InputVersion(
        dataset_id="spec_" + "f" * 32, version_id=_version_id(evaluation, source)
    )
    reading: Any = replace(flow_source(_PROVIDER, _UK_BODIES), groupby_index=_ONE_BODY)
    row = version_stand_in(
        dataset_id=calculated.dataset_id,
        version_id=calculated.version_id,
        inputs={"a": _A.version_id},
        facts=facts_of(build=BuildFacts(left_out=source.left_out)),
        resolved_periods=None,
        manifest=None,
    )
    base = reading.version
    reading.version = lambda each: row if each == calculated.version_id else base(each)
    reading.calculation = lambda _: (definition, _LINES)
    reading.stored_inputs = inputs_of(reading)
    read_inputs_again(reading, {"inputs": {}, "steps": [_sum()]}, {"c": calculated})
    return _values(reading.shared.computed_again[calculated.version_id])


def test_a_rebuild_reads_the_stored_coverage_and_a_new_version_reads_the_index():
    built, read, definition = _run(_UK_BODIES, _without("country/GBR"))
    recorded = _stored(built, read)

    again, reread, _ = _run(_UK_BODIES, _without("country/GBR"), index=_ONE_BODY, recorded=recorded)
    later, newly, _ = _run(_UK_BODIES, _without("country/GBR"), index=_ONE_BODY)

    assert _values(built) == _values(again) == {"2023": 8.0}
    assert reread.left_out == read.left_out
    assert _version_id(again, reread) == recorded.version_id
    assert _values(later) == {"2023": 12.0}
    assert _version_id(later, newly) != recorded.version_id
    # A calculation over the version computes it again by the coverage it stored.
    assert _computed_again(built, read, definition) == {"2023": 8.0}


def test_a_changed_coverage_gives_another_version_of_the_same_rows():
    rows = [row for row in _UK_BODIES if row[0] != "UKOfficeB"]
    built, read, _ = _run(rows, _without("country/GBR"))
    later, newly, _ = _run(rows, _without("country/GBR"), index=_ONE_BODY)

    assert _values(built) == _values(later)
    assert _version_id(built, read) != _version_id(later, newly)


def test_a_rebuild_of_a_version_that_recorded_no_coverage_is_unreadable():
    with pytest.raises(InputUnreadable, match="country/GBR"):
        _run(_UK_BODIES, _without("country/GBR"), recorded=Recorded(left_out=()))


def test_a_group_listed_in_one_step_and_summed_in_another_is_rebuilt_in_both():
    """The list has the group's own total go with it. The total adds it up nowhere, since it stands
    beside its members, so the two sums record what the one name covers apart."""
    dac = "groups/OECD.DAC"
    flows: list[_Row] = [
        ("country/DEU", "2023", 6.0),
        ("country/FRA", "2023", 4.0),
        ("DACCountriesTotal", "2023", 10.0),
        ("country/CHN", "2023", 1.0),
        ("country/IND", "2023", 3.0),
    ]
    each = {**_sum("provider", name="each"), "leave_out": _without(dac)["leave_out"]}
    part = {"as": "part", "op": "share", "input": "each", "of": "t", "by": "provider"}
    part["match"] = "pooled"
    built, read, _ = _run(flows, _without(dac), each, part)
    recorded = _stored(built, read)

    again, reread, _ = _run(flows, _without(dac), each, part, index=_ONE_BODY, recorded=recorded)

    for evaluation in (built, again):
        rows = evaluation.frame.table.to_pylist()
        assert {row["financingProvider"]: row["value"] for row in rows} == {
            "country/CHN": 25.0,
            "country/IND": 75.0,
        }
    assert [("DACCountriesTotal" in one.refs, one.listed) for one in read.left_out] == [
        (False, False),
        (True, True),
    ]
    assert _version_id(again, reread) == recorded.version_id


def test_the_steps_after_a_sum_and_the_sum_read_twice_record_it_once():
    kept = {
        "as": "k",
        "op": "filter",
        "input": "t",
        "where": {"column": "value", "comparison": ">", "value": 0},
    }
    _, read, _ = _run(_UK_BODIES, _without("country/GBR"), kept)

    [one] = read.left_out
    assert (one.versions, one.column, one.member) == (
        (_A.version_id,),
        "origin",
        "country/GBR",
    )
    assert {"UKOfficeA", "UKOfficeB"} <= {*one.refs}


_TOTAL_ALONE_IN_2025: list[_Row] = [
    ("country/DEU", "2024", 6.0),
    ("country/FRA", "2024", 4.0),
    ("DACCountriesTotal", "2024", 10.0),
    ("DACCountriesTotal", "2025", 12.0),
]


def test_a_member_inside_a_total_of_another_year_is_not_left_out():
    """The members stand for the total in 2024, and it stays in 2025, where it includes Germany."""
    whole, _, _ = _run(_TOTAL_ALONE_IN_2025, _sum())
    assert _values(whole) == {"2024": 10.0, "2025": 12.0}

    with pytest.raises(AnalysisRefused) as refused:
        _run(_TOTAL_ALONE_IN_2025, _without("country/DEU"))

    assert refused.value.code is RefusalCode.LEFT_OUT_MEMBER_HELD
    assert refused.value.refusal.fix["held_by"] == ["DACCountriesTotal"]
    detail = step_refusal_detail(
        refused.value,
        {"steps": [_without("country/DEU")]},
        lines=_LINES,
        labels=lambda refs: {"country/DEU": "Germany"},
    )
    assert "Germany (country/DEU)" in detail
    assert "DACCountriesTotal" in detail
    evaluation, _, _ = _run(_TOTAL_ALONE_IN_2025[:3], _without("country/DEU"))
    assert _values(evaluation) == {"2024": 4.0}


@pytest.mark.parametrize(
    ("members", "code", "named", "at"),
    [
        (
            ["country/JPN"],
            RefusalCode.LEFT_OUT_MEMBER_ABSENT,
            "out Japan (country/JPN), which",
            "/0/values/0",
        ),
        (
            ["said by a caller"],
            RefusalCode.LEFT_OUT_MEMBER_ABSENT,
            "out a member with no name (provider 1 in the stored leave_out), which",
            "/0/values/0",
        ),
        (
            ["country/JPN", "country/USA"],
            RefusalCode.LEFT_OUT_MEMBER_ABSENT,
            "out Japan (country/JPN) and a member with no name (provider 2 in the stored leave_out), "
            "none of which",
            "",
        ),
        (
            ["country/DEU", "SomewhereUnlisted"],
            RefusalCode.LEFT_OUT_GROUP_WITHOUT_MEMBERS,
            "out a member with no name (provider 2 in the stored leave_out), and a member with no "
            "name (provider 2 in the stored leave_out) is a group",
            "/0/values/1",
        ),
        (["country/DEU", "country/FRA"], RefusalCode.STAT_VAR_UNRESOLVED, "", None),
    ],
    ids=[
        "no-row",
        "no-row-and-no-name",
        "two-with-no-row",
        "no-row-and-not-listed",
        "every-member",
    ],
)
def test_a_refused_sum_is_a_problem_of_the_step(members, code, named, at):
    step = _without(*members)
    with pytest.raises(AnalysisRefused) as refused:
        _run(_TOTAL_ALONE_IN_2025[:2], step)

    problem = step_refused_problem(
        refused.value,
        definition={"steps": [step]},
        lines=_LINES,
        labels=lambda refs: {"country/JPN": "Japan"},
    )

    assert (problem["code"], problem["cause"]) == ("derive_step_invalid", code.value)
    assert "leave_out" in str(problem["detail"])
    assert named in str(problem["detail"])
    assert problem.get("pointer") == (None if at is None else f"/derive/steps/0/leave_out{at}")
    assert "caller" not in str(problem["detail"]) and "Somewhere" not in str(problem["detail"])


@pytest.mark.parametrize(
    ("reads", "leaves_out", "pointer"),
    [
        ("abc", [True, False, False], "/derive/steps/0/leave_out/1/values/2"),
        ("abc", [True, True, False], "/derive/steps/1/leave_out/1/values/2"),
        ("abc", [False, False, True], None),
        ("aac", [True, False, False], None),
    ],
    ids=["an-earlier-step", "the-last-before-it", "an-input", "a-step-it-does-not-read"],
)
def test_a_member_that_an_earlier_step_left_out_has_its_place_there(reads, leaves_out, pointer):
    """The same party is a recipient that the steps leave out too."""
    values = ["country/AAA", "country/BBB", "said by a caller"]
    entries = [
        {"column": "recipient", "values": values[2:]},
        {"column": "provider", "values": values},
    ]
    steps = [
        {"as": name, "op": "aggregate", "input": read, **({"leave_out": entries} if out else {})}
        for name, read, out in zip("bcd", reads, leaves_out, strict=True)
    ]
    refusal = Refusal.left_out_member_held(
        column="financingProvider",
        member="said by a caller",
        held_by=["DACCountriesTotal"],
        earlier=True,
    )

    # The step `c` is refused, which `d` reads.
    problem = step_refused_problem(
        AnalysisRefused(refusal, verb="aggregate", path=(SLOTS["aggregate"][0],)),
        definition={"steps": steps},
        lines=_LINES,
        labels=lambda _: {},
    )

    assert problem.get("pointer") == pointer
    assert ("(provider 3 in" in str(problem["detail"])) == (pointer is not None)
    assert "caller" not in str(problem["detail"])


def test_a_sum_without_a_name_that_has_no_row_is_rebuilt_as_it_was():
    """Japan has no row beside Germany, so it takes nothing out. A total that stays may include it,
    in another year too."""
    flows = _TOTAL_ALONE_IN_2025[:2]
    step = _without("country/DEU", "country/JPN")
    built, read, _ = _run(flows, step)
    recorded = _stored(built, read)

    again, reread, _ = _run(flows, step, index=_ONE_BODY, recorded=recorded)

    assert _values(built) == _values(again) == {"2024": 4.0}
    assert _version_id(again, reread) == recorded.version_id
    for evaluation in (built, again):
        [evaluated] = evaluation.steps
        members = evaluated.leaving_out.members
        assert [one.member for one in members if not one.refs] == ["country/JPN"]

    held = [("country/CHN", "2024", 1.0), ("DACCountriesTotal", "2025", 12.0), *flows[1:2]]
    with pytest.raises(AnalysisRefused) as refused:
        _run(held, _without("country/CHN", "country/JPN"))
    assert refused.value.code is RefusalCode.LEFT_OUT_MEMBER_HELD
    assert refused.value.refusal.fix["member"] == "country/JPN"


def test_a_change_states_the_members_of_one_year_by_the_step_of_the_totals():
    flows: list[_Row] = [
        ("country/DEU", "2023", 6.0),
        ("country/FRA", "2023", 4.0),
        ("country/GBR", "2023", 1.0),
        ("country/FRA", "2024", 5.0),
        ("country/JPN", "2024", 2.0),
    ]
    change = {"as": "g", "op": "growth", "input": "t", "period": {"from": 2023, "to": 2024}}
    evaluation, _, definition = _run(flows, _without("country/GBR"), change)

    versions = {"a": _A, "b": _B}
    entries = one_year_entries(evaluation, definition, versions=versions) or []
    [entry] = one_year_facts(entries, versions=versions)

    # A route states `end_is_latest` by the release it serves (`dfo_apis.v2.latest_ends`).
    assert not {"frame", "roots", "end_is_latest"} & entry.keys()
    assert (entry["inputs"], entry["groups_compared"]) == (["a"], 1)
    assert (entry["step"], entry["role"]) == ("t", "financingProvider")
    [group] = cast(Any, entry["groups"])
    assert (group["value_start"], group["value_end"]) == (10.0, 7.0)
    assert [each["member"] for each in group["start_only"]["largest"]] == ["country/DEU"]
    assert [each["member"] for each in group["end_only"]["largest"]] == ["country/JPN"]

    plain, _, definition = _run(flows, _without("country/GBR"))
    assert one_year_entries(plain, definition, versions={"a": _A}) is None


def _over_version(
    flows: list[_Row], listed: dict, *steps: dict, changed: bool = False, strict: bool = False
) -> Any:
    """The evaluation of `steps` over the version that `listed` gives of `flows`, as a derived build
    reads it, or, `strict`, as a replay that proves stored rows does. `changed` has other rules make
    the version, so that it cannot be computed again."""
    built, read, below = _run(flows, listed)
    calculated = InputVersion(dataset_id="spec_" + "f" * 32, version_id=_version_id(built, read))
    build = BuildFacts(left_out=read.left_out)
    held: Any = flow_source(_PROVIDER, flows)
    row = version_stand_in(
        dataset_id=calculated.dataset_id,
        version_id=calculated.version_id,
        inputs={"a": _A.version_id},
        facts=facts_of(build=build, rules=build.rules - changed),
        resolved_periods=None,
        manifest=None,
    )

    class Listed(type(held)):
        """The source with the version of the list, which each copy of it holds too."""

        def version(self, version_id: str) -> Any:
            return row if version_id == calculated.version_id else super().version(version_id)

        def stored_frame(self, version: Any) -> Any:
            return built.frame if version is row else super().stored_frame(version)

        def calculation(self, version: Any) -> Any:
            return below, _LINES

    held.__class__ = Listed
    held.stored_inputs = inputs_of(held)
    held.stored_inputs.definitions[calculated.dataset_id] = below
    held.stored_inputs.definitions[_A.dataset_id] = {"stat_vars": []}
    held.groupby_index = _TWO_BODIES
    definition = canonical_definition(
        {
            "identity_version": 2,
            "inputs": {"a": calculated.dataset_id},
            "steps": [*steps],
        }
    )
    reading = held.reading(definition)
    if strict:
        reading = replace(reading, strict_replay=True, recorded_left_out=())
    versions = {"a": calculated}
    read_inputs_again(reading, definition, versions)
    return compute_plan(
        calculation_plan(
            definition, versions=versions, lines={"a": Lines(keys=frozenset({"provider"}))}
        ),
        source=reading,
        memberships=reading.memberships,
    ).evaluation


def test_a_strict_replay_of_a_filter_does_not_compute_its_list_again():
    listed = {**_without("country/DEU"), "by": ["period", "provider"]}
    where = {"column": "provider", "in": ["country/FRA"]}
    france = {"as": "f", "op": "filter", "input": "a", "where": where}

    replayed = _over_version(_TOTAL_ALONE_IN_2025, listed, france, changed=True, strict=True)

    assert _values(replayed) == {"2024": 4.0}


@pytest.mark.parametrize("changed", [False, True], ids=["computed-again", "by-what-it-recorded"])
def test_a_sum_over_a_stored_list_is_judged_by_who_the_list_leaves_out(changed):
    """The total of 2025 includes Germany, which the rows of the list do not say went."""
    listed = {**_without("country/DEU"), "by": ["period", "provider"]}

    with pytest.raises(AnalysisRefused) as refused:
        _over_version(_TOTAL_ALONE_IN_2025, listed, _sum(), changed=changed)

    assert refused.value.code is RefusalCode.LEFT_OUT_MEMBER_HELD
    assert refused.value.refusal.fix["member"] == "country/DEU"
    kept = _over_version(_TOTAL_ALONE_IN_2025, listed, _sum("provider"), changed=changed)
    assert kept.frame.table.num_rows == 3
    apart = [row for row in _TOTAL_ALONE_IN_2025 if row[0] != "DACCountriesTotal"]
    summed = _over_version(apart, listed, _sum(), changed=changed)
    assert _values(summed) == {"2024": 4.0}
    [(before, _)] = summed.steps[-1].left_out_before
    assert [one.member for one in before.members] == ["country/DEU"]


_DAC_AND_ITS_TOTAL: list[_Row] = [
    ("country/DEU", "2023", 6.0),
    ("DACCountriesTotal", "2023", 6.0),
    ("country/CHN", "2023", 8.0),
]


@pytest.mark.parametrize(
    ("flows", "by", "left_out"),
    [(_UK_BODIES, [], "country/GBR"), (_DAC_AND_ITS_TOTAL, ["provider"], "groups/OECD.DAC")],
    ids=["a-total", "a-list-without-a-group-and-its-total"],
)
def test_a_proof_sums_the_legacy_tree_by_what_each_name_covers_today(flows, by, left_out):
    """The recipe was stored when one body of the United Kingdom was not known."""
    step = {**_without(left_out), "by": [*by, "period"]}
    evaluation, source, definition = _run(flows, step, index=_ONE_BODY)
    dataset = {"spec_id": _A.dataset_id, "content_version": "cv_" + "0" * 32}
    options = {"columns": ["party_kind", "party_class", "party_whole"]}
    root = {"schema_version": 1, "frame": dataset, "dataset": dataset, "options": options}
    body = {"schema_version": 2, "tree": evaluation.tree, "roots": [root]}
    mapped = MappedRoot(dataset_id=_A.dataset_id, lines=_LINES["a"], columns=("provider",))
    compared: list[Any] = []

    def compute(asked: Any, read: Any) -> str:
        computed = (
            compute_plan(asked, source=read, memberships=read.memberships)
            if isinstance(asked, CalculationPlan)
            else compute_analysis(asked, source=read, latest=True)
        )
        compared.append(computed.evaluation)
        return stream_frame_sha256(iter((compared[-1].frame,)))

    legacy, candidate = rows_digests(
        DerivedRoot(spec_id="ops_" + "1" * 32, content_version="ocv_" + "1" * 32),
        body,
        definition,
        inputs=Inputs(roots={_A.dataset_id: mapped}, heads={_A.dataset_id: _A.version_id}),
        source=replace(source, groupby_index=_TWO_BODIES),
        compute=compute,
    )

    assert [_values(each) for each in compared] == [{"2023": 8.0}] * 2
    assert legacy == candidate


@pytest.mark.parametrize(
    ("column", "by", "ends"),
    [("place", [], True), ("provider", [], False), ("place", ["place"], False)],
    ids=["places-added-up", "providers", "places-listed"],
)
def test_a_sum_without_places_ends_for_a_retry_where_the_regions_were_not_read(column, by, ends):
    """Another pair is a certain double count, which without a `leave_out` needs no other read."""
    step = {**_sum(*by), "leave_out": [{"column": column, "values": ["country/KEN"]}]}
    unread = GraphReadError("the graph did not answer")
    build: Any = SimpleNamespace(
        definition={"steps": [step]},
        source=SimpleNamespace(overlap_reads=SimpleNamespace(unread=unread)),
    )
    certain: Any = SimpleNamespace(
        counted_twice=Checked(found=SimpleNamespace(doubt=False, certain=True))
    )

    with pytest.raises(GraphReadError) if ends else nullcontext():
        DerivedBuild._raise_unread(build, certain)
