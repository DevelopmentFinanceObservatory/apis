"""A sum that leaves members out (`leave_out`) through the analysis runner: what each name
covers in the frames read, the refusals, the stored method text, and the stored recipe computed
again."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from dfo_frame_grammar import Frame

from dfo_analysis_engine.refusal import AnalysisRefused
from dfo_apis.datasets.analysis.runner.answers import run_analysis
from dfo_apis.datasets.analysis.runner.computing import plan_roots
from dfo_apis.datasets.analysis.runner.requests import AnalysisBounds, AnalysisRequest
from dfo_apis.datasets.analysis.runner.verification import verify_analysis
from dfo_data_tools.description.text.steps_text import describe_steps, name_computed
from dfo_data_tools.description.words.vocabulary import build_vocabulary
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import MeasureIndex, PartyClass, PartyRow
from dfo_data_tools.materialise.frames.frame_build import build_frame
from tests.apis.datasets._analysis_doubles import AID, AID_V1, AID_V2, Stores, dataset, source, step
from tests.apis.datasets._description_doubles import read_record
from tests.data_tools.indexes.code_index.support import INDEX_FIXTURE, load_index

_IATI = "dataset/InternationalAidTransparencyInitiative"
_CRS = "provenance/OECDCreditorReportingSystem"
_DAC2A = "provenance/OECDDAC2A"
_DAC1 = "provenance/OECDDAC1"
_AGENCY = "financingExtender"
_DONOR = "financingProvider"
_SECTOR = "stat_var_crsPurpose"
_AID_TYPE = "stat_var_dac1AidType"
_LABELS = {
    AID: "Net ODA",
    "country/GBR": "United Kingdom",
    "GroupOfSeven": "Group of Seven",
    "DACAfrica": "Africa",
}


def _index(*, bodies: tuple[str, ...], **classes: PartyClass) -> CodeIndex:
    """The recorded index, with `bodies` below the United Kingdom that publish on IATI, and each
    country of `classes`, by its code, in the class given."""
    held = load_index(INDEX_FIXTURE)
    parties = {
        **held.parties,
        **{
            (dcid := f"country/{code}"): replace(held.parties[dcid], party_class=of_class)
            for code, of_class in classes.items()
        },
    }
    below = tuple(
        PartyRow(
            dcid=dcid,
            kind="party",
            party_class="official",
            published=((_IATI, "origin"),),
            parent="country/GBR",
        )
        for dcid in bodies
    )
    return CodeIndex(
        stamp=held.stamp,
        declarations=tuple(held.declarations.values()),
        codes=held.codes,
        statvars=(),
        parties=(*parties.values(), *below),
    )


_INDEX = _index(bodies=("UKOfficeA", "UKOfficeB"))


def _flows(role: str, *rows: tuple[str, str, float], residuals: tuple[str, ...] = ()) -> Frame:
    """A frame of `(party, year, value)` rows with each party's kind, class and whole cell."""

    def cells(party: str) -> dict[str, str]:
        row = _INDEX.parties.get(party)
        return {
            f"{role}_party_kind": "party" if row is None else row.kind,
            f"{role}_party_class": (row and row.party_class) or "untyped",
            f"{role}_party_whole": "true" if row is not None and row.whole else "false",
        }

    return build_frame(
        role_keys=[role, *(f"{role}_party_{cell}" for cell in ("kind", "class", "whole"))],
        rows=[
            {
                "stat_var": "dcid:X",
                role: party,
                **cells(party),
                "time_period": year,
                "value": value,
                "unit": "USDollar",
            }
            for party, year, value in rows
        ],
    )


def _codes(column: str, *rows: tuple[str, str, float]) -> Frame:
    return build_frame(
        role_keys=[column],
        rows=[
            {
                "stat_var": "dcid:X",
                column: code,
                "time_period": year,
                "value": value,
                "unit": "USDollar",
            }
            for code, year, value in rows
        ],
    )


def _sum(data: object, *entries: tuple[str, list[str]]) -> dict:
    return step(
        "aggregate",
        data,
        aggregation="sum",
        group_by=["time_period"],
        leave_out=[{"column": column, "values": values} for column, values in entries],
    )


def _reading(stores: Stores, frame: Frame, dataset_read: str, index: CodeIndex) -> Any:
    return source(
        stores,
        frames={(AID, AID_V1): frame, (AID, AID_V2): frame},
        newest={AID: AID_V2},
        code_index=index,
        datasets={AID: (dataset_read,)},
    )


def _run(
    stores: Stores,
    tree: dict,
    frame: Frame,
    dataset_read: str,
    *,
    index: CodeIndex = _INDEX,
    **request: object,
) -> Any:
    return run_analysis(
        AnalysisRequest.model_validate({"tree": tree, **request}),
        source=_reading(stores, frame, dataset_read, index),
        stores=stores.analysis(),
    )


def _values(stores: Stores, result: Any) -> dict[str, float]:
    from tests.apis.datasets.analysis.runner.test_analysis import _stored_frame_of

    table = _stored_frame_of(stores, result.evaluation.ref).table
    periods, values = table.column("time_period"), table.column("value")
    return dict(zip(periods.to_pylist(), values.to_pylist(), strict=True))


def _described(stores: Stores, result: Any) -> tuple[str, str | None]:
    """The method text of the sum's stored step, and the name its steps give the result."""
    ref = result.evaluation.ref
    record = read_record(stores.store, subject_id=ref.spec_id, content_version=ref.content_version)
    assert record is not None and record.steps is not None
    vocabulary = build_vocabulary(
        index=_INDEX,
        measure_index=MeasureIndex(axes=(), values=(), partition_labels=()),
        labels=_LABELS,
        sources={},
        graph_generation=None,
        catalogue_build=None,
    )
    served = describe_steps(record.steps, vocabulary, grain="year").served
    assert served is not None
    return str(served[-1]["text"]), name_computed(record.steps, vocabulary)


_UK_ON_IATI = _flows(
    _AGENCY,
    ("country/GBR", "2023", 1.0),
    ("UKOfficeA", "2023", 2.0),
    ("UKOfficeB", "2024", 4.0),
    ("country/FRA", "2023", 8.0),
    ("country/FRA", "2024", 16.0),
    ("country/FRA", "2025", 32.0),
)
_HEALTH_ON_CRS = _codes(
    _SECTOR,
    ("CRSPurposeCode120", "2024", 1.0),
    ("CRSPurposeCode12220", "2024", 2.0),
    ("CRSPurposeCode110", "2024", 4.0),
)


@pytest.mark.parametrize(
    ("frame", "read", "column", "name", "sums", "named", "stated"),
    [
        pytest.param(
            _UK_ON_IATI,
            _IATI,
            "origin",
            "dcid:country/GBR",
            {"2023": 8.0, "2024": 16.0, "2025": 32.0},
            "net ODA from providers other than United Kingdom",
            [
                "leaving out United Kingdom",
                "figures under 3 names",
                "In 1 year the sum covers",
                "Core contributions",
            ],
            id="a-donor-with-its-agencies",
        ),
        *(
            pytest.param(
                _HEALTH_ON_CRS,
                _CRS,
                column,
                name,
                {"2024": 4.0},
                "net ODA excluding health",
                ["leaving out health", "figures under 2 names"],
                id=f"a-sector-with-its-sub-sectors-{name}",
            )
            for column, name in (("crsPurpose", "health"), (_SECTOR, "120"))
        ),
        pytest.param(
            _flows(
                _DONOR,
                ("country/GBR", "2024", 1.0),
                ("country/NLD", "2024", 2.0),
                ("GroupOfSeven", "2024", 1.0),
                ("DACPrivateDonors", "2024", 4.0),
            ),
            _DAC2A,
            "origin",
            "GroupOfSeven",
            {"2024": 6.0},
            "net ODA from providers other than Group of Seven",
            ["current members in every year", "figures under 1 name in"],
            id="a-group-by-its-members-beside-a-private-total",
        ),
        pytest.param(
            _flows(
                "financingRecipient",
                ("country/KEN", "2024", 1.0),
                ("DACAfricaUnallocated", "2024", 2.0),
                ("country/IND", "2024", 4.0),
                ("DACAsiaUnallocated", "2024", 8.0),
                ("DACAfrica", "2024", 3.0),
                ("DACAsia", "2024", 12.0),
            ),
            _DAC2A,
            "destination",
            "DACAfrica",
            {"2024": 12.0},
            "net ODA to recipients other than Africa",
            ["1 unallocated amount, which may include"],
            id="a-region-beside-another-regions-total",
        ),
    ],
)
def test_a_sum_leaves_out_what_the_name_covers_and_its_recipe_computes_it_again(
    frame: Frame,
    read: str,
    column: str,
    name: str,
    sums: dict[str, float],
    named: str,
    stated: list[str],
) -> None:
    stores = Stores()

    result = _run(stores, _sum(dataset(AID, AID_V1), (column, [name])), frame, read)

    assert _values(stores, result) == sums
    text, name_of_result = _described(stores, result)
    assert name_of_result == named
    assert [words for words in stated if words not in text] == []

    ref = result.evaluation.ref
    stored = stores.recipe_store.read_recipe(
        spec_id=ref.spec_id, content_version=ref.content_version
    )
    assert stored is not None
    # The recipe names what the caller named, once.
    parameters: Any = stored.body["tree"]["op_spec"]["parameters"]  # ty: ignore[not-subscriptable]
    ((entry,),) = (parameters["leave_out"],)
    assert len(entry["values"]) == 1
    # Computed again in stores that hold only its recipe, so no stored answer is read.
    again = Stores()
    again.recipe_store = stores.recipe_store
    replayed = _run(again, dataset(ref.spec_id, ref.content_version), frame, read)
    assert replayed.evaluation.ref == ref
    assert replayed.output_digest == result.output_digest


@pytest.mark.parametrize("latest", [True, "stored"])
def test_a_changed_coverage_gives_a_new_id_and_a_stored_recipe_takes_it_with_new_data(
    latest: object,
) -> None:
    """One request over two code indexes is two frames under two ids. The first one's recipe
    sums what it first summed over the versions it names, and takes the index's coverage over a
    newer version or where the request has stored steps follow the tree. Both recipes share the
    normal form a card is drawn by."""
    stores, tree = Stores(), _sum(dataset(AID, AID_V1), ("origin", ["country/GBR"]))
    changed = _index(bodies=("UKOfficeA",))
    whole_uk = {"2023": 8.0, "2024": 16.0, "2025": 32.0}
    part_uk = {"2023": 8.0, "2024": 20.0, "2025": 32.0}

    first = _run(stores, tree, _UK_ON_IATI, _IATI)
    second = _run(stores, tree, _UK_ON_IATI, _IATI, index=changed)

    assert (_values(stores, first), _values(stores, second)) == (whole_uk, part_uk)
    ref = first.evaluation.ref
    assert second.evaluation.ref.spec_id != ref.spec_id

    held = dataset(ref.spec_id, ref.content_version)
    # In stores that hold only the recipes, so no stored answer is read.
    again = Stores()
    again.recipe_store = stores.recipe_store
    replayed = _run(again, held, _UK_ON_IATI, _IATI, index=changed)
    assert (replayed.evaluation.ref, _values(again, replayed)) == (ref, whole_uk)
    newest = _run(stores, held, _UK_ON_IATI, _IATI, index=changed, latest=latest)
    asked = _run(
        Stores(),
        _sum(dataset(AID, AID_V2), ("origin", ["country/GBR"])),
        _UK_ON_IATI,
        _IATI,
        index=changed,
    )
    assert (newest.evaluation.ref, _values(stores, newest)) == (asked.evaluation.ref, part_uk)
    assert newest.recipe["normal_form_hash"] == first.recipe["normal_form_hash"]
    followed = _run(stores, held, _UK_ON_IATI, _IATI, index=changed, rolling="tree")
    assert (followed.evaluation.ref, _values(stores, followed)) == (
        second.evaluation.ref,
        part_uk,
    )
    checked = verify_analysis(
        AnalysisRequest.model_validate({"tree": held, "verify": True}),
        source=_reading(stores, _UK_ON_IATI, _IATI, changed),
        stores=stores.analysis(),
    )
    assert checked.outcome == "same"


def test_a_relabelled_code_moves_no_stored_sum_over_label_cells() -> None:
    """A frame of the `axis_label` render format has labels as cells, which the index of the day
    no longer matches once a code is relabelled, so a stored sum goes by those it hashed."""
    codes = ("CRSPurposeCode120", "CRSPurposeCode12220", "CRSPurposeCode110")
    rows = {code: _INDEX.code_by_dcid(code) for code in codes}
    frame = _codes(
        _SECTOR,
        *(
            (row.label, "2024", value)
            for row, value in zip(rows.values(), (1.0, 2.0, 4.0), strict=True)
            if row is not None
        ),
    )
    relabelled = CodeIndex(
        stamp=_INDEX.stamp,
        declarations=tuple(_INDEX.declarations.values()),
        codes=tuple(
            replace(row, label="Clinics and wards") if row.dcid == "CRSPurposeCode12220" else row
            for row in _INDEX.codes
        ),
        statvars=(),
        parties=tuple(_INDEX.parties.values()),
    )
    stores, again = Stores(), Stores()
    tree = _sum(dataset(AID, AID_V1), ("crsPurpose", ["120"]))
    first = _run(stores, tree, frame, _CRS)
    again.recipe_store = stores.recipe_store
    held = dataset(first.evaluation.ref.spec_id, first.evaluation.ref.content_version)

    replayed = _run(again, held, frame, _CRS, index=relabelled)
    asked = _run(Stores(), tree, frame, _CRS, index=relabelled)

    assert (replayed.evaluation.ref, _values(again, replayed)) == (
        first.evaluation.ref,
        {"2024": 4.0},
    )
    assert asked.output_digest != first.output_digest


def test_a_stored_sum_is_not_refused_when_a_total_may_come_to_hold_its_member() -> None:
    """Which totals may hold a member decides refusals alone, so it changes no id: a new request
    refuses, the stored recipe computes, and new data under the recipe is checked."""
    tree = _sum(dataset(AID, AID_V1), ("origin", ["GroupOfSeven"]))
    frame = _flows(
        _DONOR,
        ("country/GBR", "2024", 1.0),
        ("country/NLD", "2024", 2.0),
        ("DACPrivateDonors", "2024", 4.0),
    )
    changed = _index(bodies=(), USA="private")
    stores, again = Stores(), Stores()
    first = _run(stores, tree, frame, _DAC2A)
    again.recipe_store = stores.recipe_store
    held = dataset(first.evaluation.ref.spec_id, first.evaluation.ref.content_version)

    replayed = _run(again, held, frame, _DAC2A, index=changed)

    assert replayed.evaluation.ref == first.evaluation.ref
    for refused_tree, latest in ((tree, False), (held, True), (held, "stored")):
        with pytest.raises(AnalysisRefused) as refused:
            _run(again, refused_tree, frame, _DAC2A, index=changed, latest=latest)
        assert refused.value.code == "left_out_member_held"


def test_a_request_may_not_state_what_a_name_covers() -> None:
    tree = _sum(dataset(AID, AID_V1), ("origin", ["country/GBR"]))
    tree["arguments"]["leave_out"][0]["covered"] = {"country/GBR": {"refs": []}}

    with pytest.raises(AnalysisRefused) as refused:
        _run(Stores(), tree, _UK_ON_IATI, _IATI)

    assert refused.value.code == "op_spec_invalid"


@pytest.mark.parametrize(
    ("frame", "read", "column", "name", "code", "fix"),
    [
        pytest.param(
            _flows(_DONOR, ("DACOfficialDonors", "2024", 1.0)),
            _DAC2A,
            "origin",
            "country/GBR",
            "left_out_member_absent",
            {"column": _DONOR, "member": "country/GBR"},
            id="a-total-alone",
        ),
        pytest.param(
            _flows(_DONOR, ("WorldBankGroup", "2024", 1.0), ("country/GBR", "2024", 1.0)),
            _DAC2A,
            "origin",
            "WorldBankGroup",
            "left_out_group_without_members",
            {"column": _DONOR, "member": "WorldBankGroup", "group": "WorldBankGroup"},
            id="a-group-with-no-declared-members",
        ),
        pytest.param(
            _codes(_AID_TYPE, ("DAC1AidType1010", "2024", 3.0), ("DAC1AidType1015", "2024", 1.0)),
            _DAC1,
            "dac1AidType",
            "DAC1AidType1015",
            "left_out_member_held",
            {
                "column": _AID_TYPE,
                "member": "DAC1AidType1015",
                "held_by": ["DAC1AidType1010"],
            },
            id="a-code-inside-its-parents-row",
        ),
    ],
)
def test_a_sum_that_may_still_include_the_member_is_refused(
    frame: Frame, read: str, column: str, name: str, code: str, fix: dict[str, object]
) -> None:
    with pytest.raises(AnalysisRefused) as refused:
        _run(Stores(), _sum(dataset(AID, AID_V1), (column, [name])), frame, read)

    assert refused.value.code == code
    assert fix.items() <= refused.value.refusal.fix.items()


def test_a_code_inside_a_rolled_up_row_is_held_by_it() -> None:
    """Two sides added, one read rolled up to its sectors, leave a parent row that has the
    child's amounts beside the child's own."""
    from dfo_apis.datasets.analysis.runner.covering import left_out_covers

    root = source(Stores()).resolve(
        AnalysisRequest.model_validate(
            {"tree": _sum(dataset(AID, AID_V1), ("crsPurpose", ["120"]))}
        ).tree.inputs.data,  # ty: ignore[unresolved-attribute, invalid-argument-type]
        latest=False,
        trace_id=None,
    )
    rolled = replace(
        root,
        record={**root.record, "options": {"groupby": {"levels": {"crsPurpose": 1}}}},
    )

    for_roots = left_out_covers(_INDEX, [root, rolled])

    assert for_roots is not None
    alone = for_roots(frozenset({0}))(_SECTOR, "CRSPurposeCode12220")
    beside = for_roots(frozenset({0, 1}))(_SECTOR, "CRSPurposeCode12220")
    assert "CRSPurposeCode120" not in alone.held_by
    assert "CRSPurposeCode120" in beside.held_by


def test_a_left_out_axis_is_kept_apart_when_the_root_is_read() -> None:
    """The planner reads a root summed by the summable axes `leave_out` names."""
    tree = _sum(dataset(AID, AID_V1), ("crsPurpose", ["health"]), ("origin", ["country/GBR"]))

    _, roots = plan_roots(
        AnalysisRequest.model_validate({"tree": tree}),
        source=source(Stores(), code_index=_INDEX),
        bounds=AnalysisBounds(),
    )

    assert [planned.path_words for planned in roots] == [
        frozenset({"time_period", "crsPurpose", "origin"})
    ]
