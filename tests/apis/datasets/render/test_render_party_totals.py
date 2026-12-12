"""`render_and_store` with `options.without_party_totals`: the version a cut renders under,
alone and under a groupby, and the rendering it is recorded as."""

from __future__ import annotations

import pytest
from dfo_frame_grammar import Frame

from dfo_apis.datasets.frames.move_facts import serving_facts_stamp
from dfo_apis.datasets.render import reshape as render
from dfo_apis.datasets.render.render_and_store import (
    RenderedDefinition,
    render_and_store,
)
from dfo_apis.datasets.render.renditions import (
    artifact_rendering,
    rendering_options,
)
from dfo_apis.datasets.serving.operations.store import compute_operation_id
from dfo_apis.datasets.versions.storage.version_store import rendering_key
from dfo_apis.datasets.wire.models.mint import GroupbyOptions, MintOptions
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    IndexStamp,
    PartyRow,
    StatVarRow,
    WholeMarker,
)
from dfo_data_tools.materialise.frames.content_version import mint_version
from dfo_data_tools.materialise.reads.enrichment import EnrichmentLookup
from dfo_data_tools.materialise.vocabulary.errors import OverCeilingError
from dfo_data_tools.platform.vocabulary.roles import RoleAxis
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets._render_inputs import PREPARED_AT, SITE

_SPEC_ID = "spec_party_totals"
_KENYA = "country/KEN"
_GHANA = "country/GHA"
_DEVELOPING = "DevelopingCountries"
_ALL_RECIPIENTS = "AllRecipients"

_PURPOSE_HEALTH = CodeRow(
    dcid="dcid:CRSPurposeCode122",
    code_system="crsPurpose",
    code="122",
    label="Basic health care",
    synonyms=(),
    parent=None,
)
_PURPOSE_EDUCATION = CodeRow(
    dcid="dcid:CRSPurposeCode111",
    code_system="crsPurpose",
    code="111",
    label="Education",
    synonyms=(),
    parent=None,
)


def _statvar(dcid: str, *, purpose: str) -> StatVarRow:
    return StatVarRow(
        dcid=dcid,
        population_type="Amount",
        measured_property="amount",
        stat_type=None,
        measurement_qualifier=None,
        measurement_denominator=None,
        observation_properties=("recipient",),
        constraint_properties={"crsPurpose": purpose},
    )


_BOTH_SIDES: tuple[tuple[str, RoleAxis], ...] = (("p1", "origin"), ("p1", "destination"))
"""A publication on both flow axes, so a fixture party reads its kind on either."""

_PARTIES = {
    party.dcid: party
    for party in (
        PartyRow(dcid=_KENYA, kind="party", published=_BOTH_SIDES),
        PartyRow(dcid=_GHANA, kind="party", published=_BOTH_SIDES),
        PartyRow(dcid=_DEVELOPING, kind="total", published=_BOTH_SIDES),
        PartyRow(
            dcid=_ALL_RECIPIENTS,
            kind="total",
            published=(("p1", "destination"),),
            whole=(WholeMarker(dataset="p1", covers=("official",)),),
        ),
    )
}
_INDEX = CodeIndex(
    stamp=IndexStamp(
        graph_endpoint="https://example.test/core/api",
        code_counts={},
        statvar_shape_counts={},
        content_hash="deadbeef",
    ),
    declarations=(
        CodeSystemDeclaration(
            code_system="crsPurpose",
            hierarchical=True,
            disjoint_from_children=True,
            summable=True,
            absent_reading="not_declared",
            plain_name="sector",
        ),
    ),
    codes=(_PURPOSE_HEALTH, _PURPOSE_EDUCATION),
    statvars=(
        _statvar("SV_A", purpose=_PURPOSE_HEALTH.dcid),
        _statvar("SV_B", purpose=_PURPOSE_EDUCATION.dcid),
    ),
    parties=_PARTIES.values(),
)
_RESOLVED = ("dcid:SV_A", "dcid:SV_B")
_IDENTITY = {
    "shape": {
        "kind": "statvar_schema",
        "population_type": "Amount",
        "measured_property": "amount",
    },
    "slots": [],
    "entities": {},
    "open_roles": ["destination"],
}


def _frame(recipients: tuple[str, ...], *, period: str = "2022") -> Frame:
    return _periods_frame({period: recipients})


def _periods_frame(recipients: dict[str, tuple[str, ...]]) -> Frame:
    """A frame holding each period's `recipients`, in period order."""
    return Frame.build(
        role_keys=("recipient",),
        rows=[
            {
                "stat_var": stat_var,
                "recipient": recipient,
                "time_period": period,
                "value": value,
                "provenance": "p1",
            }
            for period, in_period in recipients.items()
            for recipient in in_period
            for stat_var, value in (("dcid:SV_A", 10.0), ("dcid:SV_B", 5.0))
        ],
    )


_WITH_TOTAL = _frame((_KENYA, _GHANA, _DEVELOPING))
_MEMBERS = _frame((_KENYA, _GHANA))


def _render(
    frame: Frame,
    options: MintOptions,
    *,
    groupby_fold_max_rows: int = 2_000_000,
    frame_rows: int | None = None,
) -> tuple[RenderedDefinition, str]:
    artifact_store = FakeArtifactStore()
    rendered = render_and_store(
        facts_stamp=serving_facts_stamp(_INDEX),
        frame_chunks=lambda: iter((frame,)),
        options=options,
        spec={"spec_id": _SPEC_ID, "identity": _IDENTITY},
        provenance_refs=["p1"],
        citations={},
        reproducing_call=None,
        content_version=mint_version(frame),
        artifact_store=artifact_store,
        entity_columns=("recipient",),
        enrichment=EnrichmentLookup(FakeMintGraphReader()),
        code_index=_INDEX,
        resolved_stat_var_refs=_RESOLVED,
        pivot_max_output_cells=5_000_000,
        groupby_fold_max_rows=groupby_fold_max_rows,
        frame_rows=frame_rows,
        prepared_at=PREPARED_AT,
        site=SITE,
    )
    return rendered, artifact_store.fetch(rendered.artifact.url).decode("utf-8")


_CUT = MintOptions(format="csv", bundle=False, without_party_totals=True)
_SUMMED = GroupbyOptions(by=["recipient"], op="sum")


def test_a_cut_that_leaves_totals_out_renders_a_version_minted_from_the_kept_rows():
    rendered, body = _render(_WITH_TOTAL, _CUT)

    derived = rendered.derived
    assert derived is not None
    assert derived.content_version == mint_version(_MEMBERS) != mint_version(_WITH_TOTAL)
    assert derived.rows == _MEMBERS.num_rows
    assert not derived.summed
    assert derived.party_totals_left_out == (
        {"role": "recipient", "provenance": "p1", "entities": [_DEVELOPING]},
    )
    assert [chunk.table for chunk in derived.frame_chunks()] == [_MEMBERS.table]
    assert _DEVELOPING not in body
    assert _KENYA in body


def test_a_cut_that_leaves_nothing_out_renders_under_the_frame_s_own_version():
    rendered, body = _render(_MEMBERS, _CUT)

    assert rendered.derived is None
    assert rendered.artifact.rendering["without_party_totals"] is True
    assert _GHANA in body


def test_a_cut_keeps_the_whole_totals_of_a_period_holding_only_totals():
    """A period with members loses every total, and a totals-only period keeps its whole
    total, which the trace names with each StatVar's series it stayed in and the period it
    stayed there."""
    frame = _periods_frame(
        {
            "2021": (_KENYA, _DEVELOPING, _ALL_RECIPIENTS),
            "2022": (_DEVELOPING, _ALL_RECIPIENTS),
        }
    )
    kept = _periods_frame({"2021": (_KENYA,), "2022": (_ALL_RECIPIENTS,)})

    rendered, body = _render(frame, _CUT)

    derived = rendered.derived
    assert derived is not None
    assert derived.content_version == mint_version(kept)
    assert derived.party_totals_left_out == (
        {"role": "recipient", "provenance": "p1", "entities": [_DEVELOPING]},
        {
            "role": "recipient",
            "provenance": "p1",
            "entities": [_ALL_RECIPIENTS],
            "kept_in": [
                {
                    "series": {
                        "measurementMethod": None,
                        "stat_var": stat_var,
                        "unit": None,
                    },
                    "time_periods": ["2022"],
                }
                for stat_var in ("dcid:SV_A", "dcid:SV_B")
            ],
        },
    )
    assert [chunk.table for chunk in derived.frame_chunks()] == [kept.table]
    assert _KENYA in body


def test_a_cut_that_keeps_every_total_renders_under_the_frame_s_own_version():
    """A totals-only period whose one total is whole keeps it, so the cut leaves nothing out."""
    frame = _periods_frame({"2021": (_KENYA,), "2022": (_ALL_RECIPIENTS,)})

    rendered, body = _render(frame, _CUT)

    assert rendered.derived is None
    assert _KENYA in body


def test_a_groupby_with_a_cut_sums_the_kept_members_under_one_version():
    """The collapse of the cut frame is the collapse of a frame that never held the totals,
    and the one version it mints names the totals the cut left out."""
    cut_and_summed, body = _render(
        _WITH_TOTAL,
        MintOptions(format="csv", bundle=False, groupby=_SUMMED, without_party_totals=True),
    )
    summed_members, _ = _render(_MEMBERS, MintOptions(format="csv", bundle=False, groupby=_SUMMED))
    summed_with_total, _ = _render(
        _WITH_TOTAL, MintOptions(format="csv", bundle=False, groupby=_SUMMED)
    )

    derived = cut_and_summed.derived
    assert derived is not None and summed_members.derived is not None
    assert summed_with_total.derived is not None
    assert derived.summed
    assert derived.content_version == summed_members.derived.content_version
    assert derived.content_version != summed_with_total.derived.content_version
    assert derived.party_totals_left_out == (
        {"role": "recipient", "provenance": "p1", "entities": [_DEVELOPING]},
    )
    assert _DEVELOPING not in body
    assert "15.0" in body


def test_a_cut_frame_past_the_fold_ceiling_refuses_before_any_fold(monkeypatch):
    """A groupby of a cut frame counts the rows the cut keeps before it folds, so a kept frame
    past the ceiling refuses over_ceiling with its own count and no fold runs."""

    def unreached(*_args, **_kwargs):
        raise AssertionError("the fold ran")

    monkeypatch.setattr(render, "_reshape_groupby_collapse", unreached)
    kept = _MEMBERS.num_rows

    with pytest.raises(OverCeilingError) as refused:
        _render(
            _WITH_TOTAL,
            MintOptions(format="csv", bundle=False, groupby=_SUMMED, without_party_totals=True),
            groupby_fold_max_rows=kept - 1,
            frame_rows=_WITH_TOTAL.num_rows,
        )

    assert (refused.value.count, refused.value.cap) == (kept, kept - 1)


def test_a_rendering_records_the_option_only_when_it_is_set():
    """A rendering without the option records no `without_party_totals` field, so its key is
    that of the same options with no such field, and either reads back as the options it was
    rendered under."""
    plain = MintOptions(format="parquet", bundle=False)
    cut = MintOptions(format="parquet", bundle=False, without_party_totals=True)

    assert "without_party_totals" not in artifact_rendering(plain, site=SITE)
    assert artifact_rendering(cut, site=SITE)["without_party_totals"] is True
    assert rendering_options(artifact_rendering(cut, site=SITE), site=SITE) == cut
    assert rendering_options(artifact_rendering(plain, site=SITE), site=SITE) == plain


@pytest.mark.parametrize(
    ("spellings", "expected"),
    [
        pytest.param(
            [{"without_party_totals": True}, {"party_totals": False}],
            {"without_party_totals": True},
            id="cut",
        ),
        pytest.param(
            [{}, {"without_party_totals": False}, {"party_totals": True}],
            {},
            id="default",
        ),
        pytest.param(
            [{"party_totals": False, "without_party_totals": True}],
            {"without_party_totals": True},
            id="both-agreeing",
        ),
    ],
)
def test_party_totals_keys_the_rendering_its_without_party_totals_inverse_keys(
    spellings: list[dict], expected: dict
):
    """Every key hashed from a rendering is that of the `without_party_totals` spelling, and
    no rendering names `party_totals`."""
    base = {"format": "parquet", "bundle": False}
    reference = artifact_rendering(MintOptions.model_validate({**base, **expected}), site=SITE)

    for spelling in spellings:
        rendering = artifact_rendering(MintOptions.model_validate({**base, **spelling}), site=SITE)
        assert rendering == reference
        assert "party_totals" not in rendering
        assert rendering_key(rendering) == rendering_key(reference)
        assert compute_operation_id(
            request_identity={"spec_id": _SPEC_ID},
            origin_catalogue_build_id="build",
            options=rendering,
        ) == compute_operation_id(
            request_identity={"spec_id": _SPEC_ID},
            origin_catalogue_build_id="build",
            options=reference,
        )
