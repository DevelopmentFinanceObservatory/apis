"""Rollback coverage for the version 1 Dataset and Presentation doors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import httpx
import pytest

from dfo_apis.datasets.runtime.config import DatasetsBuildSettings
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.search.scope.composite import (
    ServedComponent,
    composite_download,
    served_components,
)
from dfo_apis.search.scope.tables import ScopeFacts
from dfo_data_tools.indexes.code_index.model.declarations import (
    CRS_INCLUSIVE,
    DAC2A_INCLUSIVE,
)
from dfo_data_tools.indexes.code_index.model.shared import get_index
from dfo_data_tools.materialise.run import composite as composite_module
from tests.apis.datasets._artifact_doubles import FakeArtifactStore
from tests.apis.datasets._composite_coverage_doubles import (
    _HEADLINE,
    _headline_identity,
    _spliced_headline,
    _stacked_dac2a,
)
from tests.apis.datasets._composite_doubles import (
    _CRS_FACET,
    _CSV_HEADER,
    _DAC2A_FACET,
    _DAC2A_IMPUTED,
    _PROVIDER,
    _RECIPIENT,
    _dac2a_oda_identity,
    _identity,
)
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.datasets.doors.minting.test_definition_door import _client
from tests.apis.datasets.doors.minting.test_mint_composite import _mint
from tests.apis.datasets.runtime.test_composite_download import (
    _BILATERAL_206,
    _DAC1_FACET,
    _PROVENANCE,
    _coverage,
    _dac2a_coverage,
    _Populated,
    _rows_of,
    _SnapshotRow,
    _stacked_crs,
)


def _sdmx_response(populated: _Populated, request: httpx.Request) -> httpx.Response:
    """The rows `populated` holds for the members `request` names, as SDMX CSV, with no
    recipient column for DAC1's rows."""
    named = str(request.url.params.get("c[variableMeasured]", "")).split(",")
    rows = [
        (dcid, facet, value, year)
        for dcid, (facet, value, years) in populated.items()
        if dcid in named
        for year in years
    ]
    donor_only = any(facet == _DAC1_FACET for _dcid, facet, _value, _year in rows)
    header = _CSV_HEADER.replace("financingRecipient,", "") if donor_only else _CSV_HEADER
    recipient = "" if donor_only else f"{_RECIPIENT},"
    body = header + "".join(
        f"dataflow,DC:DF_OBS(1.0.0),I,{dcid},{_PROVIDER},{recipient}USD,GrantEquivalent,"
        f"NotApplicable,{_PROVENANCE[facet]},{year},{value},,{facet}\r\n"
        for dcid, facet, value, year in rows
    )
    return httpx.Response(
        200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
    )


@pytest.mark.parametrize(
    ("identity", "populated"),
    [
        pytest.param(_identity(), _stacked_crs(), id=CRS_INCLUSIVE),
        pytest.param(_dac2a_oda_identity("Net"), _stacked_dac2a(), id=DAC2A_INCLUSIVE),
        pytest.param(_headline_identity(), _spliced_headline(), id=_HEADLINE),
    ],
)
def test_the_in_memory_count_is_the_minted_frame_s(identity: dict, populated: _Populated):
    coverage = _coverage(populated)
    client = _client(
        graph=FakeMintGraphReader(labels={_PROVIDER: "France", _RECIPIENT: "Kenya"}),
        sdmx_transport=httpx.MockTransport(lambda request: _sdmx_response(populated, request)),
        coverage=coverage,
        artifact_store=FakeArtifactStore(),
        settings=DatasetsBuildSettings.from_env(),
    )
    facts = ScopeFacts(identity_version="spec1", index=get_index(), coverage=coverage.snapshot())

    minted = _mint(client, identity=identity)
    counted = composite_download(
        served_components(identity, facts=facts),
        BaseIdentity.model_validate(identity),
        facts=facts,
    )

    assert minted.status_code == 200, minted.text
    manifest = minted.json()
    assert manifest["coverage"]["rows"] > 0
    assert counted is not None
    assert counted.model_dump(exclude={"licence"}) == {
        "rows": manifest["coverage"]["rows"],
        "rows_exact": False,
        "series": manifest["series_count"],
        "window": {
            "start_year": manifest["coverage"]["window"]["start_year"],
            "end_year": manifest["coverage"]["window"]["end_year"],
        },
    }


_OTHER_DONOR = "country/DEU"


def _dac2a_case(
    populated: _Populated, snapshot: Sequence[_SnapshotRow]
) -> tuple[httpx.Response, list[ServedComponent]]:
    """France's DAC2a ODA to Kenya including imputed ODA, minted from SDMX rows `populated`
    holds over a coverage snapshot of `snapshot`, and Search's served components over the
    same snapshot."""
    coverage = _dac2a_coverage(snapshot)
    client = _client(
        graph=FakeMintGraphReader(labels={_PROVIDER: "France", _RECIPIENT: "Kenya"}),
        sdmx_transport=httpx.MockTransport(lambda request: _sdmx_response(populated, request)),
        coverage=coverage,
        artifact_store=FakeArtifactStore(),
        settings=DatasetsBuildSettings.from_env(),
    )
    identity = _dac2a_oda_identity("Net")
    facts = ScopeFacts(identity_version="spec1", index=get_index(), coverage=coverage.snapshot())
    return _mint(client, identity=identity), served_components(identity, facts=facts)


def test_a_stacked_composite_serves_the_years_its_components_hold_for_the_frame_s_keys():
    """Another donor's imputed line starts in 2018, so the imputed table covers 2018, while
    France's to Kenya starts in 2020. A composite of France to Kenya serves 2020 and 2021,
    the years both lines hold for its keys. Search states them, and the mint keeps them and
    drops total ODA's 2018 and 2019."""
    populated: _Populated = {
        _BILATERAL_206: (_DAC2A_FACET, 100, (2018, 2019, 2020, 2021)),
        _DAC2A_IMPUTED: (_DAC2A_FACET, 7, (2020, 2021, 2022)),
    }

    minted, served = _dac2a_case(
        populated,
        [
            *_rows_of(populated),
            (_DAC2A_IMPUTED, _DAC2A_FACET, _OTHER_DONOR, _RECIPIENT, [2018, 2019]),
        ],
    )

    assert minted.status_code == 200, minted.text
    manifest = minted.json()
    by_role = {entry["role"]: entry for entry in manifest["trace"]["components"]}
    assert by_role["bilateral"]["dropped_years"] == [2018, 2019]
    assert by_role["bilateral"]["periods"] == [[2020, 2021]]
    window = manifest["coverage"]["window"]
    assert (window["start_year"], window["end_year"]) == (2020, 2021)
    assert {item.component.role: item.served for item in served} == {
        "bilateral": frozenset({2020, 2021}),
        "imputed": frozenset({2020, 2021}),
    }


def test_a_component_s_held_years_read_only_the_provenance_it_pins():
    """DAC2a's imputed line from France to Kenya holds 2018 and 2019 only under the CRS's
    provenance, which the imputed component's DAC2a pin does not read. The composite serves
    2020 and 2021, the years the line holds under DAC2a, so the mint drops total ODA's 2018
    and 2019 in place of serving them alone, and Search states the same years and counts
    the imputed line's series in those alone."""
    populated: _Populated = {
        _BILATERAL_206: (_DAC2A_FACET, 100, (2018, 2019, 2020, 2021)),
        _DAC2A_IMPUTED: (_DAC2A_FACET, 7, (2020, 2021)),
    }

    minted, served = _dac2a_case(
        populated,
        [*_rows_of(populated), (_DAC2A_IMPUTED, _CRS_FACET, _PROVIDER, _RECIPIENT, [2018, 2019])],
    )

    assert minted.status_code == 200, minted.text
    manifest = minted.json()
    by_role = {entry["role"]: entry for entry in manifest["trace"]["components"]}
    assert by_role["bilateral"]["dropped_years"] == [2018, 2019]
    assert by_role["bilateral"]["periods"] == [[2020, 2021]]
    assert {item.component.role: item.served for item in served} == {
        "bilateral": frozenset({2020, 2021}),
        "imputed": frozenset({2020, 2021}),
    }
    assert {item.component.role: item.years.held for item in served} == {
        "bilateral": frozenset({2018, 2019, 2020, 2021}),
        "imputed": frozenset({2020, 2021}),
    }


def test_a_snapshot_behind_a_component_s_rows_leaves_the_mint_its_rows_years():
    """SDMX serves total ODA from France to Kenya in 2020 and 2021, while the coverage
    snapshot holds it in 2020 alone, as when a source publishes before the snapshot
    rebuilds. The mint reads the bilateral line's years from its rows and serves 2021 too,
    dropping nothing, while Search states 2020 from the snapshot until it rebuilds."""
    populated: _Populated = {
        _BILATERAL_206: (_DAC2A_FACET, 100, (2020, 2021)),
        _DAC2A_IMPUTED: (_DAC2A_FACET, 7, (2020, 2021)),
    }

    minted, served = _dac2a_case(
        populated,
        [
            (_BILATERAL_206, _DAC2A_FACET, _PROVIDER, _RECIPIENT, [2020]),
            (_BILATERAL_206, _DAC2A_FACET, _OTHER_DONOR, _RECIPIENT, [2021]),
            (_DAC2A_IMPUTED, _DAC2A_FACET, _PROVIDER, _RECIPIENT, [2020, 2021]),
        ],
    )

    assert minted.status_code == 200, minted.text
    by_role = {entry["role"]: entry for entry in minted.json()["trace"]["components"]}
    assert by_role["bilateral"]["dropped_years"] == []
    assert by_role["bilateral"]["periods"] == [[2020, 2021]]
    assert {item.served for item in served} == {frozenset({2020})}


def test_a_snapshot_lacking_a_year_the_whole_table_lacks_drops_and_names_it():
    """SDMX serves total ODA from France to Kenya in 2020 and 2021, while the coverage
    snapshot holds the line in 2020 alone and no other donor holds 2021, as when a source
    publishes before the snapshot rebuilds. Table years come from the snapshot, so the mint
    serves 2020, the year Search states, and names 2021 among the bilateral line's dropped
    years."""
    populated: _Populated = {
        _BILATERAL_206: (_DAC2A_FACET, 100, (2020, 2021)),
        _DAC2A_IMPUTED: (_DAC2A_FACET, 7, (2020, 2021)),
    }

    minted, served = _dac2a_case(
        populated,
        [
            (_BILATERAL_206, _DAC2A_FACET, _PROVIDER, _RECIPIENT, [2020]),
            (_DAC2A_IMPUTED, _DAC2A_FACET, _PROVIDER, _RECIPIENT, [2020, 2021]),
        ],
    )

    assert minted.status_code == 200, minted.text
    by_role = {entry["role"]: entry for entry in minted.json()["trace"]["components"]}
    assert by_role["bilateral"]["dropped_years"] == [2021]
    assert by_role["bilateral"]["periods"] == [[2020, 2020]]
    assert {item.served for item in served} == {frozenset({2020})}


def test_a_snapshot_holding_none_of_a_component_s_years_for_the_keys_serves_its_rows():
    """The coverage snapshot holds France's total ODA to Kenya in 2019 alone, and another
    donor's in 2020 and 2021, so the table covers those years while France's line holds
    none of them. SDMX serves France's rows in 2020 and 2021, and the mint serves them,
    while Search states no year from the snapshot."""
    populated: _Populated = {
        _BILATERAL_206: (_DAC2A_FACET, 100, (2020, 2021)),
        _DAC2A_IMPUTED: (_DAC2A_FACET, 7, (2020, 2021)),
    }

    minted, served = _dac2a_case(
        populated,
        [
            (_BILATERAL_206, _DAC2A_FACET, _PROVIDER, _RECIPIENT, [2019]),
            (_BILATERAL_206, _DAC2A_FACET, _OTHER_DONOR, _RECIPIENT, [2020, 2021]),
            (_DAC2A_IMPUTED, _DAC2A_FACET, _PROVIDER, _RECIPIENT, [2020, 2021]),
        ],
    )

    assert minted.status_code == 200, minted.text
    manifest = minted.json()
    by_role = {entry["role"]: entry for entry in manifest["trace"]["components"]}
    assert by_role["bilateral"]["periods"] == [[2020, 2021]]
    assert by_role["imputed"]["periods"] == [[2020, 2021]]
    assert manifest["coverage"]["rows"] > 0
    assert {item.served for item in served} == {frozenset()}


def test_the_mint_reads_no_held_years_from_the_snapshot(monkeypatch: pytest.MonkeyPatch):
    """The mint reads a stacked component's held years from its own rows, so neither the
    CRS composite nor the spliced OECD headline reads any from the coverage snapshot."""
    read: list[Mapping[str, object]] = []
    real = composite_module.held_years

    def recording(index, coverage, identity):
        read.append(identity)
        return real(index, coverage, identity)

    monkeypatch.setattr(composite_module, "held_years", recording)
    cases = [
        (_identity(), _stacked_crs()),
        (_headline_identity(), _spliced_headline()),
    ]
    for identity, populated in cases:
        client = _client(
            graph=FakeMintGraphReader(labels={_PROVIDER: "France", _RECIPIENT: "Kenya"}),
            sdmx_transport=httpx.MockTransport(
                lambda request, populated=populated: _sdmx_response(populated, request)
            ),
            coverage=_coverage(populated),
            artifact_store=FakeArtifactStore(),
            settings=DatasetsBuildSettings.from_env(),
        )
        assert _mint(client, identity=identity).status_code == 200

    assert read == []
