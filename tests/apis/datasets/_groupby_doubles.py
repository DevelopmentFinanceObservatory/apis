"""Shared test data and doubles for Dataset readers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

import httpx

from dfo_apis.stores.specs.identity import recompute_identity
from dfo_data_tools.indexes.code_index.model.query import CodeIndex
from dfo_data_tools.indexes.code_index.model.types import (
    CodeRow,
    CodeSystemDeclaration,
    DatasetDeclaration,
    IndexStamp,
    StatVarRow,
)
from dfo_data_tools.indexes.series_coverage.schema import ABSENT_ENTITY, FacetMetadata, RoleNames
from tests.apis.datasets._graph_doubles import FakeMintGraphReader
from tests.apis.search.support._fake_coverage import FakeCoverageService, build_coverage_index

_MEMBER_A = "FamilyMemberA"


_MEMBER_B = "FamilyMemberB"


_RECIPIENT = "country/KEN"


_FACET_ID = "facet1"


_PROVENANCE = "OECD_DAC2A"


_MEASUREMENT_METHOD = "GrantEquivalent"


_UNIT = "USD"


_CSV_HEADER = (
    "STRUCTURE,STRUCTURE_ID,ACTION,variableMeasured,recipient,unit,measurementMethod,"
    "observationPeriod,provenance,TIME_PERIOD,OBS_VALUE,scalingFactor,facetId\r\n"
)


_CSV_BODY = (
    _CSV_HEADER + f"dataflow,DC:DF_OBS(1.0.0),I,{_MEMBER_A},{_RECIPIENT},USD,GrantEquivalent,"
    f"NotApplicable,OECD_DAC2A,2020,1000,,facet1\r\n"
    + f"dataflow,DC:DF_OBS(1.0.0),I,{_MEMBER_B},{_RECIPIENT},USD,GrantEquivalent,"
    f"NotApplicable,OECD_DAC2A,2020,500,,facet1\r\n"
)


_MEMBER_ARCS = {
    "typeOf": ("StatisticalVariable",),
    "populationType": ("DevelopmentFinance",),
    "measuredProperty": ("amount",),
    "observationProperties": ("recipient",),
    "constraintProperties": ("testAxis",),
}


_IDENTITY = {
    "identity_version": "spec1",
    "shape": {
        "kind": "statvar_schema",
        "population_type": "DevelopmentFinance",
        "measured_property": "amount",
    },
    "slots": [
        {
            "property": "testAxis",
            "binding": {"state": "set", "refs": ["TestAxisA", "TestAxisB"]},
        }
    ],
    "entities": {"recipient": [_RECIPIENT]},
    "requested_window": {"kind": "all"},
}


def _graph() -> FakeMintGraphReader:
    return FakeMintGraphReader(
        arcs={
            _MEMBER_A: {**_MEMBER_ARCS, "testAxis": ("TestAxisA",)},
            _MEMBER_B: {**_MEMBER_ARCS, "testAxis": ("TestAxisB",)},
        },
        labels={"OECD_DAC2A": "OECD DAC2a", _RECIPIENT: "Kenya"},
    )


def _sdmx_transport() -> httpx.MockTransport:
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            text=_CSV_BODY,
            headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"},
        )
    )


def _coverage_service(
    *, stat_vars: tuple[str, ...] = (_MEMBER_A, _MEMBER_B), unit: str = _UNIT
) -> FakeCoverageService:
    """Builds a one-facet index matching `_CSV_BODY` for 2020.

    `unit` overrides the observed unit for converted-base fixtures.
    """
    index = build_coverage_index(
        [(stat_var, _FACET_ID, ABSENT_ENTITY, _RECIPIENT, [2020]) for stat_var in stat_vars],
        role_names={
            stat_var: RoleNames(donor=None, recipient="recipient") for stat_var in stat_vars
        },
        facet_metadata={
            _FACET_ID: FacetMetadata(
                provenance_id=_PROVENANCE, measurement_method=_MEASUREMENT_METHOD, unit=unit
            )
        },
    )
    return FakeCoverageService(index)


def _code_index() -> CodeIndex:
    return CodeIndex(
        stamp=IndexStamp(
            graph_endpoint="https://fixture.example.org",
            code_counts={"testAxis": 2},
            statvar_shape_counts={},
            content_hash="sha256:fixture",
        ),
        declarations=(
            CodeSystemDeclaration(
                code_system="testAxis",
                hierarchical=False,
                disjoint_from_children=False,
                summable=True,
                absent_reading="not_declared",
                plain_name="test axis",
            ),
        ),
        # `dfo_data_tools.indexes.code_index.views.members`'s index-backed described-arm enumeration
        # (`dfo_apis.datasets.identities.adapter._resolve_index_members`) matches a posted
        # identity's own slot refs -- always bare dcids, `dfo_spec_kit`'s
        # own identity grammar refuses a `dcid:`-prefixed one outright --
        # directly against `StatVarRow.constraint_properties` values, with
        # no prefix translation in between (mirrors
        # `tests.apis.datasets.identities.test_resolve_definition_members_index`'s own
        # fixtures). `CodeRow.dcid` matches that same bare form so decode
        # can look up each value's own label.
        codes=(
            CodeRow(
                dcid="TestAxisA",
                code_system="testAxis",
                code="A",
                label="Axis value A",
                synonyms=(),
                parent=None,
            ),
            CodeRow(
                dcid="TestAxisB",
                code_system="testAxis",
                code="B",
                label="Axis value B",
                synonyms=(),
                parent=None,
            ),
        ),
        statvars=(
            StatVarRow(
                dcid=_MEMBER_A,
                population_type="DevelopmentFinance",
                measured_property="amount",
                stat_type=None,
                measurement_qualifier=None,
                measurement_denominator=None,
                observation_properties=("recipient",),
                constraint_properties={"testAxis": "TestAxisA"},
                datasets=("OECD_DAC2A",),
            ),
            StatVarRow(
                dcid=_MEMBER_B,
                population_type="DevelopmentFinance",
                measured_property="amount",
                stat_type=None,
                measurement_qualifier=None,
                measurement_denominator=None,
                observation_properties=("recipient",),
                constraint_properties={"testAxis": "TestAxisB"},
                datasets=("OECD_DAC2A",),
            ),
        ),
    )


def _code_index_no_summable_axis() -> CodeIndex:
    """Copies `_code_index`'s members with zero summable declarations, so groupby has an empty
    collapse set.
    """
    base = _code_index()
    return CodeIndex(
        stamp=base.stamp,
        declarations=(),
        codes=base.codes,
        statvars=base.statvars,
    )


def _spec_id_and_sidecar(*, window: dict | None = None) -> tuple[str, dict]:
    """`_IDENTITY`'s spec id and sidecar, its `requested_window` replaced by `window`."""
    identity = _IDENTITY if window is None else {**_IDENTITY, "requested_window": window}
    recomputed = recompute_identity(identity)
    return recomputed.spec_id, {
        "schema_version": 1,
        "spec_id": recomputed.spec_id,
        "identity": identity,
    }


_ALL_WITH_PARTIAL = {"kind": "all", "include": ["partial"]}


_SOLE_IDENTITY = {
    **_IDENTITY,
    "slots": [{"property": "testAxis", "binding": {"state": "set", "refs": ["TestAxisA"]}}],
}


def _spec_id_and_sidecar_sole_member() -> tuple[str, dict]:
    recomputed = recompute_identity(_SOLE_IDENTITY)
    return recomputed.spec_id, {
        "schema_version": 1,
        "spec_id": recomputed.spec_id,
        "identity": _SOLE_IDENTITY,
    }


def _sole_member_sdmx_transport() -> httpx.MockTransport:
    body = (
        _CSV_HEADER + f"dataflow,DC:DF_OBS(1.0.0),I,{_MEMBER_A},{_RECIPIENT},USD,GrantEquivalent,"
        f"NotApplicable,OECD_DAC2A,2020,1000,,facet1\r\n"
    )
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )
    )


_LEDGER = "dataset/Ledger"


_NORTH = "provenance/LedgerNorth"


_SOUTH = "provenance/LedgerSouth"


_SOLO = "dataset/Solo"


_SOLO_MEMBER = "provenance/SoloMember"


_EAST = "provenance/LedgerEast"


_WEST = "provenance/LedgerWest"


_MEMBERS = (_NORTH, _SOUTH, _SOLO_MEMBER)


_FACETS_BY_MEMBER = {
    _NORTH: "facetNorth",
    _SOUTH: "facetSouth",
    _SOLO_MEMBER: "facetSolo",
    _EAST: "facetEast",
    _WEST: "facetWest",
}


_LEDGER_PUBLISHER = "dc/s/LedgerPublisher"


_SECOND_RECIPIENT = "country/UGA"


_THIRD_RECIPIENT = "country/TZA"


_RECIPIENT_LABELS = {_RECIPIENT: "Kenya", _SECOND_RECIPIENT: "Uganda", _THIRD_RECIPIENT: "Tanzania"}


@dataclass(frozen=True)
class _Declared:
    """A declared dataset and its 2020 rows, each a StatVar, the member provenance filing it,
    the recipient it is filed at, and its value. `overlapping` is the dataset's
    `members_report_overlapping_accounts`."""

    dataset: str
    rows: tuple[tuple[str, str, str, int], ...]
    overlapping: bool = True

    @property
    def members(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(provenance for _, provenance, _, _ in self.rows))

    @property
    def recipients(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(recipient for _, _, recipient, _ in self.rows))


def _filed(dataset: str, filed_a: str, filed_b: str) -> _Declared:
    """`dataset` whose `filed_a` files `_MEMBER_A` (1000) and `filed_b` `_MEMBER_B` (500), both
    at `_RECIPIENT`."""
    return _Declared(
        dataset, ((_MEMBER_A, filed_a, _RECIPIENT, 1000), (_MEMBER_B, filed_b, _RECIPIENT, 500))
    )


_TWO_MEMBERS = _filed(_LEDGER, _NORTH, _SOUTH)


_ONE_MEMBER = _filed(_SOLO, _SOLO_MEMBER, _SOLO_MEMBER)


_SPLIT = _Declared(
    _LEDGER, ((_MEMBER_A, _NORTH, _RECIPIENT, 1000), (_MEMBER_A, _SOUTH, _SECOND_RECIPIENT, 400))
)


_APART = _Declared(
    _LEDGER, ((_MEMBER_A, _NORTH, _RECIPIENT, 1000), (_MEMBER_B, _SOUTH, _SECOND_RECIPIENT, 500))
)


_APART_SOLO = _Declared(
    _SOLO,
    (
        (_MEMBER_A, _SOLO_MEMBER, _RECIPIENT, 1000),
        (_MEMBER_B, _SOLO_MEMBER, _SECOND_RECIPIENT, 500),
    ),
)


_FOUR = _Declared(
    _LEDGER,
    (
        (_MEMBER_A, _NORTH, _RECIPIENT, 1000),
        (_MEMBER_B, _SOUTH, _RECIPIENT, 500),
        (_MEMBER_A, _EAST, _SECOND_RECIPIENT, 300),
        (_MEMBER_B, _WEST, _THIRD_RECIPIENT, 200),
    ),
)


def _ledger_code_index(
    declared: _Declared = _TWO_MEMBERS, *, absent_zero: bool = False
) -> CodeIndex:
    base = _code_index()
    return CodeIndex(
        stamp=base.stamp,
        declarations=tuple(base.declarations.values()),
        codes=base.codes,
        statvars=tuple(replace(row, datasets=(declared.dataset,)) for row in base.statvars),
        datasets=(
            DatasetDeclaration(
                id=declared.dataset,
                label=declared.dataset.removeprefix("dataset/"),
                description="A test register filed by publisher.",
                opt_in=False,
                absent_observation="zero" if absent_zero else "unknown",
                account="provider",
                rank=0,
                members_report_overlapping_accounts=declared.overlapping,
            ),
        ),
        dataset_members={declared.dataset: declared.members},
    )


def _ledger_graph(
    *, dataset_refreshed: str | None = None, declared: _Declared = _TWO_MEMBERS
) -> FakeMintGraphReader:
    """The members' arcs, and each member provenance's refresh date, the later member newer.
    The Dataset node states `dataset_refreshed` as its own when given."""
    graph = _graph()
    label = declared.dataset.removeprefix("dataset/")
    return FakeMintGraphReader(
        arcs={
            **{member: graph._arcs[member] for member in (_MEMBER_A, _MEMBER_B)},
            declared.dataset: {
                "typeOf": ("Dataset",),
                "name": (label,),
                **({"lastDataRefreshDate": (dataset_refreshed,)} if dataset_refreshed else {}),
            },
            **{
                member: {
                    "typeOf": ("Provenance",),
                    "isPartOf": (declared.dataset,),
                    "lastDataRefreshDate": (refreshed,),
                }
                for member, refreshed in zip(
                    declared.members,
                    ("2026-03-01", "2026-05-01", "2026-05-02", "2026-05-03"),
                    strict=False,
                )
            },
        },
        labels={declared.dataset: label, **_RECIPIENT_LABELS},
    )


def _ledger_sdmx_transport(declared: _Declared = _TWO_MEMBERS) -> httpx.MockTransport:
    body = _CSV_HEADER + "".join(
        f"dataflow,DC:DF_OBS(1.0.0),I,{member},{recipient},USD,GrantEquivalent,"
        f"NotApplicable,{provenance},2020,{value},,{_FACETS_BY_MEMBER[provenance]}\r\n"
        for member, provenance, recipient, value in declared.rows
    )
    return httpx.MockTransport(
        lambda request: httpx.Response(
            200, text=body, headers={"content-type": "application/vnd.sdmx.data+csv;version=2.0.0"}
        )
    )


def _ledger_coverage_service(
    declared: _Declared = _TWO_MEMBERS, *, years: Mapping[str, Sequence[int]] | None = None
) -> FakeCoverageService:
    """Each of `declared`'s rows as a series its member provenance files in 2020, or in the
    years `years` gives for that StatVar."""
    index = build_coverage_index(
        [
            (
                member,
                _FACETS_BY_MEMBER[provenance],
                ABSENT_ENTITY,
                recipient,
                (years or {}).get(member, [2020]),
            )
            for member, provenance, recipient, _value in declared.rows
        ],
        role_names={
            member: RoleNames(donor=None, recipient="recipient")
            for member in (_MEMBER_A, _MEMBER_B)
        },
        facet_metadata={
            _FACETS_BY_MEMBER[provenance]: FacetMetadata(
                provenance_id=provenance,
                measurement_method=_MEASUREMENT_METHOD,
                unit=_UNIT,
                observation_period="P1Y",
            )
            for provenance in declared.members
        },
    )
    return FakeCoverageService(index)


def _ledger_spec(
    pin: dict | None = None, *, recipients: Sequence[str] = (_RECIPIENT,)
) -> tuple[str, dict]:
    """The Ledger identity binding `recipients`, its provenance pinned to `pin` when given."""
    identity = {**_IDENTITY, "entities": {"recipient": list(recipients)}}
    if pin is not None:
        identity["facets"] = {"provenance": pin}
    recomputed = recompute_identity(identity)
    return recomputed.spec_id, {
        "schema_version": 1,
        "spec_id": recomputed.spec_id,
        "identity": identity,
    }
