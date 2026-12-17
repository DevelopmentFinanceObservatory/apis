"""A donor-side residual, such as IDS's unidentified creditors, that a donor role binds beside
a group's members is no member of the group, as a recipient-side residual is on a recipient
role (`scope.region.is_residual` on the role's axis). Each reader of the residuals a role
binds reads them on that role's axis: the departures, the spec's named groups and a
resubmit's posted groups."""

from __future__ import annotations

from typing import Any

import pytest

from dfo_apis.search.models.doors.request import ResubmitIdentityPayload
from dfo_apis.search.models.spec.spec_id import build_spec_identity
from dfo_apis.search.models.terms.entity import EntityGroup, ResolvedEntity
from dfo_apis.search.resolve.grounding import resubmit_request
from dfo_apis.search.resolve.grounding.resubmit_request import resubmit_named_groups
from dfo_apis.search.resolve.records.spec import spec_build, spec_parts
from dfo_apis.search.resolve.records.spec.spec_build import NamedGroup
from dfo_apis.search.retrieval.units import departures
from dfo_data_tools.indexes.code_index.model.types import PartyRow
from tests.apis.search.retrieval.units.test_departures import served_spec
from tests.apis.search.support._base_identity import DECLARING_SHAPE, origin_entity
from tests.fixtures import FakeGraph

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
    "_residual_indexed",
)


_RESIDUAL = PartyRow(
    dcid="IDSUnidentifiedCreditors",
    kind="residual",
    party_class="residual",
    label="Creditors, unidentified",
    published=(("provenance/WorldBankIDS", "origin"),),
)
_MEMBERS = ("country/FRA", "country/USA")
_BOUND = frozenset({*_MEMBERS, _RESIDUAL.dcid})


class _WithResidual:
    """The served code index with `_RESIDUAL` among its party rows."""

    def __init__(self, index: Any) -> None:
        self._index = index
        self.parties = {**index.parties, _RESIDUAL.dcid: _RESIDUAL}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._index, name)


@pytest.fixture
def _residual_indexed(monkeypatch: pytest.MonkeyPatch) -> None:
    index = _WithResidual(departures.get_index())
    for module in (departures, spec_build, spec_parts, resubmit_request):
        monkeypatch.setattr(module, "get_index", lambda: index)


def test_the_departures_count_a_donor_role_s_members_and_name_its_residual_apart() -> None:
    spec = served_spec()
    entities = [
        ResolvedEntity(ref=dcid, label=dcid, role="origin") for dcid in (*_MEMBERS, _RESIDUAL.dcid)
    ]
    spec = spec.model_copy(
        update={"resolved": spec.resolved.model_copy(update={"entities": entities})}
    )

    assert departures.role_members(spec, "origin") == list(_MEMBERS)
    assert departures.residuals_bound(spec, "origin") == ("Creditors, unidentified",)


def test_a_donor_role_binding_a_group_s_members_and_a_residual_is_that_group() -> None:
    group = NamedGroup(label="Paris Club", dcid=None, member_dcids=frozenset(_MEMBERS))

    assert spec_parts._role_group([group], "origin", set(_BOUND)) is group


def test_a_resubmit_keeps_a_donor_group_whose_role_binds_a_residual_beside_its_members(
    declare_regions,
) -> None:
    declare_regions({"donorRegion": _MEMBERS})
    _spec_id, identity = build_spec_identity(
        DECLARING_SHAPE,
        [],
        entities=[origin_entity(dcid) for dcid in sorted(_BOUND)],
        open_roles=(),
    )
    payload = ResubmitIdentityPayload(
        identity=identity,
        entity_groups={"origin": EntityGroup(ref="donorRegion", label="Donors")},
    )

    named = resubmit_named_groups(payload, graph=FakeGraph(), deadline=None)

    assert [(group.dcid, group.member_dcids) for group in named] == [
        ("donorRegion", frozenset(_MEMBERS))
    ]
