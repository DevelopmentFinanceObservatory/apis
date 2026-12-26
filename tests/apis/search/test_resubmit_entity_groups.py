"""A resubmit keeps a named group posted beside the identity only when it posts a dcid whose
graph members are the role's entities, under the graph's label for the node. A group naming
no graph node drops, and so does a group on a role the identity leaves unbound."""

from __future__ import annotations

import asyncio
import logging

import pytest
from pydantic import ValidationError

from dfo_apis.search.models.parts.asked import (
    AskedSet,
)
from dfo_apis.search.models.request import (
    DatasetResubmitInput,
    ResolveRequest,
    ResubmitCandidate,
    ResubmitCandidatesEntry,
    ResubmitIdentityEntry,
    ResubmitIdentityPayload,
)
from dfo_apis.search.models.spec.spec_id import build_spec_identity
from dfo_apis.search.models.terms.entity import (
    EntityGroup,
)
from dfo_apis.search.models.terms.grammar import (
    RequestedWindow,
)
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
)
from dfo_apis.search.runtime.errors import GraphInfraError
from dfo_data_tools.indexes.entity_resolution.types import Entity, Group
from search.engine.region.pipeline import resolve_variable
from search.engine.region.resubmit import resolve_spec_resubmit
from search.engine.region.resubmit_request import confirmed_named_sets, resubmit_named_groups
from tests.apis.search.support._base_identity import (
    DECLARING_SHAPE,
    PERSON_COUNT_SHAPE,
    destination_entity,
    origin_entity,
    subject_entity,
)
from tests.apis.search.support._binders import elected_reply
from tests.apis.search.support._fake_coverage import empty_coverage_snapshot
from tests.apis.search.support._fake_sdmx import FakeSdmxClient
from tests.apis.search.support._harness import offline_resolve, walk_options
from tests.fixtures import FakeGraph, make_resolver

pytestmark = pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)


_SV = "Count_Person"
TRIANGLE = ("country/GTM", "country/HND", "country/SLV")
_GROUP = EntityGroup(ref=None, label="Northern Triangle countries")
NODE = "NorthernTriangle"

_NODES: dict = {
    _SV: {
        "label": "Count Person",
        "type": "StatisticalVariable",
        "arcs": {
            "typeOf": {"nodes": [{"dcid": "StatisticalVariable"}]},
            "name": {"nodes": [{"value": "Count Person"}]},
            "populationType": {"nodes": [{"dcid": "Person"}]},
            "measuredProperty": {"nodes": [{"dcid": "count"}]},
            "statType": {"nodes": [{"dcid": "measuredValue"}]},
        },
    },
    "country/GTM": {"label": "Guatemala", "type": "Country"},
    "country/SLV": {"label": "El Salvador", "type": "Country"},
    "country/HND": {"label": "Honduras", "type": "Country"},
    NODE: {"label": "Northern Triangle"},
}


def nodes(contained: tuple[str, ...]) -> dict:
    """`_NODES` with each of `contained` placed in the group's node."""
    arcs = {"containedInPlace": {"nodes": [{"dcid": NODE}]}}
    return {
        dcid: {**node, "arcs": arcs} if dcid in contained else node for dcid, node in _NODES.items()
    }


OBS = {
    f"{_SV}|{dcid}": [
        {
            "earliestDate": "2020",
            "latestDate": "2020",
            "obsCount": 1,
            "provenanceId": "dc/base/WorldDevelopmentIndicators",
        }
    ]
    for dcid in TRIANGLE
}


def group_identity(
    dcids: tuple[str, ...], requested_window: RequestedWindow | None = None
) -> tuple[str, BaseIdentity]:
    return build_spec_identity(
        PERSON_COUNT_SHAPE,
        [],
        identity_version="spec1",
        entities=[subject_entity(dcid) for dcid in dcids],
        open_roles=(),
        requested_window=requested_window,
    )


def _resubmit(
    posted_dcids: tuple[str, ...],
    group: EntityGroup = _GROUP,
    contained: tuple[str, ...] = (),
    role: str = "observationAbout",
):
    """Resubmit the identity binding `posted_dcids` with `group` posted beside it on `role`."""
    _spec_id, identity = group_identity(posted_dcids)
    graph = FakeGraph(nodes=nodes(contained), obs=OBS)
    return resolve_spec_resubmit(
        identity_version="spec1",
        inp=ResubmitIdentityPayload(identity=identity, entity_groups={role: group}),
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph),
    )


def test_a_group_naming_no_graph_node_drops(caplog):
    with caplog.at_level(logging.INFO, logger="search.engine.region.resubmit_request"):
        region = _resubmit(TRIANGLE)

    assert region.status == "definite"
    spec = region.specs[0]
    assert spec.spec_id == group_identity(TRIANGLE)[0]
    assert {entity.ref for entity in spec.resolved.entities} == set(TRIANGLE)
    assert spec.resolved.entity_groups is None
    assert "it names no graph node" in caplog.text


@pytest.mark.parametrize(
    ("role", "contained", "kept", "logged"),
    [
        (
            "observationAbout",
            TRIANGLE,
            EntityGroup(ref=NODE, label="Northern Triangle"),
            None,
        ),
        (
            "observationAbout",
            TRIANGLE[:2],
            None,
            "dropped group NorthernTriangle on role observationAbout: members differ",
        ),
        ("origin", TRIANGLE, None, "dropped 1 group on role origin"),
    ],
    ids=["graph_members_match", "graph_members_differ", "role_unbound"],
)
def test_a_group_posting_a_dcid_is_checked_and_labelled_by_the_graph(
    role, contained, kept, logged, caplog
):
    """The posted label is ignored for the graph's label of the node, and a node whose graph
    members are not the role's entities drops the group, so the role reads as its members.
    A group on a role the identity binds no entity on drops the same way and the resubmit
    still answers. A dropped group is logged with the reason."""
    with caplog.at_level(logging.INFO, logger="search.engine.region.resubmit_request"):
        region = _resubmit(TRIANGLE, EntityGroup(ref=NODE, label="Tampered label"), contained, role)

    assert region.status == "definite"
    spec = region.specs[0]
    assert {entity.ref for entity in spec.resolved.entities} == set(TRIANGLE)
    expected = {"observationAbout": kept} if kept is not None else None
    assert spec.resolved.entity_groups == expected
    assert (logged in caplog.text) if logged else "resubmit dropped" not in caplog.text


_EU_NODE = "EuropeanUnion"
# The group registry confirms a resubmitted group by its members, so these are the EU's 27.
_EU_MEMBERS = tuple(
    f"country/{iso}"
    for iso in [
        "AUT",
        "BEL",
        "BGR",
        "CYP",
        "CZE",
        "DEU",
        "DNK",
        "ESP",
        "EST",
        "FIN",
        "FRA",
        "GRC",
        "HRV",
        "HUN",
        "IRL",
        "ITA",
        "LTU",
        "LUX",
        "LVA",
        "MLT",
        "NLD",
        "POL",
        "PRT",
        "ROU",
        "SVK",
        "SVN",
        "SWE",
    ]
)


class _ElectSoleShape:
    """Elects the sole shape without a recorded LLM response."""

    async def generate_structured(self, *, prompt, system, schema):
        assert schema.__name__ == "_UniversalBindOutput"
        return elected_reply(0, also_plausible=None), None


def _eu_graph() -> FakeGraph:
    """A group with its own typed graph node and 27 members placed directly in it, two of
    which hold data."""
    contained = {"containedInPlace": {"nodes": [{"dcid": _EU_NODE}]}}
    return FakeGraph(
        nodes={
            _SV: _NODES[_SV],
            _EU_NODE: {"label": "European Union", "type": "ContinentalUnion"},
            **{
                dcid: {"label": f"Member {dcid[-2:]}", "type": "Country", "arcs": contained}
                for dcid in _EU_MEMBERS
            },
        },
        obs={f"{_SV}|{dcid}": OBS[f"{_SV}|country/GTM"] for dcid in _EU_MEMBERS[:2]},
        detect={"population": {"svs": [_SV], "entities": []}},
        resolve={},
    )


def test_a_first_answers_27_member_group_identity_resubmits_with_its_group():
    """A first answer binds the European Union's 27 members under its group. The identity it
    serves, posted back with that group, answers with the same `spec_id` and serves the
    same group: its dcid, the graph's label and the graph type of its node."""
    graph = _eu_graph()
    group = Group(
        members=tuple(
            Entity(dcid=dcid, name=f"Member {dcid[-2:]}", kind="country", graph_types=("Country",))
            for dcid in _EU_MEMBERS
        ),
        entity=Entity(
            dcid=_EU_NODE,
            name="European Union",
            kind="aggregate",
            graph_types=("ContinentalUnion",),
        ),
    )
    first = asyncio.run(
        resolve_variable(
            "population",
            identity_version="spec1",
            entities=["European Union"],
            date_request=None,
            detect_query="population",
            role_query="population European Union",
            pac=True,
            graph=graph,
            resolver=make_resolver(graph),
            llm=_ElectSoleShape(),
            base_timing={},
            pre_resolved={"European Union": group},
            sdmx=FakeSdmxClient(observations={}, availability={}),
            coverage=empty_coverage_snapshot(),
        )
    )
    assert first.status == "definite", first
    (served,) = first.specs
    assert served.definition.identity.entities == {"observationAbout": list(_EU_MEMBERS)}
    assert served.resolved.entity_groups == {
        "observationAbout": EntityGroup(
            ref=_EU_NODE, label="European Union", entity_type="ContinentalUnion"
        )
    }

    region = resolve_spec_resubmit(
        identity_version="spec1",
        inp=ResubmitIdentityPayload(
            identity=served.definition.identity, entity_groups=served.resolved.entity_groups
        ),
        graph=graph,
        sdmx=FakeSdmxClient(observations={}, availability={}),
        coverage=empty_coverage_snapshot(),
        options=walk_options(graph),
    )

    assert region.status == "definite", region
    (spec,) = region.specs
    assert spec.spec_id == served.spec_id
    assert spec.resolved.entity_groups == served.resolved.entity_groups
    assert spec.resolved.coverage == served.resolved.coverage


CONFIRMED = {"observationAbout": EntityGroup(ref=NODE, label="Northern Triangle")}


def _resolve_entry(entry: ResubmitIdentityEntry | ResubmitCandidatesEntry):
    """The one part a resubmit of `entry` answers, over a graph that places every triangle
    country in the group's node."""
    response = offline_resolve(
        ResolveRequest(input=DatasetResubmitInput(entries=[entry])),
        graph=FakeGraph(nodes=nodes(TRIANGLE), obs=OBS),
        sdmx=FakeSdmxClient(observations={}, availability={}),
    )
    (part,) = response.parts
    return part


def test_a_group_posted_beside_an_identity_entry_reaches_the_answer():
    """The served group carries the graph's label and type, whatever the posted group says."""
    spec_id, identity = group_identity(TRIANGLE)
    posted = EntityGroup(ref=NODE, label="posted", entity_type="PostedType")

    part = _resolve_entry(
        ResubmitIdentityEntry(
            variable_text="population",
            identity=identity,
            entity_groups={"observationAbout": posted},
        )
    )

    assert part.spec.spec_id == spec_id
    assert part.spec.resolved.entity_groups == CONFIRMED


def test_a_candidate_serves_only_the_group_posted_beside_its_own_identity():
    """Both candidates bind the group's members, so the graph would confirm the group for
    either. The candidate posting it serves it on `resolved.entity_groups`, and the
    candidate posting none serves none."""
    grouped_id, grouped = group_identity(TRIANGLE)
    bare_id, bare = group_identity(TRIANGLE, "latest")

    part = _resolve_entry(
        ResubmitCandidatesEntry(
            variable_text="population",
            ordering="broadest_first",
            truncated=False,
            candidates=[
                ResubmitCandidate(
                    identity=grouped,
                    entity_groups={"observationAbout": EntityGroup(ref=NODE, label="posted")},
                ),
                ResubmitCandidate(identity=bare),
            ],
        )
    )

    assert [(spec.spec_id, spec.resolved.entity_groups) for spec in part.candidates.specs] == [
        (grouped_id, CONFIRMED),
        (bare_id, None),
    ]


@pytest.mark.parametrize(
    "model", [ResubmitIdentityPayload, ResubmitIdentityEntry, ResubmitCandidate]
)
def test_the_request_models_refuse_a_group_on_no_entity_role(model):
    """A group's key is one of the three entity role keys, so any other name fails
    validation on every model that carries the field."""
    document = {
        "variable_text": "population",
        "identity": group_identity(TRIANGLE)[1].model_dump(mode="json", exclude_none=True),
        "entity_groups": {"creditor": {"label": "Paris Club"}},
    }
    fields = {name: document[name] for name in model.model_fields if name in document}

    with pytest.raises(ValidationError) as exc_info:
        model.model_validate(fields)

    assert {error["loc"][0] for error in exc_info.value.errors()} == {"entity_groups"}


_AFRICA_MEMBERS = ("country/KEN", "country/NGA")
_AFRICA_GRAPH = FakeGraph(
    nodes={
        "africa": {"label": "Africa"},
        **{
            dcid: {"label": dcid, "arcs": {"containedInPlace": {"nodes": [{"dcid": "africa"}]}}}
            for dcid in _AFRICA_MEMBERS
        },
    }
)


_ROLE_ENTITIES = {
    "destination": (DECLARING_SHAPE, destination_entity),
    "origin": (DECLARING_SHAPE, origin_entity),
    "observationAbout": (PERSON_COUNT_SHAPE, subject_entity),
}


@pytest.mark.parametrize(
    ("role", "group", "role_entities", "kept"),
    [
        pytest.param(
            "destination",
            EntityGroup(ref="africa", label="Africa"),
            ("DACAfrica",),
            ("africa", "Africa (DAC)", "DACAfrica"),
            id="a-region-bound-as-its-total",
        ),
        pytest.param(
            "origin",
            EntityGroup(label="G7"),
            ("GroupOfSeven",),
            (None, "Group of Seven", "GroupOfSeven"),
            id="a-resolver-group-bound-as-its-total",
        ),
        pytest.param(
            "origin",
            EntityGroup(label="Posted", group_id="groups/OECD.DAC", total="DACCountriesTotal"),
            ("DACCountriesTotal",),
            (None, "DAC countries", "DACCountriesTotal"),
            id="a-posted-label-of-a-group-bound-as-its-total",
        ),
        pytest.param(
            "origin",
            EntityGroup(ref="GroupOfSeven", label="G7"),
            ("GroupOfSeven",),
            ("GroupOfSeven", "Group of Seven", "GroupOfSeven"),
            id="a-resolver-id-bound-as-its-total",
        ),
        pytest.param(
            "destination",
            EntityGroup(ref="africa", label="Africa"),
            _AFRICA_MEMBERS,
            ("africa", "Africa", None),
            id="a-region-bound-as-its-members",
        ),
        pytest.param(
            "destination",
            EntityGroup(ref="africa", label="Africa"),
            ("DACAmerica",),
            None,
            id="another-groups-total-bound",
        ),
        pytest.param(
            "destination",
            EntityGroup(label="Ally"),
            ("DACAllRecipients",),
            None,
            id="a-total-holding-no-group-bound",
        ),
        pytest.param(
            "destination",
            EntityGroup(ref="africa", label="Africa", total="DACAfrica"),
            ("DACAfrica",),
            ("africa", "Africa (DAC)", "DACAfrica"),
            id="a-posted-total",
        ),
        pytest.param(
            "origin",
            EntityGroup(label="G7", total="GroupOfSeven"),
            ("GroupOfSeven",),
            (None, "Group of Seven", "GroupOfSeven"),
            id="a-posted-resolver-groups-total",
        ),
        pytest.param(
            "destination",
            EntityGroup(ref="asia", label="Asia", total="DACAfrica"),
            ("DACAfrica",),
            None,
            id="a-posted-total-of-another-group",
        ),
        pytest.param(
            "destination",
            EntityGroup(ref="africa", label="Africa", total="DACAfrica"),
            ("DACAfrica", "country/KEN"),
            None,
            id="a-posted-total-beside-a-place",
        ),
        pytest.param(
            "destination",
            EntityGroup(ref="africa", label="Africa", total="DACAfrica"),
            _AFRICA_MEMBERS,
            None,
            id="a-posted-total-the-role-does-not-bind",
        ),
        pytest.param(
            "destination",
            EntityGroup(label="Ally", total="DACAllRecipients"),
            ("DACAllRecipients",),
            None,
            id="a-posted-total-holding-no-group",
        ),
        pytest.param(
            "destination",
            EntityGroup(label="G7"),
            ("GroupOfSeven",),
            None,
            id="a-total-off-its-flow-axis",
        ),
        pytest.param(
            "observationAbout",
            EntityGroup(label="G7"),
            ("GroupOfSeven",),
            None,
            id="a-total-on-a-subject-role",
        ),
        pytest.param(
            "observationAbout",
            EntityGroup(label="G7", total="GroupOfSeven"),
            ("GroupOfSeven",),
            None,
            id="a-posted-total-on-a-subject-role",
        ),
    ],
)
def test_a_group_on_a_role_bound_to_its_total_is_read_as_that_total(
    role, group, role_entities, kept, declare_regions
):
    """A role binding the one party the code index declares the group's total, on a flow axis
    the code index publishes it on, keeps the group with that `total` under the total's
    label, whether or not the client posts it and whatever label it posts, so a resubmit of
    a served group's label and dcid alone gets it back. A
    role binding members reads the group as its members, and a total of another group, or
    none, drops it, as does a total on another axis or on a subject role (`Count_Person`
    about the G7)."""
    declare_regions({"africa": _AFRICA_MEMBERS})
    shape, entity = _ROLE_ENTITIES[role]
    _spec_id, identity = build_spec_identity(
        shape,
        [],
        identity_version="spec1",
        entities=[entity(dcid) for dcid in role_entities],
        open_roles=(),
    )
    payload = ResubmitIdentityPayload(identity=identity, entity_groups={role: group})

    named = resubmit_named_groups(payload, graph=_AFRICA_GRAPH, deadline=None)

    expected = [] if kept is None else [(*kept, frozenset(role_entities))]
    assert [(g.dcid, g.label, g.total, g.member_dcids) for g in named] == expected


class _LabelsFail(FakeGraph):
    """`_AFRICA_GRAPH`'s nodes, whose label read fails, quoting its ids. Records each read."""

    def __init__(self) -> None:
        super().__init__(nodes=_AFRICA_GRAPH._nodes)
        self.label_reads: list[list[str]] = []

    def node_labels_batch(self, dcids):
        self.label_reads.append(list(dcids))
        raise GraphInfraError(f"no labels for {dcids}")


@pytest.mark.parametrize(
    ("role_entities", "kept", "label_reads"),
    [
        pytest.param(("DACAfrica",), [("africa", "Africa (DAC)", "DACAfrica")], [], id="total"),
        pytest.param(_AFRICA_MEMBERS, [], [["africa"]], id="members"),
    ],
)
def test_a_lost_label_read_keeps_a_group_read_as_its_total(
    role_entities, kept, label_reads, declare_regions, caplog
):
    """A group read as its total takes the total's label, so its dcid stays out of the label
    read and a lost label read keeps it. A group read as its members needs the graph's
    label, and the lost read drops it, logged without the id it did not confirm."""
    declare_regions({"africa": _AFRICA_MEMBERS})
    shape, entity = _ROLE_ENTITIES["destination"]
    _spec_id, identity = build_spec_identity(
        shape,
        [],
        identity_version="spec1",
        entities=[entity(dcid) for dcid in role_entities],
        open_roles=(),
    )
    payload = ResubmitIdentityPayload(
        identity=identity,
        entity_groups={"destination": EntityGroup(ref="africa", label="Posted")},
    )
    graph = _LabelsFail()

    named = resubmit_named_groups(payload, graph=graph, deadline=None)

    assert [(g.dcid, g.label, g.total) for g in named] == kept
    assert graph.label_reads == label_reads
    assert "africa" not in caplog.text


def test_a_node_the_graph_gives_no_label_keeps_the_posted_label_on_both_doors(declare_regions):
    """A group posted beside the identity and a set posted in the question record, both on a
    node the graph gives no label, keep the posted label: the first answer named the node
    by the question's words, which nothing else holds."""
    declare_regions({"africa": _AFRICA_MEMBERS})
    graph = FakeGraph(nodes={**_AFRICA_GRAPH._nodes, "africa": {}})
    posted = EntityGroup(ref="africa", label="the continent")
    shape, entity = _ROLE_ENTITIES["destination"]
    _spec_id, identity = build_spec_identity(
        shape,
        [],
        identity_version="spec1",
        entities=[entity(dcid) for dcid in _AFRICA_MEMBERS],
        open_roles=(),
    )
    payload = ResubmitIdentityPayload(identity=identity, entity_groups={"destination": posted})
    recorded = AskedSet(role="destination", group=posted, members=list(_AFRICA_MEMBERS))

    (group,) = resubmit_named_groups(payload, graph=graph, deadline=None)
    (item,) = confirmed_named_sets([recorded], graph=graph, deadline=None)

    assert (group.dcid, group.label) == ("africa", "the continent")
    assert item is not None
    assert (item.group.ref, item.group.label) == ("africa", "the continent")


_TYPED = "callerTypedThisText"


@pytest.mark.parametrize(
    ("role", "group"),
    [
        pytest.param(
            "observationAbout",
            EntityGroup(label=_TYPED, whole_of=["official"], total=_TYPED),
            id="whole",
        ),
        pytest.param("origin", EntityGroup(ref=_TYPED, label=_TYPED), id="unbound-role"),
        pytest.param("observationAbout", EntityGroup(label=_TYPED, total=_TYPED), id="total"),
        pytest.param("observationAbout", EntityGroup(label=_TYPED), id="no-node"),
        pytest.param("observationAbout", EntityGroup(ref=_TYPED, label=_TYPED), id="unknown-node"),
    ],
)
def test_a_dropped_group_logs_its_role_without_the_callers_text(role, group, caplog):
    caplog.set_level(logging.DEBUG)
    shape, entity = _ROLE_ENTITIES["observationAbout"]
    _spec_id, identity = build_spec_identity(
        shape,
        [],
        identity_version="spec1",
        entities=[entity(dcid) for dcid in TRIANGLE],
        open_roles=(),
    )
    payload = ResubmitIdentityPayload(identity=identity, entity_groups={role: group})

    assert resubmit_named_groups(payload, graph=FakeGraph(nodes=_NODES), deadline=None) == ()

    (record,) = [r for r in caplog.records if r.name == resubmit_named_groups.__module__]
    assert role in record.getMessage()
    assert _TYPED not in caplog.text


@pytest.mark.parametrize(
    "group",
    [
        pytest.param(EntityGroup(label=_TYPED), id="no-node"),
        pytest.param(EntityGroup(ref=_TYPED, label=_TYPED), id="unknown-node"),
        pytest.param(EntityGroup(group_id=_TYPED, label=_TYPED), id="unknown-group-id"),
    ],
)
def test_a_dropped_set_logs_without_the_callers_text(group, caplog):
    caplog.set_level(logging.DEBUG)
    recorded = AskedSet(role="observationAbout", group=group, members=list(TRIANGLE))

    graph = FakeGraph(nodes=_NODES)
    assert confirmed_named_sets([recorded], graph=graph, deadline=None) == [None]

    assert [r.name for r in caplog.records].count(confirmed_named_sets.__module__) == 1
    assert _TYPED not in caplog.text


@pytest.mark.parametrize("ref", [NODE, _TYPED], ids=["graph-node", "unknown"])
def test_a_dropped_group_is_named_only_where_the_graph_holds_its_node(ref, caplog):
    caplog.set_level(logging.DEBUG)
    shape, entity = _ROLE_ENTITIES["observationAbout"]
    _spec_id, identity = build_spec_identity(
        shape, [], identity_version="spec1", entities=[entity("country/KEN")], open_roles=()
    )
    group = EntityGroup(ref=ref, label=_TYPED)
    payload = ResubmitIdentityPayload(identity=identity, entity_groups={"observationAbout": group})

    assert resubmit_named_groups(payload, graph=FakeGraph(nodes=_NODES), deadline=None) == ()

    assert (ref in caplog.text) is (ref == NODE)
    assert _TYPED not in caplog.text
