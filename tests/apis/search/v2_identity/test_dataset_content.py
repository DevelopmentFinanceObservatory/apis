"""The names of one content under each of its ids, and an answer withdrawn under any of them on either
surface (`dfo_apis.search.families.dataset_content`)."""

from __future__ import annotations

import json
from collections.abc import Collection
from itertools import combinations, product
from typing import Any

import pytest

from dfo_apis.search.families.dataset_content import (
    content_names,
    read_names,
    shares_no_subject,
    stored_names,
    subject_name,
    withdrawn_names,
)
from dfo_apis.search.models.response import DefinitePart
from dfo_apis.search.models.spec.scope import SlotBinding
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.spec.spec_id import unrecorded_spec_id
from dfo_apis.search.models.terms.identity import BaseIdentity
from dfo_apis.stores.database.v2_versions import KnownDataset
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.issued import IdentityVersion, admitting
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.v2 import Family
from dfo_apis.v2.edits import public_base
from dfo_data_tools.platform.telemetry.cloud_logging import JSON_FIELDS_ATTR
from search.engine.envelope import iter_response_specs
from search.engine.withheld_figures import withhold
from search.engine.withheld_options import Content
from tests.apis.search.scope.test_described_scope import (
    IMPUTED,
    UNBOUND,
    _described,
    bound_to,
    imputed_world,
    stored_version_1,
    with_slots,
)
from tests.apis.search.support._picks import stated_picks
from tests.apis.search.test_withheld_figures import RECORDED, _recorded

_ODA = "FinancialFlow|amount|measuredValue|Nominal|"
_UNRELATED = "spec_" + "f" * 32


def _document(identity: BaseIdentity) -> dict[str, Any]:
    return identity.model_dump(mode="json", exclude_none=True)


def _issued_on_v2(spec: Spec) -> dict[str, BaseIdentity]:
    """The identities `/v2` gives the recorded version 1 `spec`, by the way it reaches them."""
    document = _document(spec.definition.identity)
    imported = public_base(document, rules=runtime.enabled_rules())
    fresh = runtime.import_search_query(
        document, sources=[source.ref for source in spec.resolved.trace.resolved_sources]
    )
    if fresh.get("open_roles"):
        fresh["party_totals"] = "left_out"
    documents = {"imported": runtime.registry_projection(imported, "2"), "fresh": fresh}
    return {way: BaseIdentity.model_validate(each) for way, each in documents.items()}


def _naming_its_source(identity: BaseIdentity, source: str) -> BaseIdentity:
    """`identity` with the dataset `source` it reads named, as a user who picks it gets."""
    document = _document(identity)
    named = {"provenance": {"state": "value", "ref": source}}
    document = {**document, "facets": {**document.get("facets", {}), **named}}
    if document["identity_version"] == 2:
        document = runtime.registry_projection(json.loads(runtime.registry_bytes(document)), "2")
    with admitting(2):
        return BaseIdentity.model_validate(document)


_CONSTANT = {
    "state": "value",
    "request": {"currency": "EUR", "prices": "constant", "base_year": 2022},
}


def _in_unit(identity: BaseIdentity, unit: dict[str, Any] = _CONSTANT) -> BaseIdentity:
    """`identity` with its figures in `unit`, as a user who picks one gets."""
    document = _document(identity)
    with admitting(2):
        return BaseIdentity.model_validate(
            {**document, "facets": {**document.get("facets", {}), "unit": unit}}
        )


def _ids_of(spec: Spec) -> dict[str, BaseIdentity]:
    """Every id the content of the recorded version 1 `spec` has on either surface, with its
    identity: the two of `/v2` with party totals kept and left out, and that of `/api`, each with
    its source left open and, where it read one, with that source named. The first and the last of
    them are there in another unit too."""
    identities = [spec.definition.identity]
    for identity in _issued_on_v2(spec).values():
        totals = (None,) if identity.party_totals is None else ("kept", "left_out")
        identities += (identity.model_copy(update={"party_totals": each}) for each in totals)
    sources = Content.of(spec).sources
    if len(sources) == 1:
        identities += [
            _naming_its_source(each, sources[0])
            for each in identities
            if "provenance" not in _document(each).get("facets", {})
        ]
    identities += [_in_unit(identities[0]), _in_unit(identities[-1])]
    with admitting(2):
        return {unrecorded_spec_id(each): each for each in identities}


def _stored(identity: BaseIdentity, sources: Collection[str] = ()) -> frozenset[str]:
    """The names of `identity` as a takedown reads it, from the bytes in the registry and the
    `sources` its version records."""
    document = _document(identity)
    version = str(document["identity_version"])
    stored = runtime.registry_bytes(document) if version == "2" else json.dumps(document).encode()
    return stored_names(stored, version, sources=sources)


def test_a_recorded_answer_is_withheld_from_either_side_and_with_no_other_content() -> None:
    """Whichever id of a content is taken down, an answer with any other one finds it, and a build
    under any other one is refused. Two contents that neither surface gives one id share no name, and
    two that share one have one subject."""
    specs = {spec.spec_id: spec for _, a in RECORDED for spec in iter_response_specs(a.parts)}
    assert len(specs) > 100
    issued = {spec_id: _ids_of(spec) for spec_id, spec in specs.items()}
    asked, taken = dict[str, frozenset[str]](), dict[str, frozenset[str]]()
    for spec_id, spec in specs.items():
        sources = Content.of(spec).sources
        for each, identity in issued[spec_id].items():
            asked[each] = asked.get(each, frozenset()) | content_names(identity, sources=sources)
            taken[each] = taken.get(each, frozenset()) | _stored(identity, sources)
    for ids in issued.values():
        for one, other in product(ids, repeat=2):
            assert asked[one] & taken[other]
            assert read_names(taken[one]) & read_names(taken[other])
    subjects = {
        spec_id: {subject_name(identity) for identity in ids.values()}
        for spec_id, ids in issued.items()
    }
    assert {len(each) for each in subjects.values()} == {1}
    for one, other in combinations(specs, 2):
        if asked[one] & taken[other]:
            assert subjects[one] == subjects[other]
        if _question(specs[one]) != _question(specs[other]):
            assert not asked[one] & taken[other]
            assert not taken[one] & asked[other]


def _question(spec: Spec) -> tuple[object, ...]:
    """What two definitions of one content agree on, whatever their version, source, unit or slots."""
    document = _document(spec.definition.identity)
    return (
        json.dumps(document["shape"], sort_keys=True),
        json.dumps(document["entities"], sort_keys=True),
        json.dumps(document["requested_window"], sort_keys=True),
    )


@pytest.mark.parametrize("way", ["imported", "fresh"])
@pytest.mark.parametrize("case", ["crs-001", "crs-045", "fetch-spec-party-totals-kept"])
@pytest.mark.parametrize("issued", ["spec1", 2])
def test_an_answer_shows_no_figure_while_it_is_withdrawn_under_any_id_it_has(
    issued: IdentityVersion, case: str, way: str
) -> None:
    """The recorded answer as `/api` gives it, and with the id `/v2` gives it. Its three contents
    are a plain one, one with an open side and a composite."""
    response = _recorded(case)
    (part,) = response.parts
    assert isinstance(part, DefinitePart)
    spec = part.spec
    ids = _ids_of(spec)
    if issued == 2:
        identity = _issued_on_v2(spec)[way]
        with admitting(2):
            own = unrecorded_spec_id(identity)
        definition = spec.definition.model_copy(update={"spec_id": own, "identity": identity})
        spec = spec.model_copy(update={"spec_id": own, "definition": definition})
        part = part.model_copy(update={"spec": spec})
        response = response.model_copy(update={"parts": [part]})

    def omitted(withdrawn: str, identity: BaseIdentity | None = None) -> str | None:
        names = frozenset() if identity is None else _stored(identity)
        with admitting(issued):
            (shown,) = withhold(response, frozenset({withdrawn, *names})).shown.parts
        assert isinstance(shown, DefinitePart)
        observations = shown.spec.resolved.observations
        return observations and observations.omitted and observations.omitted.reason

    assert {omitted(each, identity) for each, identity in ids.items()} == {"observations_withdrawn"}
    assert omitted(_UNRELATED) not in ("observations_withdrawn", "withdrawal_check_failed")


@pytest.mark.usefixtures(
    "_held_families_read_off_the_loop",
    "_label_reads_inline",
    "_pin_extract_date",
    "_related_reads_inline",
    "_reset_trace_id",
)
@pytest.mark.parametrize("slot", ["dac2aAidType", "crsTypeOfFlow"])
def test_a_definition_with_a_slot_open_that_its_dataset_fixes_is_withdrawn_under_both_spellings(
    monkeypatch: pytest.MonkeyPatch, slot: str
) -> None:
    """A stored version 1 definition can leave open a slot that every row of the dataset it names
    has one value of. It is described under its stored id, and an answer to a question reads the
    same rows under its canonical id, which states the value."""
    spellings = with_slots(IMPUTED, **{slot: UNBOUND}), IMPUTED
    stored, canonical = (stored_version_1(document) for document in spellings)
    part = _described(stored, imputed_world(monkeypatch))
    spec = part.spec
    assert spec.spec_id == stored.spec_id != canonical.spec_id
    scope = spec.resolved.scope_choices
    assert scope is not None
    (choice,) = scope.choices
    (active,) = choice.options
    switch = active.model_copy(
        update={
            "option_id": "sector:111",
            "binding": SlotBinding(slot="crsPurpose", state="value", refs=["CRSPurposeCode111"]),
            "availability": active.availability.model_copy(update={"years": [(2018, 2020)]}),
        }
    )
    choice = choice.model_copy(update={"options": [active, switch]})
    scope = scope.model_copy(update={"choices": [choice]})
    spec = spec.model_copy(
        update={"resolved": spec.resolved.model_copy(update={"scope_choices": scope})}
    )
    part = part.model_copy(update={"spec": spec})
    response = _recorded("crs-001").model_copy(update={"parts": [part]})

    def shown(withdrawn: StoredDefinition | None) -> tuple[bool, bool, bool]:
        """Whether the answer goes out whole, and whether the option of CRS purpose 111 states its
        rows in the slot menu and its years in the switch menu."""
        names = {_UNRELATED}
        if withdrawn is not None:
            stored = stored_names(withdrawn.identity_bytes, "spec1")
            names = {withdrawn.spec_id, *stored}
        (held,) = withhold(response, frozenset(names)).shown.parts
        assert isinstance(held, DefinitePart)
        picks = stated_picks(held.spec)
        whole = "observations_withdrawn" not in {warning.code for warning in held.warnings}
        return whole, ("crsPurpose", "CRSPurposeCode111") in picks, ("scope", "sector:111") in picks

    assert shown(None) == (True, True, True)
    for spelling in spellings:
        whole, *_ = shown(stored_version_1(spelling))
        assert not whole
        picked = with_slots(spelling, crsPurpose=bound_to("CRSPurposeCode111"))
        assert shown(stored_version_1(picked)) == (True, False, False)


@pytest.mark.parametrize(
    "unit",
    [
        {"state": "value", "request": {"currency": "USD", "prices": "current"}},
        _CONSTANT,
        {"state": "value", "request": {"currency": {"role": "destination"}, "prices": "current"}},
        {"state": "value", "national_currency": {"role": "destination"}},
        {"state": "value", "ref": "USDollar"},
        {"state": "set", "refs": ["Euro", "USDollar"]},
        {"state": "value", "ref": None},
    ],
    ids=["current", "constant", "of-a-party", "national", "ref", "refs", "undeclared"],
)
def test_a_content_has_the_same_names_whatever_unit_its_definition_states(
    unit: dict[str, Any],
) -> None:
    """A measurement method beside the unit still tells two contents apart."""
    (part,) = _recorded("crs-001").parts
    assert isinstance(part, DefinitePart)
    for plain in (part.spec.definition.identity, *_issued_on_v2(part.spec).values()):
        stated = _in_unit(plain, unit)
        with admitting(2):
            assert unrecorded_spec_id(stated) != unrecorded_spec_id(plain)
        assert _stored(stated) == _stored(plain) == content_names(stated)
        document = _document(stated)
        method = {"measurementMethod": {"state": "value", "ref": "OECDMethod"}}
        with admitting(2):
            other = BaseIdentity.model_validate(
                {**document, "facets": {**document["facets"], **method}}
            )
        assert not content_names(other) & content_names(plain)


@pytest.mark.parametrize("way", ["spec1", "imported"])
def test_a_definition_stored_with_graph_role_names_is_the_content_of_its_flow_axes(
    way: str,
) -> None:
    """The Datasets mint takes `financingProvider` for `origin` and stores it under its own id."""
    (part,) = _recorded("crs-001").parts
    assert isinstance(part, DefinitePart)
    identity = part.spec.definition.identity
    document = _document(identity)
    entities = {"origin": ["country/DEU"], "destination": ["country/KEN"]}
    plain = BaseIdentity.model_validate({**document, "entities": entities, "open_roles": None})
    document = _document(plain)
    graph = {"financingProvider": ["country/DEU"], "financingRecipient": ["country/KEN"]}
    document["entities"] = graph
    version = "spec1"
    if way == "imported":
        document, version = public_base(document, rules=runtime.enabled_rules()), "2"
        assert document["roles"] == graph
    definition = (version, json.dumps(document).encode())
    withdrawn = KnownDataset(id="spec_a", ids=frozenset({"spec_a"}), definitions=(definition,))

    names = withdrawn_names((withdrawn,))

    assert names & content_names(plain)
    assert not shares_no_subject({subject_name(plain)}, names)
    assert shares_no_subject({subject_name(identity.model_copy(update={"entities": {}}))}, names)

    # An axis cannot tell two roles on it apart, so such a definition stays unread.
    both = {**_document(plain), "entities": {**graph, "financingExtender": ["country/FRA"]}}
    with pytest.raises(ValueError, match="unrecognised entity role"):
        stored_names(json.dumps(both).encode(), "spec1")


def _of_a_measure_with_several() -> list[Family]:
    """Each family of the measures that several families publish, and that one version 2 definition
    can state (`Taxonomy.families_for`)."""
    by_measure: dict[str, list[Family]] = {}
    for family in runtime.enabled_rules().working.families:
        if family.five_tuple.endswith("|"):
            by_measure.setdefault(family.five_tuple, []).append(family)
    return [each for several in by_measure.values() if len(several) > 1 for each in several]


def _shape(family: Family) -> dict[str, str]:
    names = ("population_type", "measured_property", "stat_type", "measurement_qualifier")
    return {
        "kind": "statvar_schema",
        **dict(zip(names, family.five_tuple.split("|"), strict=False)),
    }


def _stating(family: Family, stated: str) -> dict[str, Any]:
    """A version 2 definition in `family` whose slots are all open, or all absent but the one every
    family has: only the family then says which source it is."""
    shared = {"financialFlowType", "financialObligationType"}
    return {
        "identity_version": 2,
        "shape": _shape(family),
        "family": family.id,
        "slots": [
            {
                "property": prop,
                "binding": {"state": "unbound" if stated == "open" or prop in shared else "absent"},
            }
            for prop in sorted(family.properties)
        ],
        "entities": {"destination": ["country/KEN"]},
        "requested_window": {"kind": "all"},
    }


@pytest.mark.parametrize("stated", ["open", "absent"])
def test_a_definition_of_a_measure_with_several_sources_meets_those_of_its_family_alone(
    stated: str,
) -> None:
    """Version 1 states no family, so a definition can be of several sources there. It meets a
    dataset of each, from either side, and the datasets of two sources do not meet."""
    first, second = dict[str, frozenset[str]](), dict[str, frozenset[str]]()
    families = _of_a_measure_with_several()
    assert len(families) > 10
    for family in families:
        stored = json.loads(runtime.registry_bytes(_stating(family, stated)))
        identity = BaseIdentity.model_validate(runtime.registry_projection(stored, "2"))
        document = runtime.legacy_member_document(_document(identity))
        if stated == "absent":
            # Version 1 drops an absent slot, so its definition says which source it is.
            refs = sorted(family.datasets)
            named = {"state": "value", "ref": refs[0]}
            if len(refs) > 1:
                named = {"state": "set", "refs": refs}
            document = {**document, "facets": {"provenance": named}}
        with admitting(2):
            behind_api = BaseIdentity.model_validate(document)
        second[family.id], first[family.id] = _stored(identity), content_names(behind_api)
        assert content_names(identity) == second[family.id]
        assert first[family.id] & second[family.id]
    for one, other in combinations(second, 2):
        assert not second[one] & second[other]


def test_a_content_reads_the_source_that_the_engine_read() -> None:
    """The slot both the CRS and DAC1 have leaves the choice to the source. The definition alone is
    withheld with either, and a build of it is refused with the block of neither."""
    crs, dac1 = (f"provenance/OECD{name}@{_ODA}" for name in ("CreditorReportingSystem", "DAC1"))
    families = {each.id: each for each in _of_a_measure_with_several()}
    slots = [
        {"property": "financialFlowType", "binding": {"state": "value", "ref": "Disbursement"}}
    ]
    stated = {**_stating(families[crs], "open"), "slots": slots}
    del stated["family"]
    identity = BaseIdentity.model_validate({**stated, "identity_version": "spec1"})

    def of(family: str) -> frozenset[str]:
        document = {**stated, "family": family}
        for prop in families[family].properties - {"financialFlowType"}:
            document["slots"] = [
                *document["slots"],
                {"property": prop, "binding": {"state": "absent"}},
            ]
        return stored_names(runtime.registry_bytes(document), "2")

    read = content_names(identity, sources=["provenance/OECDCreditorReportingSystem"])
    assert read & of(crs)
    assert read_names(read) & read_names(of(crs))
    assert not read & of(dac1)
    alone = content_names(identity)
    assert alone & of(crs)
    assert alone & of(dac1)
    assert not read_names(alone)


def test_a_family_that_gained_a_dataset_since_the_import_is_read_as_it_is_now() -> None:
    """DAC1 publishes `Person|count` in the working taxonomy and not in that of the import."""
    source = "provenance/OECDDAC1"
    rules = runtime.enabled_rules()
    changed = {
        family.id
        for family in rules.working.families
        if source in family.datasets
        and any(e.id == family.id and e != family for e in rules.baseline.families)
    }
    assert changed
    document = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "Person",
            "measured_property": "count",
            "stat_type": "measuredValue",
        },
        "slots": [],
        "entities": {"observationAbout": ["country/KEN"]},
        "requested_window": {"kind": "all"},
    }
    plain = BaseIdentity.model_validate(document)
    named = _naming_its_source(plain, source)
    second = BaseIdentity.model_validate(
        runtime.registry_projection(
            json.loads(
                runtime.registry_bytes(runtime.import_search_query(document, sources=[source]))
            ),
            "2",
        )
    )
    every = [plain, named, second, _naming_its_source(second, source)]
    for one, other in product(every, repeat=2):
        assert read_names(_stored(one, [source])) & read_names(_stored(other, [source]))


def test_a_measure_with_no_family_is_found_without_the_slots_left_unbound() -> None:
    """Version 2 states no unbound slot, and with no family nothing else names them."""
    document = {
        "identity_version": "spec1",
        "shape": {
            "kind": "statvar_schema",
            "population_type": "ThingNoFamilyHas",
            "measured_property": "count",
            "stat_type": "measuredValue",
        },
        "slots": [
            {"property": "age", "binding": {"state": "unbound"}},
            {"property": "gender", "binding": {"state": "value", "ref": "Female"}},
        ],
        "entities": {},
        "requested_window": {"kind": "all"},
    }
    first = BaseIdentity.model_validate(document)
    second = BaseIdentity.model_validate(runtime.import_search_query(document))
    assert second.family is None
    assert content_names(first) & content_names(second)


def test_the_names_of_a_dataset_outlive_its_definition(caplog: pytest.LogCaptureFixture) -> None:
    """The block of one keeps them. One with neither a name nor a definition is looked up by its
    ids, and withholds no other dataset."""
    kept = KnownDataset(id="spec_a", ids=frozenset({"spec_a"}), names=frozenset({"content_a"}))
    lost = KnownDataset(id="spec_b", ids=frozenset({"spec_b", "spec_c"}))
    broken = KnownDataset(id="spec_d", ids=frozenset({"spec_d"}), definitions=(("2", b"{"),))
    made = KnownDataset(id="spec_e", ids=frozenset(), definitions=(("2", b'{"inputs": {}}'),))

    names = withdrawn_names((kept, lost, broken, made))

    assert names == {"spec_a", "content_a", "spec_b", "spec_c", "spec_d"}
    unread, unknown, untold = (getattr(record, JSON_FIELDS_ATTR) for record in caplog.records)
    assert (unread["dataset"], unread["reason"]) == ("spec_d", "JSONDecodeError")
    assert unknown["datasets"] == ["spec_b", "spec_d"]
    assert untold["datasets"] == ["spec_a", "spec_b", "spec_d"]


def test_no_dataset_is_ruled_out_by_subject_while_that_of_one_withdrawn_is_unknown() -> None:
    """A dataset with no definition that can be read can have any subject, unless it shares a name
    with one whose subject is known. A dataset made from others, or known by the id of an analysis,
    has the subject of no identity."""
    identity = next(iter_response_specs(_recorded("crs-001").parts)).definition.identity
    definition = ("spec1", json.dumps(_document(identity)).encode())
    known = KnownDataset(id="spec_a", ids=frozenset({"spec_a"}), definitions=(definition,))
    derived = ("2", b'{"inputs": {}}')
    made = KnownDataset(id="spec_b", ids=frozenset({"spec_b"}), definitions=(derived,))
    own = {subject_name(identity)}
    window = {"requested_window": {"kind": "range", "start_year": 1961, "end_year": 1961}}
    latest = {"requested_window": {"kind": "latest"}}
    moved = BaseIdentity.model_validate({**_document(identity), **window})
    elsewhere = ("spec1", json.dumps(_document(moved)).encode())
    other = {subject_name(BaseIdentity.model_validate({**_document(identity), **latest}))}

    analysis = KnownDataset(id="ops_a", ids=frozenset({"ops_a"}))
    without_one = KnownDataset(
        id="spec_c", ids=frozenset({"spec_c", "spec_d"}), definitions=(definition,)
    )
    alike = KnownDataset(
        id="spec_c", ids=frozenset({"spec_c"}), names=stored_names(definition[1], definition[0])
    )
    for told in ((known,), (known, made), (known, analysis), (alike, known)):
        assert shares_no_subject(other, withdrawn_names(told))
        assert not shares_no_subject(own, withdrawn_names(told))
    assert shares_no_subject(own, withdrawn_names((made,)))
    for unknown in (
        without_one,
        KnownDataset(id="spec_c", ids=frozenset({"spec_c"})),
        KnownDataset(id="spec_c", ids=frozenset({"spec_c"}), names=frozenset({"content_a"})),
        KnownDataset(id="ops_a", ids=frozenset({"ops_a"}), names=frozenset({"content_a"})),
        KnownDataset(id="spec_c", ids=frozenset({"spec_c"}), definitions=(("2", b"{"),)),
        KnownDataset(
            id="spec_c",
            ids=frozenset({"spec_c", "spec_d", "spec_e"}),
            definitions=(definition, elsewhere),
        ),
    ):
        assert not shares_no_subject(other, withdrawn_names((known, unknown)))
