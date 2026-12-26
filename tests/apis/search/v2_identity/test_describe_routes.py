"""Routes 4 and 7 describe an identity version 2 dataset, and a spec1 one in the same
process, through the engine's describe entry (`dfo_apis.v2.answer.describe`).

The datasets are route 7's CRS aid to Guatemala (`test_v2_dataset_options`). Imported
(`import_v1`) under one family over the fixture's CRS five-tuple, the dataset with its donor
open states `party_totals: kept`, as a bare identity version 1 reference maps."""

# The tests take route 7's `rig` fixture by name, which F811 reads as a redefinition.
# ruff: noqa: F811

from __future__ import annotations

import asyncio
import dataclasses
import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest
from dfo_spec_kit import identity
from pydantic import TypeAdapter

from dfo_apis.datasets.identities.import_v1 import Reference, import_v1
from dfo_apis.search.models.doors.response import PartSource
from dfo_apis.search.models.spec.spec_id import identity_spec_id, mint_identity
from dfo_apis.search.models.terms.base import ROW_IDENTITY_CONTEXT
from dfo_apis.search.models.terms.identity import BaseIdentity, WireIdentity
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.v2 import Taxonomy, canonical_projection
from dfo_apis.v2.answer import edits
from dfo_apis.v2.answer.identity_entry import base_definition, describe_entry
from dfo_apis.v2.edits import edited_definition
from dfo_apis.v2.mount import RouteGroup, build_v2_app
from tests.apis.search.support._fake_coverage import patch_coverage
from tests.apis.search.test_v2_dataset_options import (
    _DEU,
    _FRA,
    _GTM,
    _KEN,
    _MODALITY,
    _PEER_ROWS,
    _PURPOSE,
    _ROLE_NAMES,
    GERMANY_TO_GUATEMALA,
    OPEN_DONOR_TO_GUATEMALA,
    Rig,
    _no_kept_parts,  # noqa: F401  (autouse fixture: clears the shared described parts)
    _options,
    _page,
    rig,  # noqa: F401  (fixture)
)
from tests.apis.v2.answer.test_route import Definitions, Ledger, _services, call
from tests.apis.v2.options_support import edit_of
from tests.apis.v2.support import fake_graph_checks

_CRS_PROPERTIES = [
    _MODALITY,
    _PURPOSE,
    "crsTypeOfFinance",
    "crsTypeOfFlow",
    "financialFlowType",
    "nettingBasis",
]


@pytest.fixture(autouse=True)
def _crs_family() -> Iterator[None]:
    """The packaged rules with one family over the fixture's CRS five-tuple."""
    taxonomy = Taxonomy.model_validate(
        {
            "families": [
                {
                    "id": "crs",
                    "five_tuple": "FinancialFlow|amount|measuredValue|Nominal|",
                    "datasets": [],
                    "properties": _CRS_PROPERTIES,
                }
            ]
        }
    )
    rules = runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases={})
    with patch.object(runtime, "runtime_rules", return_value=rules):
        yield


def _imported(spec1: StoredDefinition) -> StoredDefinition:
    """The spec1 dataset `spec1` imported to identity version 2, as the registry stores it."""
    rules = runtime.runtime_rules()
    document = dict(spec1.identity)
    ref = Reference(key="aid", spec_id=spec1.spec_id, definition=document)
    projection = canonical_projection(import_v1(ref, rules.baseline, rules), rules=rules)
    canonical = runtime.engine_bytes(projection)
    return StoredDefinition(
        spec_id=identity.mint_spec_id(canonical),
        schema_version=1,
        identity=json.loads(canonical),
        identity_bytes=canonical,
        identity_digest="sha256:test",
        identity_version="2",
    )


def _base_answer(rig: Rig, stored: StoredDefinition) -> tuple[dict[str, Any], Definitions]:
    """Route 4's buffered answer to `{"base": stored.spec_id}`, and the definition rows it
    wrote."""
    definitions = Definitions()
    app = build_v2_app(
        [RouteGroup.SEARCH],
        datasets=rig.datasets.runtime(graph=rig.graph),
        search_deps=rig.cell,
        edit_checks=fake_graph_checks(rig.graph),
        search_answers=_services(definitions, Ledger()),
    )
    reply = asyncio.run(call(app, {"base": stored.spec_id}))
    assert reply.status == 200, reply.body
    return reply.json(), definitions


@pytest.fixture
def open_donor_v2(rig: Rig) -> StoredDefinition:
    """The open-donor dataset imported to identity version 2 and stored in the rig."""
    stored = _imported(OPEN_DONOR_TO_GUATEMALA)
    assert stored.identity["family"] == "crs"
    assert stored.identity["party_totals"] == "kept"
    rig.datasets.stored[stored.spec_id] = stored
    return stored


def test_route_4_describes_an_identity_version_2_base_as_its_spec1_original(
    rig: Rig, open_donor_v2: StoredDefinition
):
    answer, definitions = _base_answer(rig, open_donor_v2)
    original, _ = _base_answer(rig, OPEN_DONOR_TO_GUATEMALA)

    (part,) = answer["parts"]
    assert part["status"] == "definite"
    assert part["dataset"]["id"] == open_donor_v2.spec_id
    assert answer["question"] == part["question"] == open_donor_v2.spec_id
    assert "closest_match" not in {d["code"] for d in part.get("departures", [])}
    # The imported definition reads the members its spec1 original reads.
    (spec1_part,) = original["parts"]
    assert (part["sentence"], part["members"]) == (spec1_part["sentence"], spec1_part["members"])
    row = definitions.rows[open_donor_v2.spec_id]
    assert (row["identity_version"], row["definition"]) == (2, open_donor_v2.identity)


def test_route_4_answers_a_mapped_spec1_base_as_the_identity_version_2_dataset_it_maps_to(
    rig: Rig, open_donor_v2: StoredDefinition
):
    """A spec1 id the id map holds is replaced by its identity version 2 id before anything
    is read or stored (`DatasetOrOldId`), so route 4 describes the version 2 dataset and
    the answer names only its id: the part's dataset, the question and every edit's base."""
    direct, _ = _base_answer(rig, open_donor_v2)
    rig.datasets.id_map[OPEN_DONOR_TO_GUATEMALA.spec_id] = open_donor_v2.spec_id

    answer, definitions = _base_answer(rig, OPEN_DONOR_TO_GUATEMALA)

    (part,) = answer["parts"]
    assert part["status"] == "definite"
    assert part["dataset"]["id"] == open_donor_v2.spec_id
    assert answer["question"] == part["question"] == open_donor_v2.spec_id
    assert OPEN_DONOR_TO_GUATEMALA.spec_id not in json.dumps(answer)
    bases = {
        item["edit"]["base"]
        for member in ("alternatives", "departures", "assumptions")
        for item in part.get(member) or []
        if "edit" in item
    }
    assert bases == {open_donor_v2.spec_id}
    (described,) = direct["parts"]
    assert (part["sentence"], part["members"]) == (described["sentence"], described["members"])
    assert set(definitions.rows) == {open_donor_v2.spec_id}


@pytest.mark.parametrize("version", [1, 2])
def test_route_7_edits_name_the_posted_dataset_at_its_identity_version(
    rig: Rig, open_donor_v2: StoredDefinition, version: int
):
    """Each edit names the dataset as posted, and applies to its identity version 2
    definition: a spec1 dataset's is its import, the version 2 dataset `open_donor_v2`."""
    stored = OPEN_DONOR_TO_GUATEMALA if version == 1 else open_donor_v2
    with rig.v2() as v2:
        donors = _page(_options(v2, stored, "provider"))

    assert [d["id"] for d in donors] == [_DEU, _FRA]
    # The definition as the registry read gives it to the route (`registry_projection`).
    read = dataclasses.replace(
        stored,
        identity=runtime.registry_projection(dict(stored.identity), stored.identity_version),
    )
    base = base_definition(read)
    assert base == json.loads(open_donor_v2.identity_bytes)
    for donor in donors:
        edit = edit_of(donor)
        assert edit == {
            "base": stored.spec_id,
            "set": {"roles": {"provider": [donor["id"]]}},
            "clear": ["open_roles.provider"],
        }
        _, canonical = edited_definition(
            base, edit, base_id=stored.spec_id, rules=runtime.enabled_rules()
        )
        picked = json.loads(canonical)
        assert picked["identity_version"] == 2
        assert picked["roles"]["provider"] == [donor["id"]]
        assert "provider" not in picked.get("open_roles", [])


@pytest.mark.parametrize("party_totals", [None, "kept", "left_out"])
def test_route_7_lists_the_peers_of_a_bound_role_at_either_identity_version(
    rig: Rig, monkeypatch: pytest.MonkeyPatch, party_totals: str | None
):
    """Guatemala's peers with data from any donor, for the open-donor spec1 dataset
    (`party_totals` None), its import, which keeps party totals, and the import with party
    totals left out."""
    members = list(dict.fromkeys(row[0] for row in _PEER_ROWS))
    patch_coverage(monkeypatch, _PEER_ROWS, role_names=dict.fromkeys(members, _ROLE_NAMES))
    stored = OPEN_DONOR_TO_GUATEMALA
    if party_totals is not None:
        stored = _imported(OPEN_DONOR_TO_GUATEMALA)
        if party_totals == "left_out":
            edit = {"base": stored.spec_id, "set": {"party_totals": "left_out"}}
            dataset_id, canonical = edited_definition(
                json.loads(stored.identity_bytes),
                edit,
                base_id=stored.spec_id,
                rules=runtime.enabled_rules(),
            )
            stored = dataclasses.replace(
                stored, spec_id=dataset_id, identity=json.loads(canonical), identity_bytes=canonical
            )
        assert stored.identity["party_totals"] == party_totals
        rig.datasets.stored[stored.spec_id] = stored
    with rig.v2() as v2:
        recipients = _page(_options(v2, stored, "recipient"))

    # Germany gives to Kenya in 2020 and the United Kingdom in 2019.
    assert [(r["id"], r["coverage"]) for r in recipients] == [
        (_GTM, {"from": 2019, "to": 2021}),
        (_KEN, {"from": 2019, "to": 2020}),
    ]
    assert edit_of(recipients[1]) == {
        "base": stored.spec_id,
        "set": {"roles": {"recipient": [_KEN]}},
    }


def test_a_spec1_base_describes_on_the_version_1_path(rig: Rig):
    answer, _ = _base_answer(rig, GERMANY_TO_GUATEMALA)

    (part,) = answer["parts"]
    assert part["status"] == "definite"
    assert part["dataset"]["id"] == GERMANY_TO_GUATEMALA.spec_id


def test_an_edit_reads_a_version_2_identity_in_its_engine_and_its_wire_form(
    open_donor_v2: StoredDefinition,
):
    """A version 2 identity dumps engine-shaped from the engine and public on the wire
    (`WireIdentity`), which the projection reads; both give the stored public definition.
    A source row stored in the response cache keeps it through its public form."""
    read = runtime.registry_projection(dict(open_donor_v2.identity), "2")
    identity = BaseIdentity.model_validate(read)
    engine = identity.model_dump(mode="json", exclude_none=True)
    wire = TypeAdapter(WireIdentity).dump_python(identity, mode="json", exclude_none=True)
    assert engine != wire
    stored = json.loads(open_donor_v2.identity_bytes)
    assert edits.public_of(engine) == edits.public_of(wire) == stored
    row = PartSource(key="dataset/x", label="x", kind="equivalent", current=False, status="offered")
    row = row.model_copy(update={"identity": identity})
    cached = row.model_dump_json(context=ROW_IDENTITY_CONTEXT)
    assert PartSource.model_validate_json(cached).identity == identity


def _perturbed(engine: dict[str, Any], construction: str) -> dict[str, Any]:
    document = json.loads(json.dumps(engine))
    if construction == "reordered":
        document["entities"]["destination"] = [_GTM, _KEN]
    elif construction == "duplicated":
        document["entities"]["destination"] = [_GTM, _GTM]
    else:
        document["slots"].append({"property": _MODALITY, "binding": {"state": "unbound"}})
    return document


@pytest.mark.parametrize("construction", ["reordered", "duplicated", "unbound-slot"])
def test_a_non_canonical_engine_identity_states_bytes_that_hash_to_its_id(
    open_donor_v2: StoredDefinition, construction: str
):
    """The wire identity is the identity's normal form with no alias table, so an identity
    whose model holds refs out of order, a repeated ref or an unbound family slot states the
    bytes its id hashes."""
    engine = runtime.registry_projection(dict(open_donor_v2.identity), "2")
    model = BaseIdentity.model_validate(_perturbed(engine, construction))
    wire = TypeAdapter(WireIdentity).dump_python(model, mode="json", exclude_none=True)
    assert identity.mint_spec_id(identity.canonicalize(wire)) == identity_spec_id(model)


def _renamed(*, aliases: dict[str, str]) -> Any:
    """The current rules with the alias table `aliases`."""
    return patch.object(
        runtime,
        "runtime_rules",
        return_value=dataclasses.replace(runtime.runtime_rules(), aliases=aliases),
    )


def _engine(stored: StoredDefinition) -> StoredDefinition:
    """`stored` as the reader gives it: its identity the engine projection of its bytes."""
    return dataclasses.replace(
        stored, identity=runtime.registry_projection(json.loads(stored.identity_bytes), "2")
    )


def test_a_stored_definition_describes_with_its_stored_id_after_its_node_gains_a_new_name(
    rig: Rig, open_donor_v2: StoredDefinition
):
    """A legal alias row maps a new name to a stored first name. The stored definition still
    builds a describe entry under its stored id, which is also route 7's base, route 4
    describes it under that id, and its wire identity is its stored bytes."""
    with _renamed(aliases={f"{_GTM}_NEW": _GTM}):
        entry = describe_entry(_engine(open_donor_v2))
        wire = TypeAdapter(WireIdentity).dump_python(entry.identity, mode="json", exclude_none=True)
        base = edits.public_of(wire, dataset_id=open_donor_v2.spec_id)
        answer, _ = _base_answer(rig, open_donor_v2)

    assert entry.dataset_id == identity_spec_id(entry.identity) == open_donor_v2.spec_id
    assert wire == base == json.loads(open_donor_v2.identity_bytes)
    (part,) = answer["parts"]
    assert part["dataset"]["id"] == open_donor_v2.spec_id


def test_words_naming_a_node_by_its_new_name_mint_the_id_of_its_first_name(
    open_donor_v2: StoredDefinition,
):
    """The engine mints a projection built from caller words (`spec_id.mint_identity`) under
    the alias table, so words that reach a node by its new name mint the stored id."""
    engine = runtime.registry_projection(json.loads(open_donor_v2.identity_bytes), "2")
    renamed = {**engine, "entities": {"destination": [f"{_GTM}_NEW"]}}

    with _renamed(aliases={f"{_GTM}_NEW": _GTM}):
        first_id, _ = mint_identity(engine)
        new_id, minted = mint_identity(renamed)

    assert new_id == first_id == open_donor_v2.spec_id
    assert minted.entities == BaseIdentity.model_validate(engine).entities


def test_a_model_copy_scope_edit_states_bytes_that_hash_to_its_id(
    open_donor_v2: StoredDefinition,
):
    """A scope edit that builds its identity with `model_copy`, as `scope.edits` does, holds
    its refs in the order it appended them, and its wire bytes still hash to its id."""
    held = BaseIdentity.model_validate(
        runtime.registry_projection(json.loads(open_donor_v2.identity_bytes), "2")
    )
    edited = held.model_copy(update={"entities": {"destination": [_KEN, _GTM, _KEN]}})
    wire = TypeAdapter(WireIdentity).dump_python(edited, mode="json", exclude_none=True)
    assert identity.mint_spec_id(identity.canonicalize(wire)) == identity_spec_id(edited)
