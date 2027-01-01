"""A stored identity version 2 definition reads back from its registry bytes alone."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import cast

import pytest
from dfo_spec_kit import identity

from dfo_apis.datasets.analysis.recipes.normal_form import scope_fixed_point
from dfo_apis.datasets.identities.surgery import apply_scope_surgery
from dfo_apis.datasets.models.options import Scope
from dfo_apis.stores.database.definition_rows import DefinitionRow
from dfo_apis.stores.database.store import DatasetStore, Transaction
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.definition import engine_definition
from dfo_apis.stores.specs.errors import SpecRegistryStoreError, StoredBytesMismatch
from dfo_apis.stores.specs.identity import (
    canonical_row,
    recompute_identity,
    row_identity,
    stored_identity,
)
from dfo_apis.stores.specs.reader import LiveSpecReader, read_stored_definitions
from dfo_apis.stores.specs.registry import store_v2_definition
from dfo_apis.stores.specs.v2 import canonical_projection
from dfo_apis.v2 import known
from dfo_apis.v2.answer import edits as answer_edits
from dfo_apis.v2.answer import projection
from dfo_apis.v2.edits import NamedIdentityMismatch
from dfo_apis.v2.naming import Named, UnnamedDataset
from tests.apis.stores.specs.conftest import FakeDatasetStore

CONTRACT = Path(__file__).resolve().parents[4] / "contract" / "identity-v2"
SHAPE = {"measure": "amount", "population_type": "FinancialFlow", "stat_type": "measuredValue"}


def _rules(aliases: dict[str, str]) -> runtime.IdentityRules:
    taxonomy = runtime.Taxonomy.model_validate_json(
        (CONTRACT / "taxonomy.fixture.json").read_bytes()
    )
    return runtime.IdentityRules(baseline=taxonomy, working=taxonomy, aliases=aliases)


@pytest.fixture
def use_rules(monkeypatch, request):
    """Serve the rules a test passes."""

    def use(aliases: dict[str, str]) -> None:
        rules = _rules(aliases)
        monkeypatch.setattr(runtime, "runtime_rules", lambda: rules)

    return use


def _vector_naming(ref: str) -> dict:
    for vector in json.loads((CONTRACT / "vectors.json").read_bytes()):
        public = json.loads(vector["canonical"])
        if ref in public.get("roles", {}).get("recipient", []):
            return public
    raise AssertionError(f"no vector names {ref}")


def _store(store: FakeDatasetStore, definition: dict) -> str:
    canonical = runtime.canonicalize(definition, rules=runtime.enabled_rules())
    dataset_id = identity.mint_spec_id(canonical)
    with store.transaction() as tx:
        store_v2_definition(tx, dataset_id=dataset_id, canonical=canonical, schema_version=1)
    return dataset_id


def test_a_definition_that_omits_its_years_is_the_one_of_every_year():
    definition = {"identity_version": "spec2", "shape": SHAPE}

    assert engine_definition(definition) == engine_definition(
        {**definition, "window": {"kind": "all"}}
    )


def test_a_registry_row_whose_bytes_do_not_hash_to_its_id_is_refused(use_rules, caplog):
    use_rules({})
    store = FakeDatasetStore()
    dataset_id = _store(store, _vector_naming("country/SEN"))
    other = runtime.canonicalize(
        {"identity_version": 2, "shape": SHAPE, "window": {"kind": "all"}},
        rules=runtime.enabled_rules(),
    )
    store.state.spec_registry[dataset_id]["identity_bytes"] = other

    with store.transaction() as tx, pytest.raises(StoredBytesMismatch) as raised:
        read_stored_definitions(tx, [dataset_id])
    assert raised.value.spec_id == dataset_id
    with caplog.at_level("ERROR"), pytest.raises(StoredBytesMismatch) as through:
        LiveSpecReader(store=cast(DatasetStore, store)).read_definition(dataset_id)
    assert not isinstance(through.value, SpecRegistryStoreError)
    assert any(
        record.levelname == "ERROR" and dataset_id in record.getMessage()
        for record in caplog.records
    )


def test_a_definition_row_whose_bytes_do_not_hash_to_its_id_reads_as_no_row_and_is_repaired(
    use_rules, monkeypatch, caplog
):
    use_rules({})
    canonical = runtime.canonicalize(_vector_naming("country/SEN"), rules=runtime.enabled_rules())
    other_id = "spec_" + "0" * 32
    row = DefinitionRow(identity_version=2, definition=json.loads(canonical))
    monkeypatch.setattr(known.definition_rows, "read_definition_row", lambda tx, _: row)

    with caplog.at_level("ERROR"):
        assert known._row_definition(cast(Transaction, None), other_id) is None
    assert any(
        record.levelname == "ERROR" and other_id in record.getMessage() for record in caplog.records
    )
    assert canonical_row(other_id, row.definition) is None


def _reordered(public: dict) -> dict:
    """`public` with its recipients in reverse order, a document the rules canonicalise to
    the id of `public` while its own bytes hash to another."""
    recipients = public["roles"]["recipient"]
    return {**public, "roles": {**public["roles"], "recipient": recipients[::-1]}}


@pytest.mark.parametrize("form", ["posted-order", "engine-shaped"])
def test_a_source_identity_keeps_the_row_its_id_hashes(use_rules, form):
    use_rules({})
    public = json.loads(
        runtime.canonicalize(
            {
                **_vector_naming("country/SEN"),
                "roles": {"recipient": ["country/KEN", "country/SEN"]},
            },
            rules=runtime.enabled_rules(),
        )
    )
    stated = _reordered(public) if form == "posted-order" else engine_definition(public)
    assert stated != public
    named = Named()
    token = projection._NAMED.set(named)

    try:
        dataset_id = projection._source_dataset(stated)["dataset"]["id"]
    finally:
        projection._NAMED.reset(token)

    row = named.rows_of({"dataset": {"id": dataset_id}})[dataset_id]
    assert row.definition == public
    assert row_identity(dataset_id, row.definition).spec_id == dataset_id


def test_named_put_keeps_a_version_2_row_only_in_the_form_its_id_hashes(use_rules):
    use_rules({})
    public = json.loads(
        runtime.canonicalize(
            {
                **_vector_naming("country/SEN"),
                "roles": {"recipient": ["country/KEN", "country/SEN"]},
            },
            rules=runtime.enabled_rules(),
        )
    )
    dataset_id = identity.mint_spec_id(identity.canonicalize(public))
    named = Named()

    with pytest.raises(NamedIdentityMismatch):
        named.put(dataset_id, _reordered(public))
    with pytest.raises(UnnamedDataset):
        named.rows_of({"dataset": {"id": dataset_id}})
    named.put(dataset_id, engine_definition(public))

    row = named.rows_of({"dataset": {"id": dataset_id}})[dataset_id]
    assert row.definition == public
    assert row_identity(dataset_id, row.definition).spec_id == dataset_id


@pytest.mark.parametrize(
    "read",
    [
        pytest.param(
            lambda store, dataset_id, stored: LiveSpecReader(
                store=cast(DatasetStore, store)
            ).read_definition(dataset_id),
            id="registry",
        ),
        pytest.param(
            lambda store, dataset_id, stored: stored_identity(dataset_id, stored),
            id="stored-bytes",
        ),
        pytest.param(
            lambda store, dataset_id, stored: row_identity(dataset_id, json.loads(stored)),
            id="definition-row",
        ),
    ],
)
def test_a_stored_definition_reads_its_bytes_whatever_the_alias_table(use_rules, read):
    """A stored read proves the bytes as stored and reads no alias table, so a table that maps
    one of the definition's names leaves its bytes and id as they were stored."""
    use_rules({})
    store = FakeDatasetStore()
    dataset_id = _store(store, _vector_naming("country/SEN"))
    stored = store.state.spec_registry[dataset_id]["identity_bytes"]
    use_rules({"country/SEN": "country/SEN_FIRST"})

    readback = read(store, dataset_id, stored)

    assert readback is not None
    assert (readback.spec_id, bytes(readback.identity_bytes)) == (dataset_id, bytes(stored))


_NULL_PROVENANCE = {
    "identity_version": 2,
    "shape": SHAPE,
    "roles": {"recipient": ["country/SEN"]},
    "facets": {"provenance": None},
    "window": {"kind": "all"},
}


def _base_projection(document: dict) -> dict:
    """The projection `registry_projection` gave a stored definition before it stopped reading
    the rules: the canonical projection of its engine form, or the public document where that
    projection would drop a member."""
    if (
        "inputs" in document
        or "steps" in document
        or set(document.get("open_roles", ())) - {"provider", "recipient"}
        or document.get("facets", {}).get("provenance", False) is None
    ):
        return document
    return canonical_projection(engine_definition(document), rules=runtime.enabled_rules())


@pytest.mark.parametrize(
    "vector",
    json.loads((CONTRACT / "vectors.json").read_bytes()),
    ids=lambda vector: vector["name"],
)
def test_the_registry_projection_of_every_published_vector_is_the_one_it_was(use_rules, vector):
    use_rules({})
    document = json.loads(vector["canonical"])

    assert runtime.registry_projection(document, "2") == _base_projection(document)


def test_the_edit_base_of_a_stored_definition_is_its_bytes(use_rules):
    """A described stored dataset's answer offers edits of its public definition
    (`answer.edits.public_of`), read by its bytes."""
    use_rules({})
    store = FakeDatasetStore()
    dataset_id = _store(store, _vector_naming("country/SEN"))
    stored = LiveSpecReader(store=cast(DatasetStore, store)).read_definition(dataset_id)
    assert stored is not None

    base = answer_edits.public_of(dict(stored.identity), dataset_id=dataset_id)
    assert base == json.loads(stored.identity_bytes)


_RECIPIENTS = {"entities": {"destination": ["country/SEN", "country/KEN"]}}


@pytest.mark.parametrize(
    ("definition", "scope"),
    [
        pytest.param(_NULL_PROVENANCE, _RECIPIENTS, id="public-form"),
        pytest.param(
            {**_NULL_PROVENANCE, "roles": {"recipient": ["country/KEN", "country/SEN"]}},
            {"entities": {"destination": ["country/SEN"]}},
            id="public-form-narrowed",
        ),
    ],
)
def test_a_scope_over_a_stored_definition_without_an_engine_shape_is_no_fixed_point(
    use_rules, definition, scope
):
    use_rules({})
    store = FakeDatasetStore()
    dataset_id = _store(store, definition)
    reader = LiveSpecReader(store=cast(DatasetStore, store))

    assert scope_fixed_point(reader, dataset_id, json.dumps(scope)) is False


@pytest.mark.parametrize(
    "scope",
    [
        pytest.param(_RECIPIENTS, id="refs-out-of-order"),
        pytest.param({"entities": {"destination": ["country/KEN", "country/SEN"]}}, id="in-order"),
        pytest.param({"entities": {"destination": ["country/SEN"]}}, id="narrowed"),
    ],
)
def test_a_scope_over_a_stored_engine_form_definition_verifies_as_it_did(use_rules, scope):
    """The verdict the recipe normal form keys a root's scope on, so its `comp_` id, is the
    one the parent gave: the scoped identity recomputed and its id compared."""
    public = _vector_naming("country/SEN")
    use_rules({})
    store = FakeDatasetStore()
    dataset_id = _store(store, {**public, "roles": {"recipient": ["country/KEN", "country/SEN"]}})
    reader = LiveSpecReader(store=cast(DatasetStore, store))
    stored = reader.read_definition(dataset_id)
    assert stored is not None
    scoped = apply_scope_surgery(stored.identity, scope=Scope.model_validate(scope))
    parent = recompute_identity(scoped).spec_id == dataset_id

    assert scope_fixed_point(reader, dataset_id, json.dumps(scope)) is parent


def test_an_answer_identity_that_is_not_the_named_definition_fails_and_names_nothing(
    use_rules, caplog
):
    """An answer names a dataset by id and states its identity. An identity whose bytes hash
    to another id is a defect: naming it raises, logged at error with the id, before route
    4's map keeps it as that id's definition row, and its edit base raises too."""
    use_rules({})
    store = FakeDatasetStore()
    dataset_id = _store(store, _vector_naming("country/SEN"))
    public = _vector_naming("country/SEN")
    other_id = _store(store, {**public, "roles": {"recipient": ["country/KEN", "country/SEN"]}})
    stored = LiveSpecReader(store=cast(DatasetStore, store)).read_definition(dataset_id)
    assert stored is not None
    stated = json.loads(stored.identity_bytes)
    named = Named()
    token = projection._NAMED.set(named)

    try:
        with caplog.at_level(logging.ERROR), pytest.raises(NamedIdentityMismatch):
            projection._named({"spec_id": other_id, "definition": {"identity": stated}})
    finally:
        projection._NAMED.reset(token)

    assert any(other_id in record.getMessage() for record in caplog.records)
    with pytest.raises(UnnamedDataset):
        named.rows_of({"dataset": {"id": other_id}})
    with pytest.raises(NamedIdentityMismatch):
        answer_edits.public_or_refusal(stated, dataset_id=other_id)
    assert answer_edits.public_of(stated, dataset_id=dataset_id) == stated
