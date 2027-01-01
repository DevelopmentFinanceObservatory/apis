"""The version 2 ids of a version 1 definition that no map row names."""

import gzip
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from dfo_spec_kit import identity

from dfo_apis.datasets.identities.import_v1 import Held, Reference, import_base, v2_ids
from dfo_apis.search.families.dataset_content import version_2_ids
from dfo_apis.stores.specs import runtime
from dfo_apis.stores.specs.definition import public_definition
from dfo_apis.stores.specs.v2 import canonicalize, prepare_definition, project_v1

PANEL = Path(__file__).parents[3] / "fixtures" / "sentence_panel"


def _definitions(value: object) -> Iterator[dict]:
    if isinstance(value, dict):
        if value.get("identity_version") == identity.IDENTITY_VERSION and "shape" in value:
            yield value
        for each in value.values():
            yield from _definitions(each)
    elif isinstance(value, list):
        for each in value:
            yield from _definitions(each)


@pytest.fixture(scope="module")
def recorded() -> dict[str, dict]:
    found = {}
    for path in sorted(PANEL.glob("*.jsonl.gz")):
        for line in gzip.decompress(path.read_bytes()).decode().splitlines():
            for definition in _definitions(json.loads(line)):
                found[identity.spec_id_from_value(definition)] = definition
    assert found
    return found


def _public(document: dict) -> dict:
    rules = runtime.runtime_rules()
    return json.loads(canonicalize(public_definition(document), rules=rules))


def test_the_ids_are_those_of_the_family_the_import_picks(recorded: dict[str, dict]) -> None:
    """A search of another source can read a dataset of another family, which can hold sound
    rows, so its id is left out."""
    rules = runtime.runtime_rules()
    sizes, elsewhere = set(), 0
    for spec_id, definition in recorded.items():
        ids = v2_ids(spec_id, definition, rules)
        data = import_base(
            Reference(key="k", spec_id=spec_id, definition=definition),
            rules.baseline,
            rules.baseline,
            dict(rules.aliases),
        )
        assert identity.mint_spec_id(data) in ids
        sizes.add(len(ids))
        families = rules.working.families_for(project_v1(definition, rules)["shape"])
        sources = {source for family in families for source in family.datasets}
        read = set()
        for each in ((), *((source,) for source in sorted(sources))):
            try:
                query = runtime.import_search_query(definition, sources=each)
            except identity.IdentityError:
                # No family of that source has every property the definition names.
                assert each
                continue
            read.add(prepare_definition(_public(query), rules=rules)[0])
        elsewhere += not read <= ids
    assert sizes == {1, 2}
    assert elsewhere


def test_a_definition_that_has_no_import_is_held(recorded: dict[str, dict]) -> None:
    """A graph role that would share a wire key with a public axis has no version 2 form."""
    definition = next(iter(recorded.values()))
    clash = {**definition, "entities": {"provider": ["country/KEN"]}}
    with pytest.raises(Held):
        v2_ids(identity.spec_id_from_value(clash), clash, runtime.runtime_rules())


def test_a_variable_that_leaves_a_party_unstated_has_the_id_of_each_party_totals() -> None:
    definition = {
        "identity_version": identity.IDENTITY_VERSION,
        "shape": {
            "kind": "stat_var",
            "id": "Amount_FinancialFlow_Disbursement_DAC2aAidType210_Nominal",
        },
        "slots": [],
        "entities": {"destination": ["country/KEN"]},
        "requested_window": {"kind": "all"},
    }
    rules = runtime.runtime_rules()
    query = {**project_v1(definition, rules), "identity_version": 2}
    ids = {
        prepare_definition({**_public(query), **totals}, rules=rules)[0]
        for totals in ({}, {"party_totals": "left_out"})
    }

    assert len(ids) == 2
    found = v2_ids(identity.spec_id_from_value(definition), definition, rules)
    assert ids == found == version_2_ids(definition).keys()
