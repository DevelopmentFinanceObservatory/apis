"""The query a version build hands the legacy build core, and the checks that make it the
definition's.

A version 1 definition is the query (`legacy_build_definition` returns it unchanged). A version
2 definition is translated once, at the build boundary, by `legacy_member_document`: the
family's fixed bindings become value slots, every family property the definition omits becomes
an unbound slot, `absent` slots are dropped and `family` and `party_totals` are removed. The
result is a version 1 shaped identity under the version 2 id, so the build core reads the
members version 1 reads (`identities.adapter.require_legacy_data_path` lets it through) while
the `cv_`, the facts and every body keep the version 2 id and definition. The translated
identity is neither hashed nor stored.

A version 2 definition the translation cannot express refuses with `DefinitionNotBuildable`:
one whose registry form is its public document (`registry_projection` keeps `inputs`, `steps`,
an open role beyond provider and recipient, or a null provenance facet public) and one that
leaves party totals out. After member resolution, `check_family` refuses a build whose members
the build core elected from a dataset outside the definition's family.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import replace

from dfo_apis.stores.dataset_records.snapshot import ManifestFacts
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_apis.stores.specs.runtime import enabled_rules, legacy_member_document
from dfo_data_tools.materialise.run.request import MaterialisationRequest

__all__ = [
    "DefinitionNotBuildable",
    "check_family",
    "legacy_build_definition",
    "recorded_facts",
]


class DefinitionNotBuildable(Exception):
    """A version 2 definition the build core cannot build as written. Route 8 answers it with
    `422 requested_option_unavailable` and `detail`."""

    code = "requested_option_unavailable"

    def __init__(self, detail: str) -> None:
        self.detail = detail
        super().__init__(detail)


def legacy_build_definition(stored: StoredDefinition) -> StoredDefinition:
    """The definition the build core reads for `stored`: `stored` itself at version 1, else a
    copy whose identity is the translated query (`legacy_member_document`), with the same id.

    Raises:
        DefinitionNotBuildable: `stored` is a version 2 definition whose registry form is its
            public document, or one with `party_totals: left_out`.
    """
    if stored.identity_version != "2":
        return stored
    identity = stored.identity
    shape = identity.get("shape")
    if not isinstance(shape, Mapping) or "kind" not in shape:
        raise DefinitionNotBuildable(
            f"Dataset {stored.spec_id} uses inputs and steps, an open role other than provider "
            "and recipient, or a null provenance, which versions cannot build yet."
        )
    if identity.get("party_totals") == "left_out":
        raise DefinitionNotBuildable(
            f"Dataset {stored.spec_id} leaves party totals out, which versions cannot build yet."
        )
    return replace(stored, identity=legacy_member_document(identity))


def check_family(stored: StoredDefinition, requests: Sequence[MaterialisationRequest]) -> None:
    """Refuse a version 2 build of `stored` whose resolved `requests` read a dataset outside
    the family the definition states. A member the code index resolved names its elected
    dataset (`MaterialisationRequest.dataset`), which must be one of the family's `datasets`
    in the taxonomy. A member read from the graph names none, which only a family with no
    datasets admits. A definition with no family is not checked.

    Raises:
        DefinitionNotBuildable: a request's dataset is outside the family.
    """
    family_id = stored.identity.get("family")
    if stored.identity_version != "2" or family_id is None:
        return
    shape = stored.identity["shape"]
    assert isinstance(shape, Mapping)
    family = next(
        (f for f in enabled_rules().working.families_for(shape) if f.id == family_id), None
    )
    # A family the taxonomy does not state admits no member.
    allowed: frozenset[str | None] = (
        frozenset() if family is None else family.datasets or frozenset({None})
    )
    for request in requests:
        elected = None if request.dataset is None else request.dataset.provenance
        if elected not in allowed:
            raise DefinitionNotBuildable(
                f"Dataset {stored.spec_id} states family {family_id}, and its members resolve "
                f"from {elected or 'the graph'}, outside that family."
            )


def recorded_facts(stored: StoredDefinition, facts: ManifestFacts) -> ManifestFacts:
    """The v1 manifest facts a version of `stored` records. Of a version 2 definition, the
    facts' `definition` names the canonical public definition its id hashes, as the registry
    stores it, in place of the query the build core read."""
    if stored.identity_version != "2":
        return facts
    identity = json.loads(stored.identity_bytes)
    return replace(facts, definition={**facts.definition, "identity": identity})
