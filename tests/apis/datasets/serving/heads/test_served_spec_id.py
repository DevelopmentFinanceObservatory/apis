"""Canonical dataset IDs used by the shared head readers."""

from __future__ import annotations

from dfo_apis.datasets.serving.heads.kinds.spec_id import served_spec_id
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_apis.stores.specs.reader import StoredDefinition
from dfo_data_tools.indexes.code_index.model.shared import get_index
from tests.apis.datasets._canonical_identity_doubles import _identity as _aid_identity


def test_served_spec_id_is_the_canonical_id_a_stored_read_keys_its_head_on() -> None:
    posted = recompute_identity(_aid_identity(pins_bound=False))
    canonical = recompute_identity(_aid_identity(pins_bound=True))
    definition = StoredDefinition(
        spec_id=posted.spec_id,
        schema_version=1,
        identity=_aid_identity(pins_bound=False),
        identity_bytes=posted.identity_bytes,
        identity_digest=posted.identity_digest,
    )

    assert served_spec_id(definition, code_index=get_index()) == canonical.spec_id
