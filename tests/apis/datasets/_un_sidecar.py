"""Build a canonical sidecar for UN test datasets."""

from dfo_apis.stores.specs.identity import recompute_identity
from tests.apis.datasets._identity_documents import identity_document


def _sidecar(stat_var: str, places: tuple[str, ...]) -> dict:
    """The canonical definition of `stat_var` at `places`, or binding no entity without any."""
    document = identity_document(stat_var, entities={"observationAbout": places} if places else {})
    return {
        "schema_version": 1,
        "spec_id": recompute_identity(document).spec_id,
        "identity": document,
    }
