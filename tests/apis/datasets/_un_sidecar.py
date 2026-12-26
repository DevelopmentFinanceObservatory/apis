"""Build a canonical sidecar for UN test datasets."""

from dfo_apis.datasets.identities.adapter import build_identity_document
from dfo_apis.datasets.identities.shape import resolve_shape
from dfo_apis.datasets.models.options import Scope
from dfo_apis.stores.specs.identity import recompute_identity
from dfo_data_tools.indexes.origin_catalogue.serving.graph import OriginGraphClient


def _sidecar(graph: OriginGraphClient, stat_var: str, places: tuple[str, ...]) -> dict:
    """The canonical definition of `stat_var` at `places`, or binding no entity without any."""
    shape = resolve_shape(f"dcid:{stat_var}", graph=graph)
    scope = Scope(entities={"observationAbout": list(places)}) if places else Scope()
    document = build_identity_document(shape, scope=scope)
    return {
        "schema_version": 1,
        "spec_id": recompute_identity(document).spec_id,
        "identity": document,
    }
