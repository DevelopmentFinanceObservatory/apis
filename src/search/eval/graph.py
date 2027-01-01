"""Graph access for the Search eval checks. Calls raise on network or API errors, which checks
record as `infra_error`.
"""

from typing import Protocol

from dfo_data_tools.datacommons.graph.wire.facets import Facet


class GraphClient(Protocol):
    def exists_batch(self, dcids: list[str]) -> set[str]: ...

    def observation_facets_batch(
        self, stat_vars: list[str], entities: list[str], needs_dates: bool = False
    ) -> dict[str, dict[str, list[Facet]]]:
        """A pair without facets is absent or empty."""
        ...
