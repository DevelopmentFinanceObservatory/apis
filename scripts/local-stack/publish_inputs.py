"""Publish the test fixtures as the release and catalogue the local stack serves: `python
scripts/local-stack/publish_inputs.py`.

A URI that already has one is left alone.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from urllib.parse import urlparse

from upstream import load_fixture

from dfo_data_tools.indexes.origin_catalogue.tables.arc_tables import ArcTables
from dfo_data_tools.indexes.origin_catalogue.tables.un_mirror import UnArc
from tests.data_tools.indexes.origin_catalogue.support import publish_sample, sample_arc_tables
from tests.data_tools.release.support import build_session_release


def _published(uri: str) -> bool:
    root = Path(urlparse(uri).path)
    return root.is_dir() and any(root.iterdir())


def _named_fixture_variables(arcs: ArcTables) -> ArcTables:
    """The sample catalogue leaves these nodes empty, so a card would name a denominator by its
    dcid.
    """
    names = {dcid: stat_var.label for dcid, stat_var in load_fixture().stat_vars.items()}
    named = {
        dcid: (UnArc(property="name", value=names[dcid]),)
        for dcid, held in arcs.base.items()
        if not held and dcid in names
    }
    return replace(arcs, base={**arcs.base, **named})


def main() -> None:
    release_uri = os.environ["GRAPH_RELEASE_URI"]
    catalogue_uri = os.environ["ORIGIN_CATALOGUE_URI"]
    if _published(release_uri):
        print(f"graph release already published at {release_uri}")
    else:
        build_session_release(release_uri)
        print(f"published graph release at {release_uri}")
    if _published(catalogue_uri):
        print(f"origin catalogue already published at {catalogue_uri}")
    else:
        publish_sample(catalogue_uri, arcs=_named_fixture_variables(sample_arc_tables()))
        print(f"published origin catalogue at {catalogue_uri}")


if __name__ == "__main__":
    main()
