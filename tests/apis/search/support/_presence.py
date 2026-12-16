"""The raw presence read a `place.ConsultedPresence` holds, for tests that check what the read
gave. Search reads it only through the wrapper's noting methods."""

from __future__ import annotations

from dfo_apis.search.families.places.place import ConsultedPresence
from dfo_data_tools.materialise.reads.place_scope import DefaultPresence


def raw_presence(presence: ConsultedPresence) -> DefaultPresence:
    """The `DefaultPresence` `presence` wraps."""
    return presence._presence
