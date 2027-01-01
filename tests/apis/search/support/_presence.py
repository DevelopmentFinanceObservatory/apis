"""The raw presence read behind a `place.ConsultedPresence`."""

from __future__ import annotations

from dfo_apis.search.families.places.place import ConsultedPresence
from dfo_data_tools.materialise.reads.place_scope import DefaultPresence


def raw_presence(presence: ConsultedPresence) -> DefaultPresence:
    return presence._presence
