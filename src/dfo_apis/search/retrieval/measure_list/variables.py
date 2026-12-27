"""The variables of a measure."""

from __future__ import annotations

from dfo_apis.search.retrieval.measure_list.catalogue import Catalogue, Measure
from dfo_apis.search.retrieval.measure_list.words import WORD_LISTS


def is_aid(measure: Measure) -> bool:
    """Whether the variables of `measure` share a value of an aid or debt property."""
    return measure.property in WORD_LISTS.aid_properties


def dcids_of(catalogue: Catalogue, measure: int) -> tuple[str, ...]:
    """The dcid of every variable of `measure`, and for an aid measure of the measures it
    includes."""
    members = (
        _with_narrower(catalogue, measure) if is_aid(catalogue.measures[measure]) else [measure]
    )
    return tuple(dict.fromkeys(dcid for member in members for dcid in catalogue.dcids(member)))


def _with_narrower(catalogue: Catalogue, measure: int) -> list[int]:
    """`measure` and the measures of the values its own value includes, at any depth."""
    record = catalogue.measures[measure]
    included = {record.value}
    waiting = [record.value]
    while waiting:
        wider = waiting.pop()
        narrower = {value for value, above in catalogue.broader.items() if wider in above}
        waiting.extend(narrower - included)
        included |= narrower
    return [
        number
        for number, other in enumerate(catalogue.measures)
        if other.property == record.property and other.value in included
    ]
