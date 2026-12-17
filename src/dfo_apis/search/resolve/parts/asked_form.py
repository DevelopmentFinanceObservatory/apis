from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from dfo_apis.search.models.doors.request import ParsedEntity, ParsedPart

if TYPE_CHECKING:
    from dfo_apis.search.resolve.records.result import RegionResult


def _asked_words(region: RegionResult) -> dict[str, str]:
    """The words resolution read for each ambiguous entity name of `region`
    (``RegionResult.entity_surfaces``), else the name, which its refusal quotes whatever
    the refusal's reason and its ambiguous rows post (`_asked_row`): "Congo" for the name
    "Democratic Republic of the Congo". The result is keyed by name, so two names written
    alike stay two choices."""
    return {e.text: region.entity_surfaces.get(e.text, e.text) for e in region.ambiguous_entities}


def _asked_row(entity: ParsedEntity, asked: Mapping[str, str]) -> ParsedEntity:
    """`entity`, a row of a region's parsed form, posted as the parsed door reads it back
    to the same outcome: an ambiguous name's row posts its asked words (`_asked_words`) as
    its text and the name as its identity (`ParsedEntity.name`), so "aid from Congo to
    Congo" posts two "Congo" rows under two names and asks two choices again. Every other
    row posts as it is."""
    identity = entity.identity
    if identity not in asked:
        return entity
    text = asked[identity]
    return entity.model_copy(update={"text": text, "name": None if text == identity else identity})


def asked_form(region: RegionResult) -> ParsedPart | None:
    """The region's parsed form with each ambiguous row as the parsed door reads it back
    (`_asked_row`, from the region's `_asked_words`): the base its options are built on, so
    posting it resolves the same names to the same refusal."""
    form = region.parsed_form
    if form is None or not (asked := _asked_words(region)):
        return form
    return form.model_copy(
        update={"entities": [_asked_row(entity, asked) for entity in form.entities or ()]}
    )
