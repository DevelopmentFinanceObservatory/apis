from __future__ import annotations

from typing import Literal

from pydantic import Field
from pydantic.json_schema import SkipJsonSchema

from dfo_apis.search.models.terms.base import StrictModel, UndatedText
from dfo_apis.search.models.terms.vocab import DEPARTURE_ORDER, DepartureCode

WHERE_REF = "where:"
"""The `binding_ref` of the `where` token, which carries the subject and the
destination role."""
ORIGIN_REF = "origin:"
"""The `binding_ref` of the token naming the origin role's entities."""


def role_ref(role: str) -> str:
    """The `binding_ref` of the token that names `role`'s entities, open or bound. The
    subject and the destination share the `where` slot, so they read `where:`; the origin
    reads `origin:`."""
    return ORIGIN_REF if role == "origin" else WHERE_REF


UNIT_REF = "unit:"
"""The `binding_ref` of the byline's unit token (axis `unit`). Its options are the Spec's
`resolved.alternative_measures` entries with axis `unit`, and a departure on the price basis
carries this ref."""

SOURCE_REF = "source:"
"""The ref of the byline's source token. The token states it whenever it has text, and
carries it as `binding_ref` only where the answer binds a source slot."""

METHOD_REF = "method:"
"""The `binding_ref` of the byline's method token (axis `method`), present only when the
part's identity binds `measurementMethod`. Its options are the Spec's `facet_options`
entry with axis `measurementMethod`."""


class SideTotal(StrictModel):
    """A published total of one side of the flow, and the year its data stops."""

    role: str = Field(description="the identity's role key on the side")
    refs: list[str] = Field(description="the dcids of the total, as an identity names the side")
    year: int = Field(description="the last year of the total, or its first")


class Departure(UndatedText):
    """One way this part's answer differs from what its request asked, stated
    for people in `text` and for code in `code`, `asked`, and `shown`.

    Departures live on the part (`_PartBase.departures`).
    `spec.resolved.rendered_sentence` states what the answer is, and a
    departure states how that differs from the request that produced it.
    """

    code: DepartureCode = Field(
        description=(
            "what kind of departure this is. 'closest_match': the answer shows the "
            "nearest measure the graph holds, not the one asked; a client draws a "
            "muted 'Closest match:' lead before the heading, and on a candidates part, "
            "whose readings stand in for a measure with no data, once before the first "
            "reading. 'measure_not_applied': "
            "a named measure qualifier was not applied, or, beside 'dataset_defaulted', the "
            "dataset that answers reads another measure than the default datasets read; "
            "shown then names the measure shown, and the text names it and the measure the "
            "default datasets read. 'answer_unconfirmed': the answer may not show what the "
            "question asks for, and the text says whether the measure, a place, a year or a "
            "condition seems to differ. 'codes_summed': a how slot binds a parent code whose "
            "figures add its children, and the data holds a child other than the one the "
            "parent's name means; shown joins the children the figures add, and the text "
            "names each with its code, and, when one child stands alone, the child the "
            "parent's name means that the data does not hold (IATI 'disbursements' read "
            "from expenditure, transaction type 4, alone). 'operation_not_applied': an "
            "operation the request named (a share, a ranking) was not run, so the "
            "amounts behind it are shown. 'breakdown_not_applied': a breakdown the "
            "request named was not applied. The answer shows the total or, where the "
            "series does not mark which places have the role asked for, the places it "
            "covers. "
            "'entity_unavailable': an entity the request named holds no values in the "
            "series the answer reads, one departure per role; for a role the request "
            "named as a group, asked is the request's words for the group and the text "
            "counts the members without values; the text names any source holding values "
            "there that Search does not read. "
            "'member_unavailable': a variable of the answer holds no values under the "
            "source, unit and method a reading reads, so it shows none; asked names those "
            "variables and shown the source read, and the text names that source and its "
            "unit, so each reading of a candidates part states its own; editing the source "
            "or the set binding that names the variables clears it. "
            "'year_unavailable': a named year or range falls outside the years "
            "served. 'modelled_values': the served values are modelled or estimated. "
            "'group_read_as_members': a named group was read as its member "
            "entities; on a flow role the text names the amounts the group's published "
            "total counts that no member holds, and, for a group whose published total "
            "is not its members' sum, says the source publishes its own figure for the "
            "group. 'whole_total_read': a flow side is read as its whole population, the "
            "total its source publishes for every party of that side (official donors (DAC) "
            "for 'official donors', 'all donors', or a donor side the request named nothing "
            "on or summed over); the text says what "
            "the total holds and how to list the side's members: in the question's words "
            "('by donor') on the raw_text door, with open_roles on the others. "
            "'whole_total_unpublished': the request named a whole population ('all donors', "
            "'all recipients') on a side whose dataset publishes no total of it and holds no "
            "party outside it, so the side is left unnamed and the answer covers every party "
            "the dataset holds there; asked is the request's words, and the text names the "
            "dataset. 'official_donors_read': ODA counts official finance, so the donor side "
            "of an ODA measure holds the official donors alone where its dataset also lists "
            "private donors; asked is the request's words for a population it read as the "
            "official donors ('all donors'), or a private donor it named, which has no ODA; "
            "the text counts the private donors left out and points to private development "
            "finance. 'direction_discarded': a flow direction the request's own words "
            "named was not applied. 'organisation_read_as_source': an organisation the request "
            "named as a party to a flow, on an answer whose series has flow roles, is read "
            "as the source of the data, since the data that best matches the question does not "
            "list it as a party to a flow; "
            "asked is the request's words for it; search no longer emits it. 'direction_inferred': a place the request "
            "named without a direction is read on one direction, which over names, for one of "
            "four reasons: an operation runs over the other direction, a place the request "
            "named with a direction stands on the other and data holds the place on this one, "
            "only this direction holds data in the years asked, or a dataset lists the place "
            "among its providers, which the text names. 'organisation_read_as_party': an "
            "organisation the request named is read as "
            "a party to the flow, because the request named it as a party where it could also "
            "be the source, because another source the request named lists it as a party, "
            "because its words name no single source, or because none of the data it "
            "publishes measures what the request asked; asked is the request's words for it, "
            "and the text says which reason; search no longer emits it. "
            "'core_contribution_read': the answer names a multilateral organisation as the "
            "recipient, so its figures are the donor's core contributions to it, which total "
            "ODA counts and a bilateral reading leaves out; shown is the organisation's name. "
            "'dataset_defaulted': the request named no dataset and its years start after the "
            "last year the default dataset publishes, so the answer comes from a dataset that "
            "publishes those years; shown is that dataset's name, and the text names both "
            "datasets and the default's last year. The answering dataset can read the "
            "measure on another basis (gross disbursements where the default reads net "
            "ODA); the part then also carries 'measure_not_applied' naming the measure shown "
            "and the one the default datasets read. "
            "'scope_limited': a no_data answer's check covered "
            "only values the engine chose, which the request did not name; its text "
            "names only what the check covered ('This check covered only ODA.')"
        )
    )
    binding_ref: str | None = Field(
        default=None,
        description=(
            "the identity binding whose edit clears this departure ('when:' for a "
            "year, 'how:<property dcid>' for a measure value, 'where:' or 'origin:' "
            "for a role's entities, 'unit:' for the price basis, 'source:' for the "
            "source); null for a "
            "departure no binding edit clears, such as an "
            "operation the engine does not run. A client links the departure to the "
            "sentence token carrying the same binding_ref when the plan has one; a "
            "candidates or no_data plan, and a how slot the heading leaves silent, may "
            "carry no such token"
        ),
    )
    asked: str | None = Field(
        default=None,
        description="what the request named, in its own wording; null when it named nothing",
    )
    shown: str | None = Field(
        default=None,
        description="what the answer shows instead, as the heading states it; null when nothing",
    )
    text: str = Field(
        min_length=1,
        description=(
            "the departure as one or two short sentences for people: 'You asked for "
            "2030. The data ends in 2024, so this shows 1973 to 2024.' On a no_data "
            "part no text claims the part shows anything. The envelope's composed "
            "sentence carries the same text "
            "as a segment='departure' token after its part's heading and byline, and "
            "so does the rendered_sentence of a part that is not definite"
        ),
    )
    total: SkipJsonSchema[SideTotal | None] = Field(
        default=None,
        exclude=True,
        description=(
            "the total whose year `text` states and `undated` leaves out, where an identity "
            "that reads it differs from the part's in its side and its years alone. Only the "
            "engine sets it, and a dump carries it as it carries `undated`"
        ),
    )
    by_conversion: SkipJsonSchema[Literal[True] | None] = Field(
        default=None,
        exclude=True,
        description=(
            "whether the conversion tables leave the other years out of a part narrowed to "
            "those they hold (`DepartureFact.converted_years`). Only the engine sets it, and "
            "a dump carries it as it carries `undated`"
        ),
    )


def departures_in_precedence_order(departures: list[Departure]) -> list[Departure]:
    """Returns `departures` unchanged when they follow `DepartureCode` precedence order, and
    raises `ValueError` otherwise. A model receiving a departure list validates it with this."""
    ranks = [DEPARTURE_ORDER.index(departure.code) for departure in departures]
    if ranks != sorted(ranks):
        raise ValueError("departures must follow DepartureCode precedence order")
    return departures
