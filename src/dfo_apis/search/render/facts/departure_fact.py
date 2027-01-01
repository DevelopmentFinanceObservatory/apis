"""The engine's record of one way a part's answer differs from its request, without text.

`dfo_apis.search.retrieval.units.departures` raises these facts. `dfo_apis.search.render.parts.departures` writes each
one's text. The structured values a text states that `asked` and `shown` do not include ride
on fields named for the codes that set them.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from dfo_apis.search.models.terms.vocab import (
    DEPARTURE_ORDER,
    DepartureCode,
    OperationVerb,
    PartyClass,
    UndirectedRule,
)
from dfo_data_tools.platform.vocabulary.roles import (
    RoleAxis,
)

PartyReason = Literal["named_as_party", "named_source", "source_unresolved", "no_own_data"]
"""Why a part reads an organisation the query names as a party to the flow and not as the
source of the data (`region.source_choice.choose_reading`): the query names it as a party
(the extraction states its role) where the source reading was also possible;
another source the query names, which lists it as a party; its words resolving to no single
source; or none of its own data leading the recall of the source reading."""

type ContributionRecipient = Literal["party", "total", "residual"]
"""What the multilateral recipient of a `core_contribution_read` answer is
(`code_index.types.PartyKind`): a multilateral organisation, the DAC's total over
multilateral agencies, or the DAC's line for the agencies it does not name."""


Unconfirmed = Literal["measure", "place", "year", "condition", "part"]


@dataclass(frozen=True, slots=True)
class UndirectedReading:
    """The flow axis a place named without a direction is read on, and the rule that settled
    it (`region.undirected.settle_undirected_axis`). `listed_by` is the datasets, by dcid,
    that each declare every place of the set a provider where `rule` is `declaration`, and
    empty otherwise."""

    axis: RoleAxis
    rule: UndirectedRule
    listed_by: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class StatedDirection:
    """The `direction_inferred` departure an answer states, with what a rebuilt part needs to
    state it again (`engine.asked.restated_direction`): the places the answer binds for the
    words it names (`RegionResult.entity_refs`), and the datasets, by dcid, that declare them
    a provider where the reading is `declaration` (`UndirectedReading.listed_by`)."""

    fact: DepartureFact
    places: tuple[str, ...]
    listed_by: tuple[str, ...] = ()


@dataclass(frozen=True)
class UnservedMembers:
    """The members of one set the request named that the data has no values for, on a
    role that binds every member of the set beside other places.

    `label`, `dcid` and `size` are the set's label, its node's dcid (`EntityGroup.ref`) and
    its member count, `asked` the request's words for it, and `entities` the names of
    its members without values, in the answer's entity order. `noun` names one member of a
    party read through its agencies ("agency"), None for a set of places.
    """

    label: str
    dcid: str | None
    size: int
    asked: str
    entities: tuple[str, ...]
    noun: str | None = None


@dataclass(frozen=True, slots=True)
class SummedCode:
    """One code of a `codes_summed` departure: its short name ("expenditure") and its
    classification code ("4"), `None` for a code the system does not give any number."""

    name: str
    code: str | None


@dataclass(frozen=True)
class DepartureFact:
    """One way a part's answer differs from its request, for code.

        `asked` is what the request named, in its wording. `shown` is what the answer
        shows instead, when the engine contains it as text. Either is `None` when there is
        nothing to state.

        The remaining fields are set by the codes named on each, and are `None` (or `False`)
        on every other code:

        - `verb` (`operation_not_applied`): the operation the request named.
        - `party_reason` (`organisation_read_as_party`): why the answer reads the organisation
          as a party (`PartyReason`); `shown` then names, for `named_source`, the other sources
          the request named that list it as a party, in the request's words.
        - `over` (`breakdown_not_applied`, `direction_discarded`, `direction_inferred`,
          `whole_total_read`): the flow axis the request broke the answer down by, named the
          place on, the axis the answer reads a place named without a direction on, or the side
          the answer reads as its whole population.
        - `places` (`breakdown_not_applied`): how many places the answer names, where its
          series declares no role and so does not mark which are the givers `asked` for
          ("donors", "creditors"). None where the answer is the total over `over`.
        - `read_by` (`direction_inferred`): why the answer reads the place on `over`.
        - `listed_by` (`direction_inferred`): where `read_by` is `declaration`, the name of the
          dataset that lists the place among its providers, which the text names and which
          need not be the dataset the answer reads. The departure's `shown` stays `None`.
        - `entities` (`entity_unavailable`, `whole_total_read`): the names of the entities the
          data has no values for, in the answer's entity order; or, for a whole population
          read as a union of totals, the names of those totals.
        - `sets` (`entity_unavailable`): on a role that binds the members of sets the request
          named beside other places, each set with the members the data has no values for.
          `entities` then names only the places the request named one by one.
        - `group`, `group_size` and `group_dcid` (`entity_unavailable`,
          `group_read_as_members`): the label, the member count and the node's dcid
          (`EntityGroup.ref`) of the group the request named for the role, when
          it named one; `asked` is then the request's words for the group, `None` on a
          door that contains none.
        - `group` (`whole_total_read`): the label of the whole population the side reads
          (`EntityGroup.label`); `asked` is the request's words for it, `None` when the
          request named nothing on the side or its door has no words.
        - `whole_of` (`whole_total_read`): the classes of party the population covers
          (`EntityGroup.whole_of`).
        - `side_classes` (`whole_total_read`): the classes of party, totals aside, the answer's
    dataset covers on the side (`EntityGroup.side_classes`).
        - `inferred` (`whole_total_read`): the request named nothing on the side, so the answer
          read it whole. False on a door that has no words of the request (a resubmit).
        - `members_in_words` (`whole_total_read`): the part's door asks for a side's members in
          the question's words (`"for each donor"`), as the raw-text door does, where the other doors
          post `open_roles`.
        - `shown`, `over` and `whole_of` (`whole_total_unpublished`): the name of the dataset
          that publishes no total of the whole population the request named, the side it
    leaves unnamed, and the classes of party the dataset covers there; `asked` is the
          request's words for the population.
        - `shown`, `group_size`, `group_dcid`, `totalled`, `asked` and `named`
          (`official_donors_read`): the name of the dataset whose official providers the provider
          side reads, the count of private providers it leaves out (None where it leaves out
          none but a total), the private providers' total it leaves out (None where it leaves
          out none), whether the side sums the official providers in place of listing them, the
          request's words for a population containing private providers or for a private provider it
          named (None where it named neither), and whether `asked` names one provider.
        - `excluded` (`group_read_as_members`): the labels of the residuals the total of the
          group counts beside its members ("Africa, unallocated by country (DAC)"), which the
    members leave out, in the code index's order. Empty for a group with no total.
        - `included` (`group_read_as_members`): the labels of the residuals the role binds
          beside the members, where the part sums the group with them (`scope.region`), in the
          answer's entity order.
        - `parties`, `sources` and `party_noun` (`group_read_as_members`): for a group read
          through its `parentEntity` closure, a country a dataset publishes through its agencies
          ("the UK" on IATI), the names of the parties the role binds in the answer's entity
          order, the labels of the datasets that publish them on the role's axis, and the noun of
          the role those datasets declare there ("agency"). `shown` then joins the parties' names.
          Empty, and `None`, for a group read as its members.
        - `sum_differs` (`group_read_as_members`): a dataset the answer serves publishes, on the
          role's flow axis, its figure for the group, which can differ from one built from its
          members (`PartyRow.sums_members` false).
        - `members` (`member_unavailable`): the labels of the variables the answer's one group
          leaves out, in member order; `asked` joins them and `shown` names the source the
          answer reads.
        - `unit` (`member_unavailable`): the name of the unit the answer reads, as its served
    indicators include it, when they include one.
    - `sources` (`entity_unavailable`): the names of sources that provide values for the
          entities but that Search does not read, because the origin registry withholds them.
        - `latest_years` (`entity_unavailable`): on a `latest` request, the first and last
          years of the latest period the answer serves (`ResolvedSpec.coverage.window`), in
          which the data has no values for the entities.
        - `unasked` (`entity_unavailable`, `member_unavailable`, `group_read_as_members`): the part
          describes a stored dataset, so no request named what it states.
        - `readings` (`closest_match`): the part shows several readings in place of the
    measure asked, each a measure present in the data.
        - `requested_years` (`year_unavailable`): the requested first and last years, either
          open.
    - `data_years` (`year_unavailable`): the first and last years represented in the data.
        - `converted_years` and `limited_by` (`year_unavailable`): on an answer a unit request
    converts over fewer years than the data covers, the first and last years the
          conversion covers, and the table that leaves the rest out (exchange rates or
          deflators). `data_years` is then the years the data serves before the conversion.
        - `covered_years` and `limited_by` (`year_unavailable`): on an answer a scope option
          the request's words asked for serves over fewer years than asked
          (`OptionAvailability.status` partial), the runs of years the option covers, and what
          leaves the rest out: the imputed multilateral line of the inclusive provider scope,
          or the published total a provider option reads. None when the option's reason names
          neither. `shown` is the run the answer serves.
        - `limited_by` `whole_total`, `over` and `whole_of` (`year_unavailable`): on an answer
          that lists the members of a side because the source's total of the side, covering the
          `whole_of` classes, has no point in the requested years, though the members do.
          `total` is the parties the side binds to read that total.
    `data_years` is then the years covered by the total.
        - `limited_by` `passed_over` (`year_unavailable`): on an answer to a span counted back
          from now that shows fewer years than the span counts, since a range reaching further
          back would elect a different member; `shown` is the years it shows, and `data_years`
          the years with data when its newest year lies over `trailing_stale_years` before
          now, else `None`.
        - `omitted_years` (`year_unavailable`): on an answer a constant-price unit request
          converts, each entity whose rows a missing deflator leaves out, by name, with the
          years it leaves out and the years it keeps, in the order the text names them.
    `omitted_unnamed` counts the entities it leaves out that no named entity covers, and
          `omission_undecided` marks an answer whose conversion may leave out rows when the
          loaded tables cannot say whose. It names no entity.
    - `some_series` (`modelled_values`): only some of the served indicators are modelled.
        - `projected_years` (`modelled_values`): on an answer whose window opted in to
          projections, the first and last projected years it serves; `sources` then names the
          sources projecting them, by display name, empty when none has one.
        - `limits` (`scope_limited`): the values a no-data check covered that the request did
          not name, each as the code index names it.
        - `values` (`measure_not_applied`): when `asked` is `None`, what the answer does not
          apply: on a door that has no words (a resubmit) the names of the posted values, and
          for a dropped value no name exists for its slot's words ("a requested gender
          value"); on an answer from a dataset defaulted to after the default's last year, the
          measure the default datasets read, with `shown` the measure the answer shows. With
          `left_out`, the organisations the request asked to leave out that the answer counts,
          or may count unless `counted`, as parties to the money.
        - `left_out` (`measure_not_applied`): `asked` is the request's words for something it
          asked to leave out ("excluding humanitarian aid"), which the answer does not.
        - `summed`, `code_noun` and `absent` (`codes_summed`): the codes of a bound parent whose
          data the answer sums, in the parent's declared order; the noun of their code system
          ("transaction type"), and the child the parent's name means when the data contains none
          of it (`DeclaredParent.named_for`), else `None`. `shown` joins the summed names.
        - `recipient` (`core_contribution_read`): what the multilateral recipient `shown` names
          is, which the text words its numbers by.
        - `defaulted_from` and `last_year` (`dataset_defaulted`): the labels of the datasets the
          part reads by default, and the last year they publish at any place, before the start
          of the years asked. `shown` is the label of the dataset that answers.
        - `unconfirmed` (`answer_unconfirmed`): what the question and the
          answer seem to differ in (`answer_check.unconfirmed_facts`).
    """

    code: DepartureCode
    binding_ref: str | None
    asked: str | None = None
    shown: str | None = None
    verb: OperationVerb | None = None
    party_reason: PartyReason | None = None
    over: RoleAxis | None = None
    places: Literal["none", "one", "many"] | None = None
    entities: tuple[str, ...] = ()
    sets: tuple[UnservedMembers, ...] = ()
    members: tuple[str, ...] = ()
    unit: str | None = None
    group: str | None = None
    group_size: int | None = None
    group_dcid: str | None = None
    excluded: tuple[str, ...] = ()
    included: tuple[str, ...] = ()
    sum_differs: bool = False
    parties: tuple[str, ...] = ()
    party_noun: str | None = None
    whole_of: tuple[PartyClass, ...] = ()
    total: tuple[str, ...] = ()
    side_classes: tuple[PartyClass, ...] = ()
    inferred: bool = False
    members_in_words: bool = False
    sources: tuple[str, ...] = ()
    latest_years: tuple[int, int] | None = None
    readings: bool = False
    requested_years: tuple[int | None, int | None] | None = None
    data_years: tuple[int, int] | None = None
    converted_years: tuple[int, int] | None = None
    limited_by: (
        Literal[
            "exchange_rates",
            "deflators",
            "imputed_multilateral",
            "published_total",
            "whole_total",
            "passed_over",
        ]
        | None
    ) = None
    covered_years: tuple[tuple[int, int], ...] = ()
    omitted_years: tuple[tuple[str, tuple[int, ...], tuple[int, ...]], ...] = ()
    omitted_unnamed: int = 0
    omission_undecided: bool = False
    some_series: bool = False
    projected_years: tuple[int, int] | None = None
    limits: tuple[str, ...] = ()
    values: tuple[str, ...] = ()
    unasked: bool = False
    left_out: bool = False
    counted: bool = False
    summed: tuple[SummedCode, ...] = ()
    code_noun: str | None = None
    absent: SummedCode | None = None
    read_by: UndirectedRule | None = None
    listed_by: str | None = None
    recipient: ContributionRecipient | None = None
    defaulted_from: tuple[str, ...] = ()
    last_year: int | None = None
    totalled: bool = False
    named: bool = False
    unconfirmed: Unconfirmed | None = None


def ordered_facts(facts: Iterable[DepartureFact]) -> tuple[DepartureFact, ...]:
    """`facts` without repeats, in `DEPARTURE_ORDER`, raise order kept within a code. An
    `official_donors_read` that quotes the request's words (`asked`) stands in for the one of
    its side that quotes none, which the Spec alone states."""
    distinct = dict.fromkeys(facts)
    asked = {
        fact.binding_ref
        for fact in distinct
        if fact.code == "official_donors_read" and fact.asked is not None
    }
    kept = [
        fact
        for fact in distinct
        if not (
            fact.code == "official_donors_read" and fact.asked is None and fact.binding_ref in asked
        )
    ]
    return tuple(sorted(kept, key=lambda fact: DEPARTURE_ORDER.index(fact.code)))
