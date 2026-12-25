"""The dataset an option beside an answer would read if it were picked.

An option of a menu can state the rows and the years of the answer a pick of it gives, and an
option of a scope choice the years. That answer is another dataset than the Spec that holds the
option, and the option does not name it. The search door mints its id from the Spec's identity with
the option bound, and `/v2/datasets` from the same edit of the dataset it stores. A pick is therefore
looked up under every identity of its content, and under the edit of every identity the Spec's own
content has (`dataset_forms`), whichever version the request issues. The set of withdrawn datasets
can hold any one of those ids.

A departure can state the year another dataset stops, the source's total of a side the part lists
member by member. Its id is worked out the same way.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass
from functools import partial
from typing import Final, Literal, Self

from dfo_apis.search.families.dataset_forms import FormUnknown, dataset_forms
from dfo_apis.search.models.parts.departure import Departure, SideTotal
from dfo_apis.search.models.spec.coverage import CoverageBare
from dfo_apis.search.models.spec.options import EntityOptions, SlotOption, SlotOptions
from dfo_apis.search.models.spec.scope import (
    DerivedWhole,
    Option,
    PartScope,
    ScopeAxis,
    ScopeChoice,
    SideBinding,
    SlotBinding,
)
from dfo_apis.search.models.spec.spec import Spec
from dfo_apis.search.models.spec.spec_id import unrecorded_spec_id
from dfo_apis.search.models.terms.identity import (
    BaseIdentity,
    IdentityWindow,
    IdentityWindowAll,
    IdentityWindowLatest,
    IdentityWindowRange,
)
from dfo_apis.search.scope.edits import ScopeTableError, apply_binding
from dfo_apis.stores.specs.issued import issuing
from dfo_apis.stores.specs.v2 import FamilyUnplaced
from search.engine.events import EntityOptionsEvent, PlaceOptionsEvent, SlotOptionsEvent
from search.engine.withheld_fields import log_failure

type Menu = SlotOptions | EntityOptions | SlotOptionsEvent | EntityOptionsEvent | PlaceOptionsEvent

type OptionAxis = tuple[Literal["slot", "side"], str]
"""What a pick of a menu's option binds: a constraint slot's property, or an engine role."""

type _Key = tuple[str, str, str, str]
"""An option: its Spec's id, its kind, what it binds and the value or option id."""

MENU_EVENTS: Final = (SlotOptionsEvent, EntityOptionsEvent, PlaceOptionsEvent)


@dataclass(frozen=True, slots=True)
class Content:
    """What a dataset holds, whichever identity states it: `identity`, one of them, with what
    else `dataset_forms` reads."""

    identity: BaseIdentity
    sources: tuple[str, ...] = ()
    unbound: frozenset[str] | None = None

    @classmethod
    def of(cls, spec: Spec) -> Self:
        """That of `spec`, whose slots name the properties its identity leaves unbound."""
        return cls(
            spec.definition.identity,
            tuple(source.ref for source in spec.resolved.trace.resolved_sources),
            frozenset(
                slot.key.property.ref
                for slot in spec.resolved.slots
                if slot.binding.kind == "unbound" and slot.key.property is not None
            ),
        )

    def forms(self, identity: BaseIdentity | None = None) -> dict[str, BaseIdentity]:
        """Every identity of the dataset, by id, or of `identity`, an edit of it."""
        return dataset_forms(identity or self.identity, sources=self.sources, unbound=self.unbound)


class Picks:
    """The datasets that picks of one answer's options read, each id worked out once.

    `shown` learns the identity of each Spec it is given, and `learn` that of a dataset whose
    options are listed without an answer. The menus and departures sent after the answer name
    their Spec by id alone (`shown_menu`, `departures`). An option whose id
    cannot be worked out because of a fault loses its figures. `faulted` says so, and leaving
    the context logs one line for them all."""

    def __init__(self) -> None:
        self._contents: dict[str, Content] = {}
        self._forms: dict[tuple[str, str], dict[str, BaseIdentity]] = {}
        self._ids: dict[_Key, frozenset[str]] = {}
        self._faults: dict[_Key, Exception] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        if self._faults:
            first = next(iter(self._faults.values()))
            log_failure(first, "option_without_figures", options=len(self._faults))

    def faulted(self, spec_ids: Collection[str] | None = None) -> bool:
        """Whether a fault left an option of the Specs `spec_ids`, or of any, without figures."""
        return any(spec_ids is None or key[0] in spec_ids for key in self._faults)

    def learn(self, spec_id: str, content: Content) -> None:
        """Keep `content`, the one a pick of an option of `spec_id` edits."""
        self._contents.setdefault(spec_id, content)

    def ids_of(self, spec: Spec) -> frozenset[str]:
        """Every id of the dataset of `spec`, and none when they cannot be told. That is a fault,
        logged here, except where nothing tells its version 1 form."""
        self.learn(spec.spec_id, Content.of(spec))
        try:
            return frozenset(self._content_forms(spec.spec_id, spec.definition.identity))
        except FormUnknown:
            return frozenset()
        except Exception as exc:
            log_failure(exc, "answer_without_figures")
            return frozenset()

    def shown[S: Spec](self, spec: S, withdrawn: frozenset[str] | None) -> S:
        """`spec` with no row count or years on an option whose pick reads a dataset of
        `withdrawn`, or on any option when it is None, and `spec` itself when nothing changes."""
        self.learn(spec.spec_id, Content.of(spec))
        resolved = spec.resolved
        update: dict[str, object] = {}
        for name in ("slot_options", "entity_options"):
            held = getattr(resolved, name)
            menus = [self.shown_menu(menu, spec.spec_id, withdrawn) for menu in held]
            if any(new is not old for new, old in zip(menus, held, strict=True)):
                update[name] = menus
        if resolved.scope_choices is not None:
            scope = self._shown_scope(resolved.scope_choices, spec.spec_id, withdrawn)
            if scope is not resolved.scope_choices:
                update["scope_choices"] = scope
        if not update:
            return spec
        return spec.model_copy(update={"resolved": resolved.model_copy(update=update)})

    def shown_menu[M: Menu](self, menu: M, spec_id: str, withdrawn: frozenset[str] | None) -> M:
        """`menu` of the Spec `spec_id` as `shown` leaves it."""
        options = self.shown_options(menu.options, _menu_axis(menu), spec_id, withdrawn)
        if all(new is old for new, old in zip(options, menu.options, strict=True)):
            return menu
        return menu.model_copy(update={"options": options})

    def shown_options(
        self,
        options: Sequence[SlotOption],
        axis: OptionAxis,
        spec_id: str,
        withdrawn: frozenset[str] | None,
    ) -> list[SlotOption]:
        """The `options` of `axis` of the dataset `spec_id`, each without its row count and years
        where its pick reads a dataset of `withdrawn`, or where `withdrawn` is None."""
        return [
            _without_figures(option)
            if states_figures(option)
            and self._withdrawn((spec_id, *axis, _ref(option)), withdrawn, self._bound)
            else option
            for option in options
        ]

    def departures(
        self,
        departures: Sequence[Departure],
        spec_ids: Sequence[str],
        withdrawn: frozenset[str] | None,
    ) -> list[Departure]:
        """The `departures` of a part answering with the Specs `spec_ids`, without the year of a
        total whose dataset is in `withdrawn`."""
        return [
            departure.model_copy(update={"text": departure.undated, "undated": None, "total": None})
            if departure.undated is not None
            and self._total_withdrawn(departure.total, spec_ids, withdrawn)
            else departure
            for departure in departures
        ]

    def _total_withdrawn(
        self, total: SideTotal | None, spec_ids: Sequence[str], withdrawn: frozenset[str] | None
    ) -> bool:
        """Whether a dataset that reads `total` in place of a side of one of `spec_ids` is
        withdrawn. A total the departure does not name counts as one, unless none is."""
        if withdrawn is not None and not withdrawn:
            return False
        if total is None or not spec_ids:
            return True

        def edits(key: _Key) -> Iterator[Callable[[], BaseIdentity]]:
            content = self._contents.get(key[0])
            if content is None:
                return
            for base in self._edited(key[0], content.identity):
                for window in _total_windows(base, total.year):
                    yield partial(_read_whole, base, total, window)

        return any(
            self._withdrawn((spec_id, "total", total.role, ",".join(total.refs)), withdrawn, edits)
            for spec_id in spec_ids
        )

    def _shown_scope(
        self, scope: PartScope, spec_id: str, withdrawn: frozenset[str] | None
    ) -> PartScope:
        """`scope` with no years on an option whose pick reads a dataset of `withdrawn`. The
        years of the option in force are the answer's own."""
        choices = []
        for choice in scope.choices:
            options = [
                _without_years(option)
                if option.option_id != choice.active
                and _years_stated(option)
                and self._withdrawn(
                    (spec_id, "scope", choice.axis, option.option_id),
                    withdrawn,
                    lambda _key, choice=choice, option=option: _switches(
                        scope, choice, option, partial(self._edited, spec_id)
                    ),
                )
                else option
                for option in choice.options
            ]
            changed = any(new is not old for new, old in zip(options, choice.options, strict=True))
            choices.append(choice.model_copy(update={"options": options}) if changed else choice)
        update: dict[str, object] = {}
        if any(new is not old for new, old in zip(choices, scope.choices, strict=True)):
            update["choices"] = choices
        if (derived := scope.derived) is not None and self._part_withdrawn(
            scope, derived, spec_id, withdrawn
        ):
            update["derived"] = derived.model_copy(update={"years": None, "members": None})
        return scope.model_copy(update=update) if update else scope

    def _part_withdrawn(
        self,
        scope: PartScope,
        derived: DerivedWhole,
        spec_id: str,
        withdrawn: frozenset[str] | None,
    ) -> bool:
        """Whether the part that `scope` is the whole of reads a dataset of `withdrawn`. `derived`
        names the part by one id, whose identity is compiled again to know the others."""
        if (derived.years is None and derived.members is None) or withdrawn == frozenset():
            return False

        def part(_: _Key) -> Iterator[Callable[[], BaseIdentity]]:
            for form in self._edited(spec_id, _part_of(scope, derived)):
                yield partial(_itself, form)

        return self._withdrawn(
            (spec_id, "part", derived.axis, derived.part.spec_id), withdrawn, part
        )

    def _bound(self, key: _Key) -> Iterator[Callable[[], BaseIdentity]]:
        """The identity a pick of a menu's option gives."""
        spec_id, kind, bound, ref = key
        content = self._contents.get(spec_id)
        if content is None or not bound or not ref:
            return
        binding = (
            SlotBinding(slot=bound, state="value", refs=[ref])
            if kind == "slot"
            else SideBinding(role=bound, refs=[ref])
        )
        for base in self._edited(spec_id, content.identity):
            yield partial(apply_binding, base, binding, ())

    def _edited(self, spec_id: str, identity: BaseIdentity) -> tuple[BaseIdentity, ...]:
        """The identities a pick beside `identity`, one the Spec `spec_id` states, is applied to:
        every one its content has."""
        return tuple(self._content_forms(spec_id, identity).values())

    def _content_forms(self, spec_id: str, identity: BaseIdentity) -> dict[str, BaseIdentity]:
        """Every form of `identity`, one the Spec `spec_id` states, worked out once."""
        key = spec_id, identity.model_dump_json()
        if key not in self._forms:
            self._forms[key] = self._contents[spec_id].forms(identity)
        return self._forms[key]

    def _withdrawn(
        self,
        key: _Key,
        withdrawn: frozenset[str] | None,
        edits: Callable[[_Key], Iterable[Callable[[], BaseIdentity]]],
    ) -> bool:
        """Whether one of the identities `edits` gives for `key` is that of a withdrawn dataset.
        A pick whose datasets cannot be told is taken to read one."""
        if withdrawn is None:
            return True
        if key not in self._ids:
            self._ids[key] = self._worked_out(key, edits)
        ids = self._ids[key]
        return not ids or not withdrawn.isdisjoint(ids)

    def _worked_out(
        self, key: _Key, edits: Callable[[_Key], Iterable[Callable[[], BaseIdentity]]]
    ) -> frozenset[str]:
        """The ids of the identities `edits` gives, less those of an edit the identity does not
        take, and of every other identity the content of a version 1 one has. None at all when one
        cannot be worked out: it can be the withdrawn dataset's. That is a fault, except where no
        one dataset family holds the edited identity, or nothing tells its version 1 form."""
        ids: set[str] = set()
        try:
            # An edit of a version 2 identity is read as one on `/api` too.
            with issuing(2):
                for edited in edits(key):
                    with suppress(ScopeTableError):
                        identity = edited()
                        if identity.identity_version == 2:
                            ids.add(unrecorded_spec_id(identity))
                        else:
                            ids |= self._contents[key[0]].forms(identity).keys()
        except (FamilyUnplaced, FormUnknown, PartUnknown):
            return frozenset()
        except Exception as exc:
            self._faults[key] = exc
            return frozenset()
        return frozenset(ids)


class PartUnknown(Exception):
    """No options of a whole compile to the part it names."""


def _part_of(scope: PartScope, derived: DerivedWhole) -> BaseIdentity:
    """The identity of the part that `scope` is the whole of: the option the part held on the
    axis the whole switched, every other option of the whole, and the parties `derived` gives the
    part.

    Raises:
        PartUnknown: that identity has another id than `derived` gives the part.
    """
    picked = {choice.axis: _option(choice, choice.active) for choice in scope.choices}
    for choice in scope.choices:
        if choice.axis == derived.axis:
            picked[choice.axis] = _option(choice, derived.part.option_id)
    whole = _compiled(scope, scope.base.identity, picked)
    sides = derived.part.populations
    for sided in (whole.open_roles, scope.compiled.identity.open_roles):
        opened = sorted({*(sided or ())} - sides.keys())
        part = whole.model_copy(
            update={
                "entities": sides,
                "open_roles": opened or None,
                "party_totals": whole.party_totals if opened else None,
            }
        )
        if unrecorded_spec_id(part) == derived.part.spec_id:
            return part
    raise PartUnknown


def _option(choice: ScopeChoice, option_id: str) -> Option | None:
    return next((option for option in choice.options if option.option_id == option_id), None)


def _compiled(
    scope: PartScope, base: BaseIdentity, picked: Mapping[ScopeAxis, Option | None]
) -> BaseIdentity:
    """`base` with the option `picked` gives each axis bound, in the order of the choices, as
    `scope.compile` edits them."""
    for choice in scope.choices:
        if (option := picked.get(choice.axis)) is not None:
            base = apply_binding(base, option.binding, [o.binding for o in choice.options])
    return base


def _itself(identity: BaseIdentity) -> BaseIdentity:
    return identity


def _ref(option: SlotOption) -> str:
    return option.value.ref.ref if option.value.ref is not None else ""


def _menu_axis(menu: Menu) -> OptionAxis:
    if isinstance(menu, SlotOptions | SlotOptionsEvent):
        return "slot", menu.key.property.ref if menu.key.property is not None else ""
    role = "observationAbout" if isinstance(menu, PlaceOptionsEvent) else menu.role
    return "side", role or ""


def _total_windows(identity: BaseIdentity, year: int) -> list[IdentityWindow]:
    """The years a question about a total can ask for and be answered up to `year`: those
    `identity` asks for, every year, the latest, and `year` alone, which the latest elects."""
    return [
        identity.requested_window,
        IdentityWindowAll(),
        IdentityWindowLatest(),
        IdentityWindowRange(start_year=year, end_year=year),
    ]


def _read_whole(identity: BaseIdentity, total: SideTotal, window: IdentityWindow) -> BaseIdentity:
    """`identity` reading `total` on its side over the years `window`."""
    whole = apply_binding(identity, SideBinding(role=total.role, refs=total.refs), ())
    return whole.model_copy(update={"requested_window": window})


def states_figures(option: SlotOption) -> bool:
    """Whether `option` states rows or years, beyond whether it has data."""
    held = option.coverage
    return option.served_rows is not None or (
        held is not None and held != CoverageBare(has_data=held.has_data)
    )


def _without_figures(option: SlotOption) -> SlotOption:
    """`option` without its rows and years. Whether it has data stays, as in the answer of a
    withdrawn dataset."""
    held = option.coverage
    return option.model_copy(
        update={
            "served_rows": None,
            "served_rows_exact": None,
            "coverage": None if held is None else CoverageBare(has_data=held.has_data),
        }
    )


def _years_stated(option: Option) -> bool:
    return bool(option.availability.years) or getattr(option.binding, "window", None) is not None


def _without_years(option: Option) -> Option:
    update: dict[str, object] = {
        "label": option.undated or option.label,
        "undated": None,
        "availability": option.availability.model_copy(update={"years": None}),
    }
    if getattr(option.binding, "window", None) is not None:
        update["binding"] = option.binding.model_copy(update={"window": None})
    return option.model_copy(update=update)


def _switches(
    scope: PartScope,
    choice: ScopeChoice,
    option: Option,
    edited_bases: Callable[[BaseIdentity], tuple[BaseIdentity, ...]],
) -> Iterator[Callable[[], BaseIdentity]]:
    """The identities a switch to `option` can compile to. The search door compiles over the
    base and `/v2/datasets` over the compiled identity, which differ where a composite asked for
    the latest year elected one. `edited_bases` gives the identities an edit of each is applied
    to. An axis settled by default can also move to another of its
    options, when its active one conflicts with `option`. The answer does not say which
    options conflict, so each move counts, and an option can lose its years over a dataset that
    a switch to it would not reach."""

    moves: list[dict[ScopeAxis, Option]] = [{}]
    for other in scope.choices:
        if other.axis != choice.axis and other.provenance == "default":
            moves += [
                {other.axis: moved}
                for moved in other.options
                if moved.option_id != other.active and moved.availability.status == "available"
            ]
    bases = [scope.base.identity]
    if scope.compiled.identity != scope.base.identity:
        bases.append(scope.compiled.identity)
    for base in (form for held in bases for form in edited_bases(held)):
        for move in moves:
            yield partial(_compiled, scope, base, {**move, choice.axis: option})


__all__ = ["MENU_EVENTS", "Content", "OptionAxis", "Picks", "states_figures"]
