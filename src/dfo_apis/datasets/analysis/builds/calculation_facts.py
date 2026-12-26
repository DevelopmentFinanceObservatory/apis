"""What a calculation states of itself and stores nowhere: its `sentence`, its `citation` and its
`dimensions`, rendered at each read from the versions and the definitions under it.

- `sentence` is what the last step does and to what, in the words that the description of a card
  gives that step (`variable_names.CalculationWords.sentence`).
- `citation` is what the base versions under it cite, each entry once, in the order they are read.
- `dimensions` are the columns of its rows, each with the axis and the noun that the base versions
  give it. No version of a calculation records how many members a column has, so none has a `count`.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from dfo_spec_kit.identity.core import IdentityError

from dfo_apis.datasets.analysis.builds.lines import (
    PARTY_WORDS,
    base_lines,
    party_word,
    variables_between_parties,
)
from dfo_apis.datasets.analysis.builds.variable_names import calculation_words, naming_of
from dfo_apis.stores.database.stored_facts import AMOUNT_COLUMNS
from dfo_apis.stores.specs.errors import SpecRegistryError
from dfo_data_tools.datacommons.graph.errors import GraphReadError
from dfo_data_tools.description.text.steps_text import code_noun
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.platform.vocabulary.roles import RoleNoun

if TYPE_CHECKING:
    from dfo_apis.datasets.analysis.builds.variable_names import ReadLineage
    from dfo_apis.datasets.serving.builds.publisher_names import LabelLookup
    from dfo_apis.stores.database.v2_versions import Naming, Version

logger = logging.getLogger(__name__)

# The members of a preview row that are no column of the version (`build.derived_facts`).
_NOT_COLUMNS = frozenset({"period", "variable", "value", *AMOUNT_COLUMNS})
_YEARS = "years"
_PLACE = "place"
_PLACE_NOUN = RoleNoun("place", "places", preposition="in")


def calculation_facts(
    version: Version, *, lineage: ReadLineage, enrichment: LabelLookup, deadline: float | None
) -> dict[str, Any]:
    """The `sentence`, `citation` and `dimensions` of the calculation `version`, less each that
    cannot be known: all of them where a version or a definition under it is not stored or the
    store did not answer, and the `sentence` where the graph did not. `lineage` and `enrichment`
    are those of `variable_names.calculation_words`."""
    from dfo_apis.datasets.serving.builds.frame_record import STORE_FAILURES

    naming = naming_of(version)
    try:
        versions, definitions = lineage(naming, also=())
        if version.version_id not in versions:
            return {}
        bases = [row for row in versions.values() if not row.inputs]
        facts = {"citation": _citation(bases), "dimensions": _dimensions(version, bases)}
        try:
            words = calculation_words(
                naming, lineage=lineage, enrichment=enrichment, deadline=deadline
            )
        except GraphReadError as exc:
            logger.warning("sentence of %s unavailable: %s", version.version_id, type(exc).__name__)
            words = None
        if words is not None:
            facts["sentence"] = words.sentence(
                {
                    base.version_id: _parties(base, definitions[base.dataset_id])
                    for base in bases
                    if base.dimensions is not None
                },
                counts={base.version_id: _counts(base) for base in bases},
                zero_year=_counts_zero(version, definitions[version.dataset_id]["steps"][-1]["as"]),
            )
    except (*STORE_FAILURES, SpecRegistryError, IdentityError, KeyError, ValueError) as exc:
        logger.warning("facts of %s unavailable: %s", version.version_id, type(exc).__name__)
        return {}
    return {name: stated for name, stated in facts.items() if stated is not None}


def _citation(bases: Sequence[Naming]) -> list[Mapping[str, object]] | None:
    """What `bases` cite, `None` where one of them states no citation."""
    cited: list[Mapping[str, object]] = []
    for base in bases:
        if base.citation is None:
            return None
        cited += [entry for entry in base.citation if entry not in cited]
    return cited


def _dimensions(version: Version, bases: Sequence[Naming]) -> list[dict[str, object]] | None:
    """The columns of the rows of `version`, which its preview has, `None` where it has no row.
    The axis and the noun of one are left out where two of `bases` give it different ones."""
    preview = version.facts.get("preview")
    if not isinstance(preview, Sequence) or not preview:
        return None
    given: dict[str, list[dict[str, object]]] = {}
    for base in bases:
        for each in base.dimensions or ():
            said = {key: each[key] for key in ("axis", "noun") if key in each}
            given.setdefault(str(each["name"]), []).append(said)
    return [
        {"name": name} | _agreed(given.get(name, ()))
        for name in preview[0]
        if name not in _NOT_COLUMNS
    ]


def _agreed(given: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """The members that each of `given` states alike."""
    if not given:
        return {}
    first, *others = given
    return {key: said for key, said in first.items() if all(o.get(key) == said for o in others)}


def _parties(base: Naming, definition: Mapping[str, Any]) -> dict[str, RoleNoun | None]:
    """The noun of each column that a step over `base` can name and that has several members: a
    party by its stored noun, a place, and a column of codes by the noun of what they are. A party
    that the `definition` leaves unnamed is no column of its rows (`lines.Lines.unstated`)."""
    index = current_release().views.code_index
    lines = base_lines(definition, between_parties=variables_between_parties(index))
    stated = {
        party_word(str(each["name"])): each
        for each in base.dimensions or ()
        if each["name"] != _YEARS
    }
    nouns: dict[str, RoleNoun | None] = {}
    for key in lines.keys:
        dimension = stated.get(key, {})
        if key not in PARTY_WORDS:
            nouns[key] = code_noun(index, key)
        elif dimension.get("count") != 1:
            place = _PLACE_NOUN if key == _PLACE else None
            nouns[key] = _noun(dimension.get("noun")) or place
    return nouns


def _counts(base: Naming) -> dict[str, tuple[int, RoleNoun]]:
    """How many members each party of `base` has whose noun is stored."""
    return {
        party_word(str(each["name"])): (count, noun)
        for each in base.dimensions or ()
        if isinstance(count := each.get("count"), int)
        and (noun := _noun(each.get("noun"))) is not None
    }


def _counts_zero(version: Version, step: str) -> bool:
    """Whether the `step` of `version` counts a year without a figure as zero, by its warnings."""
    warnings = version.facts.get("warnings")
    return any(
        params.get("counted_as_zero") and params.get("step") == step
        for each in (warnings if isinstance(warnings, Sequence) else ())
        if isinstance(params := each.get("params"), Mapping)
    )


def _noun(stated: object) -> RoleNoun | None:
    """The noun that a stored dimension has, which states no preposition and no step reads one."""
    if not isinstance(stated, Mapping):
        return None
    return RoleNoun(str(stated["singular"]), str(stated["plural"]), preposition="")


__all__ = ["calculation_facts"]
