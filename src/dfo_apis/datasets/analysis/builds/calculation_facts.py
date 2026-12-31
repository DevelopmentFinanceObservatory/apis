"""What a build states of a calculation from the versions and the definitions under it, which the
version stores in its facts: its `sentence`, its `citation`, its `dimensions` and its
`one_year_members`.

- `sentence` is what the last step does and to what, in the words that the description of a card
  gives that step (`variable_names.CalculationWords.sentence`).
- `citation` is what the base versions under it cite, each source once, in the order they are read,
  as the base version built last states it.
- `dimensions` are the columns of its rows, each with the axis and the noun that the base versions
  give it. No version of a calculation records how many members a column has, so none has a `count`.
- `one_year_members` are, for each change over a sum, the members that the sum adds in one of the two
  years alone (`dfo_analysis_engine.run.one_year`), and `None` where those are not known. Whether the later year is the newest its sources
  report moves with the release, so the facts leave it out and a route states it as it reads them
  (`dfo_apis.v2.latest_ends`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, cast

from dfo_analysis_engine.definition.lines import PARTY_WORDS, party_word
from dfo_analysis_engine.spec.recipe import derived_nodes
from dfo_apis.datasets.analysis.builds.base_definitions import base_lines, variables_between_parties
from dfo_apis.datasets.analysis.builds.tree import step_names
from dfo_apis.stores.database.stored_facts import AMOUNT_COLUMNS
from dfo_data_tools.description.text.steps_text import code_noun
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.platform.vocabulary.roles import RoleNoun

if TYPE_CHECKING:
    from dfo_analysis_engine.run.evaluate import Evaluation
    from dfo_apis.datasets.analysis.builds.tree import InputVersion
    from dfo_apis.datasets.analysis.builds.variable_names import CalculationWords
    from dfo_apis.stores.database.stored_facts import FindingFacts
    from dfo_apis.stores.database.v2_versions import Version

type _Stated = Sequence[Mapping[str, Any]]

# The members of a preview row that are no column of the version (`derived_version.derived_facts`).
_NOT_COLUMNS = frozenset({"period", "variable", "value", *AMOUNT_COLUMNS})
_YEARS = "years"
_PLACE = "place"
_PLACE_NOUN = RoleNoun("place", "places", preposition="in")


def calculation_sentence(
    words: CalculationWords,
    *,
    bases: Sequence[Version],
    definitions: Mapping[str, Mapping[str, Any]],
    last: str,
    findings: Iterable[FindingFacts],
) -> str | None:
    """The `sentence` of the calculation of `words`, over the base versions `bases`, whose
    definitions are in `definitions` by dataset id. `last` is its last step, and `findings` are
    those of its build. `None` where its result has no name."""
    return words.sentence(
        {
            base.version_id: _parties(base, definitions[base.dataset_id])
            for base in bases
            if base.facts.get("dimensions") is not None
        },
        counts={base.version_id: _counts(base) for base in bases},
        zero_year=_counts_zero(findings, last),
    )


def citation_under(bases: Sequence[Version]) -> list[Mapping[str, object]] | None:
    """What `bases` cite, each source once, `None` where there is none or one of them states no
    citation. A source that several cite is stated as the version built last among those that read
    its documentation has it."""
    if not bases or any(base.facts.get("citation") is None for base in bases):
        return None
    cited = [
        (documented, base.built_at, base.version_id, entry)
        for base in bases
        for documented, entry in _citation(base)
    ]
    in_order = dict.fromkeys(_source(entry) for *_, entry in cited)
    stated = {_source(entry): entry for *_, entry in sorted(cited, key=lambda each: each[:3])}
    return [stated[source] for source in in_order]


def _citation(base: Version) -> Iterator[tuple[bool, Mapping[str, Any]]]:
    """Each entry of what `base` cites, after whether its manifest has the source's documentation.
    The two list the same sources in one order (`facts.citation_facts`), so an entry from before
    citations had a ref gets the one that the manifest records."""
    entries = cast("_Stated", base.facts["citation"])
    manifest = cast("Mapping[str, Any]", base.manifest or {})
    recorded = manifest.get("citation", {}).get("sources", ())
    if len(recorded) != len(entries):
        recorded = [{}] * len(entries)
    for entry, source in zip(entries, recorded, strict=True):
        ref = {"ref": source["ref"]} if source else {}
        yield source.get("documentation") is not None, {**ref, **entry}


def _source(entry: Mapping[str, Any]) -> tuple[object, object]:
    """What makes an entry of a citation the same source as another's."""
    return entry.get("ref", entry["source"]), entry.get("level")


def one_year_facts(
    evaluation: Evaluation[Any],
    definition: Mapping[str, Any],
    *,
    versions: Mapping[str, InputVersion],
) -> list[dict[str, object]] | None:
    """The `one_year_members` of `evaluation`, `None` where it computes no change that has them.
    Each entry names the `step` of `definition` whose totals the change reads, or the input, where
    that is a sum itself, and the `inputs` that its rows come from, read at `versions`."""
    if (stated := evaluation.one_year_members) is None:
        return None
    tree = evaluation.tree
    named = {version.version_id: name for name, version in versions.items()} | {
        node["frame"]["content_version"]: name
        for node, name in zip(derived_nodes(tree), step_names(definition, tree), strict=True)
    }
    return [
        {
            "step": named[entry.frame.content_version],
            "inputs": [
                name
                for name, version in versions.items()
                if any(version.version_id == root.content_version for root in entry.roots)
            ],
            **entry.model_dump(mode="json", exclude={"frame", "roots", "end_is_latest"}),
        }
        for entry in stated
    ]


def row_dimensions(
    preview: Sequence[Mapping[str, object]], bases: Sequence[Version]
) -> list[dict[str, object]] | None:
    """The columns of the rows of a calculation over `bases`, as its `preview` has them. `None`
    where there is no row or no base. A column's axis and noun are left out where two of `bases`
    give it different ones."""
    if not preview or not bases:
        return None
    given: dict[str, list[dict[str, object]]] = {}
    for base in bases:
        for each in _dimensions(base):
            said = {key: each[key] for key in ("axis", "noun") if key in each}
            given.setdefault(str(each["name"]), []).append(said)
    return [
        {"name": name} | _agreed(given.get(name, ()))
        for name in preview[0]
        if name not in _NOT_COLUMNS
    ]


def _dimensions(base: Version) -> _Stated:
    return cast("_Stated", base.facts.get("dimensions") or ())


def _agreed(given: Sequence[Mapping[str, object]]) -> dict[str, object]:
    """The members that each of `given` states alike."""
    if not given:
        return {}
    first, *others = given
    return {key: said for key, said in first.items() if all(o.get(key) == said for o in others)}


def _parties(base: Version, definition: Mapping[str, Any]) -> dict[str, RoleNoun | None]:
    """The noun of each column that a step over `base` can name and that has several members: a
    party by its stored noun, a place, and a column of codes by the noun of what they are. A party
    that the `definition` leaves unnamed is no column of its rows (`lines.Lines.unstated`)."""
    index = current_release().views.code_index
    lines = base_lines(definition, between_parties=variables_between_parties(index))
    stated = {
        party_word(str(each["name"])): each for each in _dimensions(base) if each["name"] != _YEARS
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


def _counts(base: Version) -> dict[str, tuple[int, RoleNoun]]:
    """How many members each party of `base` has whose noun is stored."""
    return {
        party_word(str(each["name"])): (count, noun)
        for each in _dimensions(base)
        if isinstance(count := each.get("count"), int)
        and (noun := _noun(each.get("noun"))) is not None
    }


def _counts_zero(findings: Iterable[FindingFacts], step: str) -> bool:
    """Whether `step` counts a year without a figure as zero, by the `findings` of its build."""
    return any(each.as_zero is not None and each.as_zero.step == step for each in findings)


def _noun(stated: object) -> RoleNoun | None:
    """The noun that a stored dimension has, which states no preposition and no step reads one."""
    if not isinstance(stated, Mapping):
        return None
    return RoleNoun(str(stated["singular"]), str(stated["plural"]), preposition="")


__all__ = ["calculation_sentence", "citation_under", "row_dimensions"]
