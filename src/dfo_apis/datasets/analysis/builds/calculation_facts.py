"""What a build states of a calculation from the versions and the definitions under it, which the
version stores in its facts: its `sentence`, its `citation`, its `dimensions` and its
`one_year_members`.

- `sentence` says every step, starting with the last, and everything of the data they read
  (`calculation_details`). It starts with the `title`, which is what the last step does and to what
  in the words that the description of a card gives that step.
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
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from dfo_analysis_engine.definition.lines import (
    PARTY_WORDS,
    Lines,
    engine_column,
    party_word,
    tree_lines,
)
from dfo_analysis_engine.spec.recipe import derived_nodes
from dfo_apis.datasets.analysis.builds.base_definitions import base_lines, variables_between_parties
from dfo_apis.datasets.analysis.builds.calculation_details import (
    ReadData,
    StepNames,
    named_columns,
    step_details,
    whole_sentence,
)
from dfo_apis.datasets.analysis.builds.tree import step_names
from dfo_apis.stores.database.stored_facts import AMOUNT_COLUMNS
from dfo_apis.stores.database.v2_versions import covered_years, unit_words
from dfo_data_tools.description.text.steps_text import code_noun
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.platform.vocabulary.roles import (
    GENERIC_ROLE_WORDING,
    PLACE_NOUN,
    RoleNoun,
    attribute_noun,
    described_party,
    party_noun,
    role_key_axis,
)

if TYPE_CHECKING:
    from dfo_analysis_engine.run.evaluate import Evaluation
    from dfo_analysis_engine.run.one_year import OneYearMembers
    from dfo_apis.datasets.analysis.builds.tree import InputVersion
    from dfo_apis.datasets.analysis.builds.variable_names import CalculationWords
    from dfo_apis.stores.database.stored_facts import FindingFacts
    from dfo_apis.stores.database.v2_versions import Version

type _Stated = Sequence[Mapping[str, Any]]

# The members of a preview row that are no column of the version (`derived_version.derived_facts`).
_NOT_COLUMNS = frozenset({"period", "variable", "value", *AMOUNT_COLUMNS})
_YEARS = "years"
_PLACE = "place"


def calculation_sentence(
    words: CalculationWords,
    *,
    bases: Sequence[Version],
    definition: Mapping[str, Any],
    definitions: Mapping[str, Mapping[str, Any]],
    inputs: Mapping[str, Version],
    lines: Mapping[str, Lines],
    findings: Iterable[FindingFacts],
    coverage: Mapping[str, Any],
    unit: Mapping[str, Any] | None,
) -> CalculationSentence:
    """The sentence of the calculation of `words` with the `definition`, over the versions `inputs`
    by their names there. `bases` are the base versions under it, whose definitions are in
    `definitions` by dataset id. `lines` are those of the inputs, `findings` those of its build, and
    `coverage` and `unit` the members of its facts."""
    parties = {base.version_id: _parties(base, definitions[base.dataset_id]) for base in bases}
    texts = words.texts(
        {
            base.version_id: parties[base.version_id]
            for base in bases
            if base.facts.get("dimensions") is not None
        },
        counts={base.version_id: _counts(base) for base in bases},
        zero_years={each.as_zero.step for each in findings if each.as_zero is not None},
    )
    steps = definition["steps"]
    lines_of = tree_lines(steps, lines)
    index = current_release().views.code_index
    columns = {word for step in steps for word in named_columns(step)}

    def noun(word: str) -> RoleNoun | None:
        if (party := described_party(word)) is not None:
            return attribute_noun(word, noun(party) or party_noun(party, None))
        given = [each for held in parties.values() if (each := held.get(word))]
        if given and all(each == given[0] for each in given):
            return given[0]
        if word == _PLACE:
            return PLACE_NOUN
        axis = role_key_axis(engine_column(word))
        return code_noun(index, word) if axis is None else GENERIC_ROLE_WORDING.noun(axis)

    vocabulary = words.vocabulary
    names = StepNames(label=vocabulary.label, nouns={word: noun(word) for word in columns})
    first = texts[steps[-1]["as"]]
    return CalculationSentence(
        title=first,
        sentence=whole_sentence(
            steps,
            texts=texts,
            details={
                step["as"]: step_details(
                    step,
                    names,
                    values=lines_of[step["as"]].values,
                    spans=lines_of[step["input"]].kind == "span",
                )
                for step in steps
            },
            data={
                name: ReadData(
                    sentence=_ended(version_sentence(version.facts) or version.dataset_id),
                    fixed=isinstance(definition["inputs"][name], Mapping),
                )
                for name, version in inputs.items()
            },
            years=covered_years(coverage),
            unit=unit_words(unit),
        ),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class CalculationSentence:
    """The `sentence` of a calculation, and its short name, the `title`."""

    title: str
    sentence: str


def version_sentence(facts: Mapping[str, object]) -> str | None:
    return sentence if isinstance(sentence := facts.get("sentence"), str) and sentence else None


def _ended(text: str) -> str:
    """`text` with a full stop, which the title of an earlier version lacks."""
    return text if text.endswith(".") else f"{text}."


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


def one_year_entries(
    evaluation: Evaluation[Any],
    definition: Mapping[str, Any],
    *,
    versions: Mapping[str, InputVersion],
) -> list[tuple[str, OneYearMembers]] | None:
    """The `one_year_members` of `evaluation`, `None` where it computes no change that has them.
    Each has the step of `definition` whose totals the change reads, or the input, where that is a
    sum itself."""
    if (stated := evaluation.one_year_members) is None:
        return None
    tree = evaluation.tree
    named = {version.version_id: name for name, version in versions.items()} | {
        node["frame"]["content_version"]: name
        for node, name in zip(derived_nodes(tree), step_names(definition, tree), strict=True)
    }
    return [(named[entry.frame.content_version], entry) for entry in stated]


def one_year_facts(
    entries: Iterable[tuple[str, OneYearMembers]], *, versions: Mapping[str, InputVersion]
) -> list[dict[str, object]]:
    """The `one_year_members` that a version states of `entries` (`one_year_entries`). Each names
    its `step`, and the `inputs` that its rows come from, read at `versions`."""
    return [
        {
            "step": step,
            "inputs": [
                name
                for name, version in versions.items()
                if any(version.version_id == root.content_version for root in entry.roots)
            ],
            **entry.model_dump(mode="json", exclude={"frame", "roots", "end_is_latest"}),
        }
        for step, entry in entries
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
    nouns: dict[str, RoleNoun] = {}
    for base in bases:
        for each in _dimensions(base):
            said = {key: each[key] for key in ("axis", "noun") if key in each}
            given.setdefault(str(each["name"]), []).append(said)
    for role, held in given.items():
        if (stated := _noun(_agreed(held).get("noun"))) is not None:
            nouns[party_word(role)] = stated

    def described(name: str) -> dict[str, object]:
        if (party := described_party(name)) is None:
            return _agreed(given.get(name, ()))
        noun = attribute_noun(name, nouns.get(party) or party_noun(party, None))
        return {"noun": {"singular": noun.singular, "plural": noun.plural}}

    return [{"name": name} | described(name) for name in preview[0] if name not in _NOT_COLUMNS]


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
            place = PLACE_NOUN if key == _PLACE else None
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


def _noun(stated: object) -> RoleNoun | None:
    """The noun that a stored dimension has, which states no preposition and no step reads one."""
    if not isinstance(stated, Mapping):
        return None
    return RoleNoun(str(stated["singular"]), str(stated["plural"]), preposition="")


__all__ = [
    "CalculationSentence",
    "calculation_sentence",
    "citation_under",
    "row_dimensions",
]
