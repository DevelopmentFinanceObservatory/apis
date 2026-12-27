"""The measure list lookup over small lists written for each test, with a stand-in for the
sentence model that compares texts by the words they share."""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import replace
from importlib import resources
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

from dfo_apis.search.retrieval import measure_list
from dfo_apis.search.retrieval.measure_list.build import MeasureEntry, write_measure_list
from dfo_apis.search.retrieval.measure_list.catalogue import (
    Measure,
    MeasureListError,
    digests,
)
from dfo_apis.search.retrieval.measure_list.lookup import load_measure_list
from dfo_apis.search.retrieval.measure_list.match import MeasureLookup
from dfo_apis.search.retrieval.measure_list.qualifiers import is_of_other_ages, qualifiers_of
from dfo_apis.search.retrieval.measure_list.spelling import correct_spelling

_AXES = 64


class _WordEncoder:
    """Gives each word an axis, in the order first seen."""

    def __init__(self) -> None:
        self._axis: dict[str, int] = {}

    def vector(self, text: str) -> NDArray[np.float32]:
        text.encode()  # Refuses a lone surrogate, as the tokenizer does.
        vector = np.zeros(_AXES, np.float32)
        for word in text.lower().split():
            vector[self._axis.setdefault(word, len(self._axis))] = 1
        return vector / np.linalg.norm(vector)

    def embed(self, texts: Sequence[str]) -> NDArray[np.float32]:
        return np.array([self.vector(text) for text in texts], np.float32).reshape(-1, _AXES)

    def knows(self, word: str) -> bool:
        return word == "literary"


def _fact(name: str, *dcids: str, phrases: Sequence[str] = (), places: Sequence[str] = ()):
    return MeasureEntry(
        Measure(name, "fact", None, None, frozenset(places)),
        dcids or (name.replace(" ", "_"),),
        phrases=phrases or [name],
    )


def _series(name: str, *cuts: dict[str, str]):
    series = f"undata/{name.replace(' ', '_')}"
    return MeasureEntry(
        Measure(name, "fact", "series", series),
        [".".join([series, *(f"{key}--{value}" for key, value in cut.items())]) for cut in cuts],
        phrases=[name],
    )


def _aid(name: str, purpose: str, *properties: dict[str, str]):
    return MeasureEntry(
        Measure(name, "flow", "crsPurpose", purpose),
        ["_".join([purpose, *each.values()]) for each in properties],
        phrases=[name, f"aid for {name}"],
    )


_DISBURSED = {"financialFlowType": "Disbursement"}
_COMMITTED = {"financialObligationType": "Commitment"}


@pytest.fixture
def load(tmp_path: Path):
    """Write a list of some measures and open it."""

    def write_and_load(
        *entries: MeasureEntry, broader: dict[str, list[str]] | None = None
    ) -> MeasureLookup:
        encoder = _WordEncoder()
        (tmp_path / "model").mkdir()
        write_measure_list(
            tmp_path / "list",
            entries,
            embed=encoder.embed,
            model_directory=tmp_path / "model",
            broader=broader or {},
            vocabulary={
                "literacy": 9,
                "women": 8,
                "malaria": 5,
                "rate": 7,
                "angora": 4,
                "wool": 4,
                "control": 2,
            },
            name_words=["angola"],
        )
        return load_measure_list(tmp_path / "list", open_encoder=lambda _: encoder)

    return write_and_load


def _found(lookup: MeasureLookup, phrase: str, *places: str) -> list[tuple[str, ...]]:
    return [match.dcids for match in lookup(phrase, places=places)]


def test_a_phrase_finds_the_measure_it_means(load):
    lookup = load(
        _fact("electricity access", "Total", "Cut_By_Sex", phrases=["electricity access home"]),
        _series("school enrolment", {"SEX": "F"}, {}, {"SEX": "M"}),
    )

    (match,) = lookup("electricity access", places=())
    assert match.name == "electricity access"
    assert match.dcids == ("Total", "Cut_By_Sex")
    assert match.pool == "ours"
    (match,) = lookup("School enrolment", places=())
    series = "undata/school_enrolment"
    assert match.dcids == (f"{series}.SEX--F", series, f"{series}.SEX--M")
    assert match.pool == "un_system"
    assert _found(lookup, "electricity") == []


def test_the_score_is_the_mean_of_the_nearest_name_and_the_nearest_phrase(load):
    lookup = load(_fact("electricity access", phrases=["electricity access home", "power"]))

    (match,) = lookup("electricity access", places=())
    assert match.score == pytest.approx((1 + (2 / 3) ** 0.5) / 2, abs=0.01)


def test_an_aid_measure_holds_the_variables_of_the_values_it_includes(load):
    lookup = load(
        _aid("health", "P", _COMMITTED, {**_DISBURSED, "finance": "grants"}),
        _aid("basic care", "P1", _DISBURSED),
        _aid("clinics", "P11", _DISBURSED),
        _aid("roads", "R", _DISBURSED),
        broader={"P1": ["P"], "P11": ["P1"]},
    )

    assert _found(lookup, "aid for health") == [
        ("P_Commitment", "P_Disbursement_grants", "P1_Disbursement", "P11_Disbursement")
    ]
    assert _found(lookup, "aid for basic care") == [("P1_Disbursement", "P11_Disbursement")]


@pytest.mark.parametrize(
    ("phrase", "name", "kind", "expected"),
    [
        ("Literacy of WOMEN aged 15 to 24 in 2015", "x", "fact", ("WOMEN", "aged 15 to 24")),
        ("literacy of women", "Female literacy", "fact", ()),
        ("men and women", "x", "fact", ("men", "women")),
        ("women, then women", "x", "fact", ("women",)),
        ("jobs of old people", "x", "fact", ("old",)),
        ("old francs, and how old", "x", "fact", ()),
        ("malaria in children", "malaria", "fact", ("children",)),
        ("girls married before 18", "Married by 15", "fact", ("girls", "before 18")),
        ("deaths under-5", "Under-five mortality", "fact", ()),
        ("people under 15", "Population aged 15 and over", "fact", ("under 15",)),
        ("5-14 year olds", "x", "fact", ("5-14 year olds",)),
        ("65s and over", "x (65+)", "fact", ()),
        ("growth between 2010 and 2020", "x", "fact", ()),
        ("COVID-19, CO2, PM2.5, 3rd dose", "x", "fact", ()),
        ("gdp per capita", "GDP per person", "fact", ()),
        ("gdp per head", "GDP", "fact", ("per head",)),
        ("deaths per 1,000 live births", "Deaths (per 1000 live births)", "fact", ()),
        ("deaths per 1,000 live births", "Deaths", "fact", ("per 1,000 live births",)),
        ("deaths per thousand", "Deaths (per 1,000 people)", "fact", ()),
        ("cost per year, per cent", "x", "fact", ()),
        ("schooling in their early forties", "x", "fact", ("forties",)),
        ("schooling in their early forties", "Schooling, age 40-44", "fact", ("forties",)),
        ("people over 64", "Population aged 60 to 64", "fact", ("over 64",)),
        ("people aged 18", "Population aged 18 and over", "fact", ("aged 18",)),
        ("people 65 or older", "Population: Years 65 Onwards", "fact", ()),
        ("adults 15+ years", "Adults aged 15 years or more", "fact", ()),
        ("people aged 80+", "Population aged 80 and up", "fact", ()),
        ("diet at 6 to 23 months", "Diet diversity (6-23months)", "fact", ()),
        ("diet at 6 to 23", "Diet diversity (6-23 months)", "fact", ("6 to 23",)),
        ("people under 14", "Population ages 0-14", "fact", ()),
        ("health as a share of GDP", "Health", "fact", ("as a share of GDP",)),
        ("health, % of the total GDP", "Health", "fact", ("% of the total GDP",)),
        ("health, % of the total GDP", "Health (% of GDP)", "fact", ()),
        ("health, % of GDP", "Health (% of total)", "fact", ("% of GDP",)),
        ("debt per cent of exports", "Debt (% of GDP)", "fact", ("per cent of exports",)),
        ("debt percent of exports", "Debt (% of exports)", "fact", ()),
        (
            "debt as a percentage of gross domestic product, per head",
            "Debt",
            "fact",
            ("as a percentage of gross domestic product", "per head"),
        ),
        ("debt as a percentage of gross domestic product", "Debt to GDP (%)", "fact", ()),
        ("smoking as a percentage of women", "Smoking", "fact", ("as a percentage of women",)),
        # Where the words the share is of end is not known.
        ("health as a share of state spending in cities", "Health", "fact", ("share", "cities")),
        ("% of people who smoke", "Smokers", "fact", ("%",)),
        ("% of people who smoke", "Smokers (% of population)", "fact", ()),
        ("% of state spending", "Health (% of state revenue)", "fact", ("%",)),
        ("market share", "x", "fact", ()),
        ("net aid loans and commitments", "x", "flow", ("net", "loans", "commitments")),
        ("net loans", "x", "fact", ("net",)),
    ],
)
def test_the_words_that_narrow_a_measure_are_its_qualifiers(phrase, name, kind, expected):
    assert qualifiers_of(phrase, name=name, kind=kind) == expected


@pytest.mark.parametrize(
    ("phrase", "name", "expected"),
    [
        ("people over 64", "Population aged 60 to 64", True),
        ("jobs over 24", "Employment: Years 15 To 24", True),
        ("people over 14", "Population: Years Upto 14", True),
        ("people under 15", "Population aged 15 and over", True),
        ("people over 60", "Population aged 60 to 64", False),
        ("people over 64", "Population aged 65 and over", False),
        ("diet under 5", "Diet diversity (6-23 months)", False),
        ("people over 64", "People over 64 per 100 aged 15 to 64", False),
        ("people over 64", "Population", False),
        ("people under 5", "Population aged 18", False),
    ],
)
def test_a_name_with_other_ages_is_told_apart(phrase, name, expected):
    assert is_of_other_ages(phrase, name=name) is expected


def test_a_measure_of_other_ages_is_no_find(load):
    lookup = load(_fact("people aged 60 to 64", phrases=["people aged over 64"]))

    assert _found(lookup, "people aged over 64") == []
    assert _found(lookup, "people aged 60 to 64") == [("people_aged_60_to_64",)]


def test_a_match_has_the_qualifiers_its_own_name_does_not_say(load):
    lookup = load(
        _aid("health", "P", _DISBURSED),
        _fact("literacy rate women 15"),
        _fact("national literacy rate"),
    )

    (match,) = lookup("aid for health loans", places=())
    assert match.qualifiers == ("loans",)
    (match,) = lookup("litercay rate women 15", places=())
    assert match.qualifiers == ()
    # A misspelt word narrows the measure as the word meant does.
    (match,) = lookup("national literacy rate womne", places=())
    assert (match.name, match.qualifiers) == ("national literacy rate", ("women",))


@pytest.mark.parametrize(
    ("phrase", "found"),
    [
        pytest.param("literacy raet", True, id="two letters swapped"),
        pytest.param("litercay rate", True, id="in a long word"),
        pytest.param("lxterxcx rate", False, id="too far"),
        pytest.param("biteracy rate", False, id="another first letter"),
        pytest.param("literacy rats", False, id="another letter in a short word"),
        pytest.param("literacy rates", False, id="a plural"),
        pytest.param("literary rate", False, id="a word the model knows"),
        pytest.param("litercay raet conrtol", False, id="mostly unknown words"),
    ],
)
def test_a_misspelt_word_is_read_as_a_word_of_the_list(load, phrase, found):
    lookup = load(_fact("literacy rate", phrases=["literacy rate", "literacy rate control"]))

    assert bool(_found(lookup, phrase)) is found


def test_a_place_name_is_not_corrected(load):
    assert _found(load(_fact("angora wool")), "angola wool") == []


def test_a_misspelt_name_in_the_list_does_not_answer_for_the_word_meant(load):
    lookup = load(_fact("literacy rate"), _fact("litercay rate"))

    assert _found(lookup, "litercay rate") == [("literacy_rate",)]


def _listed_words() -> list[str]:
    """Every word of `words.json`, except the names of its lists, concepts and properties."""
    lists = json.loads((resources.files(measure_list) / "words.json").read_text())
    del lists["aid_properties"], lists["opposite_groups"]
    words: set[str] = set()
    for name, entries in lists.items():
        if isinstance(entries, dict) and all(isinstance(e, list) for e in entries.values()):
            entries = [word for listed in entries.values() for word in listed]
        elif name == "short_forms":
            entries = [*entries, *entries.values()]
        words.update(word for entry in entries for word in entry.split())
    return sorted(words)


def test_a_word_the_lookup_reads_is_never_corrected():
    def corrected(word: str) -> str:
        near = {word + "x": 9}
        return correct_spelling(word, vocabulary=near, names=(), is_word=lambda _: False)

    assert corrected("litercay") == "litercayx"
    words = _listed_words()
    assert [corrected(word) for word in words] == words


@pytest.mark.parametrize("phrase", ["", "  ", "2020", "?", "\ud800", "rice \ud800", "s" * 3000])
def test_odd_input_finds_nothing(load, phrase):
    assert _found(load(_fact("rice price"), _fact("2020")), phrase) == []


def test_an_unnamed_group_does_not_stand_for_everybody(load):
    lookup = load(
        _fact("school completion rate boys"),
        _fact("school completion rate girls"),
        _fact("anaemia cases in pregnant women", phrases=["anaemia cases in pregnant"]),
        _fact("anaemia cases in pregnant refugees"),
        _fact("prison inmates men"),
    )

    assert _found(lookup, "school completion rate") == []
    assert _found(lookup, "school completion rate girls") == [("school_completion_rate_girls",)]
    # The list has no twin for men, so the measure stands.
    assert _found(lookup, "anaemia cases in pregnant") == [("anaemia_cases_in_pregnant_women",)]


def test_the_measure_for_everybody_replaces_that_of_a_group(load):
    lookup = load(
        _fact("rural water access", phrases=["clean water access"]), _fact("water access")
    )

    assert _found(lookup, "clean water access") == [("water_access",)]


def test_naming_both_sexes_asks_for_everybody(load):
    lookup = load(
        _fact("literacy rate women"),
        _fact("literacy rate men"),
        _fact("literacy rate", phrases=["literacy rate women men"]),
    )

    assert _found(lookup, "literacy rate women men") == [("literacy_rate",)]


def test_near_readings_are_up_to_three_choices(load):
    lookup = load(
        _fact("child stunting rate yearly survey"),
        _fact("child stunting rate yearly estimate"),
        _fact("child stunting rate yearly census"),
        _fact("child stunting rate yearly model"),
    )

    choices = lookup("child stunting rate yearly", places=())
    assert [match.name for match in choices] == [
        "child stunting rate yearly survey",
        "child stunting rate yearly estimate",
        "child stunting rate yearly census",
    ]


def test_a_choice_of_a_group_the_phrase_does_not_name_comes_last(load):
    phrase = "anaemia cases pregnant"
    lookup = load(
        _fact("anaemia cases pregnant women", phrases=[phrase]),
        _fact("anaemia cases pregnant refugees", phrases=[phrase]),
    )

    assert _found(lookup, phrase) == [
        ("anaemia_cases_pregnant_refugees",),
        ("anaemia_cases_pregnant_women",),
    ]


def test_near_finds_of_different_things_are_no_answer(load):
    lookup = load(
        _fact("jobs", phrases=["jobs loans"]),
        _fact("loans", phrases=["jobs loans"]),
    )

    assert _found(lookup, "jobs loans") == []


def test_one_measure_published_twice_is_found_once(load):
    long_name = "a b c d e f g h i j k l m n"
    lookup = load(
        _fact(f"{long_name} o", phrases=[long_name]),
        _fact(f"{long_name} p", phrases=[long_name]),
        _fact("literacy rate people", phrases=["literacy rate"]),
        _fact("literacy rate total", phrases=["literacy rate"]),
    )

    assert _found(lookup, long_name) == [("a_b_c_d_e_f_g_h_i_j_k_l_m_n_o",)]
    assert _found(lookup, "literacy rate") == [("literacy_rate_people",)]


def test_a_measure_of_another_country_is_no_answer(load):
    lookup = load(_fact("swiss franc rate", places=["country/CHE"]), _fact("franc rate"))

    assert _found(lookup, "swiss franc rate") == [("swiss_franc_rate",)]
    assert _found(lookup, "swiss franc rate", "country/CHE") == [("swiss_franc_rate",)]
    assert _found(lookup, "swiss franc rate", "country/KEN") == []


def test_a_subject_alone_is_offered_as_aid_and_as_a_fact(load):
    lookup = load(
        replace(
            _aid("clean water supply", "P1", _DISBURSED),
            phrases=["clean water supply", "aid clean water supply"],
        ),
        _fact("water supply", phrases=["water supply", "aid clean water supply"]),
        _fact("rice price"),
    )

    assert _found(lookup, "clean water supply") == [("P1_Disbursement",), ("water_supply",)]
    assert _found(lookup, "aid clean water supply") == [("P1_Disbursement",)]


def test_calls_from_several_threads_agree(load):
    lookup = load(
        _series("literacy rate", {}, {"SEX": "F"}, {"SEX": "M"}),
        _series("school years", {}, {"SEX": "F"}),
        _fact("rice price"),
    )
    phrases = ["literacy rate", "school years", "rice price", "literacy rate women"] * 50
    alone = [_found(lookup, phrase) for phrase in phrases]

    with ThreadPoolExecutor(8) as threads:
        assert list(threads.map(lambda phrase: _found(lookup, phrase), phrases)) == alone


def _signed(directory: Path) -> None:
    """Make the manifest name the files as they are now."""
    _rewrite(directory, "files", digests(directory))


def _rewrite(directory: Path, field: str, value: object) -> None:
    manifest = json.loads((directory / "manifest.json").read_text())
    (directory / "manifest.json").write_text(json.dumps({**manifest, field: value}))


def _change_a_byte(directory: Path) -> None:
    file = directory / "phrases.npy"
    content = bytearray(file.read_bytes())
    content[-1] ^= 1
    file.write_bytes(content)


def _own(directory: Path, name: str, owners: list[float], *, dtype: type = np.int32) -> None:
    np.save(directory / f"{name}_owners.npy", np.array(owners, dtype))
    _signed(directory)


def _delete_from(directory: Path, *conditions: str) -> None:
    with closing(sqlite3.connect(directory / "list.sqlite")) as database:
        for condition in conditions:
            database.execute(f"DELETE FROM {condition}")
        database.commit()
    _signed(directory)


def _unlist(directory: Path) -> None:
    files = digests(directory)
    del files["phrases.npy"]
    _rewrite(directory, "files", files)


@pytest.mark.parametrize(
    "damage",
    [
        pytest.param(lambda d: (d / "phrases.npy").unlink(), id="a file missing"),
        pytest.param(lambda d: (d / "manifest.json").unlink(), id="no manifest"),
        pytest.param(lambda d: (d / "manifest.json").write_text("{"), id="a cut manifest"),
        pytest.param(_change_a_byte, id="a changed byte"),
        pytest.param(_unlist, id="a file the manifest lacks"),
        pytest.param(lambda d: _rewrite(d, "format_version", 0), id="another format"),
        pytest.param(
            lambda d: _delete_from(d, "variables WHERE measure = 1", "measures WHERE id = 1"),
            id="a measure fewer",
        ),
        pytest.param(lambda d: _own(d, "phrases", [0, 2]), id="an owner past the end"),
        pytest.param(lambda d: _own(d, "phrases", [0, -1]), id="a negative owner"),
        pytest.param(lambda d: _own(d, "names", [1, 0]), id="names out of order"),
        pytest.param(
            lambda d: _own(d, "phrases", [0, 1], dtype=np.float64),
            id="owners that are no whole numbers",
        ),
        pytest.param(
            lambda d: _delete_from(d, "variables WHERE measure = 1"),
            id="a measure without variables",
        ),
    ],
)
def test_a_damaged_list_does_not_load(load, tmp_path, damage):
    load(_fact("rice price"), _fact("literacy rate"))
    damage(tmp_path / "list")
    encoder = _WordEncoder()
    encoder.vector("rice price")

    with pytest.raises(MeasureListError):
        load_measure_list(tmp_path / "list", open_encoder=lambda _: encoder)


def test_a_list_made_with_another_model_does_not_load(load, tmp_path):
    load(_fact("rice price"))
    other = _WordEncoder()
    other.vector("some words seen first")

    with pytest.raises(MeasureListError):
        load_measure_list(tmp_path / "list", open_encoder=lambda _: other)


def test_a_measure_in_two_data_commons_is_refused(load):
    with pytest.raises(MeasureListError):
        load(_fact("rice price", "Rice_Price", "undata/fao/RICE"))


def test_the_model_packages_are_imported_only_when_a_list_is_loaded():
    code = (
        "import sys, dfo_apis.search.retrieval.measure_list.lookup;"
        "print(sorted({'onnxruntime', 'sentencepiece', 'simsimd'} & set(sys.modules)))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)

    assert done.stdout.strip() == "[]"
