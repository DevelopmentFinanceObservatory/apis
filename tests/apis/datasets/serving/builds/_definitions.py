"""The sentences of real datasets of /v2, made offline from their public definitions.

`dataset_definitions/v2.json.gz` has the definition of each base dataset that the readiness tests of
/v2 built, with what its version stored that a sentence is made of: the unit, the first and last
year, the names and ids of its sources, the columns that name a party or a place, the digest of
its rows, and the name of its `variable` where its measure has none. `calculations` are those that
the same tests made over these datasets. `labels` are the graph's names of the nodes that the code index does not have.
"""

from __future__ import annotations

import gzip
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from functools import cache
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

from dfo_apis.datasets.analysis.builds.base_definitions import base_lines, variables_between_parties
from dfo_apis.datasets.analysis.builds.calculation_facts import calculation_sentence
from dfo_apis.datasets.analysis.builds.variable_names import calculation_words, naming_of
from dfo_apis.datasets.serving.builds.dataset_sentence import dataset_sentence
from dfo_apis.datasets.serving.builds.facts import EntityFields, sentence_words
from dfo_apis.datasets.serving.builds.group_members import members_left_out
from dfo_apis.datasets.serving.builds.native_units import NativeBasis
from dfo_apis.datasets.serving.builds.price_basis import divided_by_word
from dfo_apis.datasets.serving.builds.unit_composer import divided_by
from dfo_apis.datasets.versions.manifests.description_facts import variable_facts
from dfo_apis.datasets.versions.manifests.version_descriptions import release_vocabulary
from dfo_apis.stores.database.v2_versions import Naming, Version
from dfo_apis.stores.specs.runtime import legacy_member_document, registry_projection
from dfo_data_tools.description.records.facts import DescriptionRecord
from dfo_data_tools.description.text.compose import version_title
from dfo_data_tools.indexes.binding.release import current_release
from dfo_data_tools.platform.vocabulary.roles import ROLE_WORDING, RoleNoun, axis_for_role
from tests.apis.v2.support import facts_of

_FILE = Path(__file__).parents[4] / "fixtures" / "dataset_definitions" / "v2.json.gz"


@dataclass(frozen=True)
class RealDataset:
    definition: Mapping[str, Any]
    rows: str
    unit: str | None
    years: tuple[int, int] | None
    sources: tuple[str, ...]
    datasets: tuple[str, ...]
    columns: tuple[str, ...]
    several_units: bool
    variable: str | None

    def sentence(self, **definition: Any) -> str:
        """The sentence of the dataset, or of the one whose definition has the members of
        `definition` in the place of its own."""
        return self.said(**definition)[1]

    def said(self, **definition: Any) -> tuple[str, str]:
        """The title and the `sentence`."""
        document = {**self.definition, **definition}
        words = _words(replace(self, definition=document))
        return words.title, dataset_sentence(document, words)


@dataclass(frozen=True)
class RealCalculation:
    """A calculation of /v2 over some of the `real_datasets`, by their places in `inputs`."""

    steps: tuple[Mapping[str, Any], ...]
    inputs: Mapping[str, int]
    rows: str
    years: tuple[int, int] | None
    unit: str | None

    def sentence(self, *steps: Mapping[str, Any], fixed: str | None = None) -> str:
        """The sentence of the calculation, or of the one of `steps` over the same datasets. The
        input `fixed` is read at one version."""
        steps = steps or self.steps
        read = {name: _version(at) for name, at in self.inputs.items()}
        definition = {
            "inputs": {
                name: {"dataset": each.dataset_id} if name == fixed else each.dataset_id
                for name, each in read.items()
            },
            "steps": list(steps),
        }
        definitions = {
            _dataset_id(at): real_datasets()[at].definition for at in self.inputs.values()
        }
        version = Naming("cv_", "spec_", {name: each.version_id for name, each in read.items()})
        under = {each.version_id: each for each in read.values()}

        def lineage(version: Naming, *, also: object) -> Any:
            namings = {name: naming_of(each) for name, each in under.items()}
            return {version.version_id: version, **namings}, {**definitions, "spec_": definition}

        words = calculation_words(version, lineage=lineage, enrichment=_Labels(), deadline=None)
        assert words is not None
        between = variables_between_parties(current_release().views.code_index)
        inputs = {
            name: base_lines(definitions[each.dataset_id], between_parties=between)
            for name, each in read.items()
        }
        return calculation_sentence(
            words,
            bases=list(under.values()),
            definition=definition,
            definitions=definitions,
            inputs=read,
            lines=inputs,
            findings=(),
            coverage={}
            if self.years is None
            else dict(zip(("from", "to"), self.years, strict=True)),
            unit=None if self.unit is None else {"label": self.unit},
        ).sentence


class _Labels:
    def lookup(self, refs: Sequence[str], *, deadline: float | None = None) -> Any:
        labels = _document()["labels"]
        return {ref: {"label": labels[ref]} for ref in refs if ref in labels}


def _dataset_id(at: int) -> str:
    return f"spec_{at:032x}"


@cache
def _version(at: int) -> Version:
    """The version of the real dataset `at` this place, with the facts a calculation reads."""
    dataset = real_datasets()[at]
    title, sentence = dataset.said()
    wording = ROLE_WORDING["aid"]
    bound = dataset.definition.get("roles", {})
    dimensions = []
    for column in dataset.columns:
        axis = axis_for_role(column)
        members = bound.get({"origin": "provider", "destination": "recipient"}.get(axis, "place"))
        noun = {} if axis is None else {"axis": axis, "noun": _noun(wording.noun(axis))}
        dimensions.append({"name": column, "count": len(members) if members else 60, **noun})
    built = datetime(2026, 1, 1, tzinfo=UTC)
    return Version(
        version_id=f"cv_{at:032x}",
        dataset_id=_dataset_id(at),
        built_at=built,
        read_at=built,
        release="rel_1",
        release_read_at=built,
        facts=facts_of(
            title=title,
            sentence=sentence,
            dimensions=dimensions,
            coverage=dict(zip(("from", "to"), dataset.years or (None, None), strict=True)),
        ),
        files={},
    )


def _noun(noun: RoleNoun) -> dict[str, str]:
    return {"singular": noun.singular, "plural": noun.plural}


@cache
def _document() -> Mapping[str, Any]:
    return json.loads(gzip.decompress(_FILE.read_bytes()))


def _members(entry: Mapping[str, Any]) -> dict[str, Any]:
    return {name: tuple(each) if isinstance(each, list) else each for name, each in entry.items()}


@cache
def real_datasets() -> tuple[RealDataset, ...]:
    return tuple(RealDataset(**_members(entry)) for entry in _document()["datasets"])


@cache
def real_calculations() -> tuple[RealCalculation, ...]:
    return tuple(RealCalculation(**_members(entry)) for entry in _document()["calculations"])


_VARIABLES = ("One", "Another")
"""Ids of variables that the code index does not have."""


def _words(dataset: RealDataset) -> Any:
    index = current_release().views.code_index
    labels = cast("Mapping[str, str]", _document()["labels"])
    fields: EntityFields = {ref: {"label": label} for ref, label in labels.items()}
    if dataset.variable:
        fields = {**fields, _VARIABLES[0]: {"label": dataset.variable}}
    projection = registry_projection(dict(dataset.definition), "2")
    shape = dataset.definition["shape"]
    # The trace states what the graph divides by where the definition leaves it unresolved.
    unresolved = (shape.get("measurement_denominator") or {}).get("unresolved")
    stated = {"stat_type": shape.get("stat_type"), "measurement_denominator": "PerCapita"}
    # One variable leads the title of a dataset whose measure has no name.
    trace: dict[str, object] = {
        "resolved_stat_vars": [
            {"ref": f"dcid:{ref}", "observation_count": 1, "roles": list(dataset.columns)}
            | (stated if unresolved else {})
            for ref in _VARIABLES[: 1 if dataset.variable else 2]
        ]
    }
    variables = variable_facts(
        definition={"identity": legacy_member_document(projection)},
        trace=trace,
        code_index=index,
        roles=None,
    )
    sources = dataset.definition.get("facets", {}).get("provenance")
    record = DescriptionRecord.model_construct(
        id="spec_",
        variables=variables,
        computed=None,
        steps=None,
        series=SimpleNamespace(
            by_source_unit=[
                SimpleNamespace(source=each)
                for each in ([sources] if isinstance(sources, str) else dataset.datasets)
            ]
        ),
        evidence=SimpleNamespace(labels=None, title=None),
    )
    title = version_title(
        record, release_vocabulary({ref: each["label"] for ref, each in fields.items()})
    )
    word = divided_by_word(
        next((v.value for v in variables.shape if v.property == "measurementDenominator"), None)
    )
    unit = dataset.unit
    if unit is not None:
        cell = "Percent" if unit == "Percent" else "CurrencyUSD"
        unit += divided_by(cell, NativeBasis(None, per=word))
    first, last = dataset.years or (None, None)
    return sentence_words(
        cast(
            "Any",
            SimpleNamespace(
                title=title,
                record=record,
                countries_fallback="roles" not in dataset.definition,
                manifest=SimpleNamespace(trace={}),
            ),
        ),
        unit=None if unit is None else {"label": unit},
        several_units=dataset.several_units,
        coverage={"from": first, "to": last},
        citation=[{"source": name} for name in dataset.sources],
        fields=fields,
        roles=dataset.columns,
        definition=dataset.definition,
        members_left_out=members_left_out(
            dataset.definition, index=index, datasets=dataset.datasets
        ),
    )
