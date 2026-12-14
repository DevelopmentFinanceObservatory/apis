"""A required, nullable field stays on the wire as null under `exclude_none`.

The API dumps responses with `exclude_none=True`, which would strip the key and leave a
payload that fails validation against the model that produced it. `StrictModel` restores
those fields on every model that has them.
"""

from __future__ import annotations

import importlib
import pkgutil

from pydantic import BaseModel

import dfo_apis.search.models
from dfo_apis.search.models.doors.response import (
    StudioRoute,
)
from dfo_apis.search.models.spec.coverage import (
    HeldBack,
)
from dfo_apis.search.models.spec.resolved_facts import (
    ConversionCurrency,
    RoleAxisFact,
)
from dfo_apis.search.models.spec.scope import (
    ChoiceOrigin,
    Entry,
    LedgerStep,
    ShapeBinding,
)
from dfo_apis.search.models.terms.base import required_nullable_fields
from dfo_apis.search.models.terms.grammar import (
    GraphRef,
)
from dfo_apis.search.models.terms.identity import (
    IdentityFacetValueAbsent,
)
from dfo_apis.search.models.terms.statvar import (
    StatVar,
)

# One instance per public model with a required, nullable field, each of those fields
# None. A public model added with such a field fails the walk until it is listed.
_NULL_INSTANCES: dict[type[BaseModel], BaseModel] = {
    ConversionCurrency: ConversionCurrency(
        code="SYP",
        noun="Syrian pounds",
        current_years=None,
        constant_years=None,
        base_year_min=None,
        base_year_max=None,
    ),
    HeldBack: HeldBack(
        kind="projected",
        served=False,
        source="provenance/WorldBankInternationalDebtStatistics",
        source_name=None,
        start_year=2026,
        end_year=2030,
        reported_share=None,
    ),
    IdentityFacetValueAbsent: IdentityFacetValueAbsent(ref=None),
    LedgerStep: LedgerStep(
        axis="measure_basis",
        prior=None,
        applied=Entry(
            axis="measure_basis",
            option_id="measure_basis:net",
            provenance="explicit",
            origin=ChoiceOrigin(choice_id="choice"),
        ),
        revision=0,
    ),
    RoleAxisFact: RoleAxisFact(role="destination", member_count=None, members_available=False),
    ShapeBinding: ShapeBinding(measured_property="grantEquivalent", netting_basis=None),
    StatVar: StatVar(
        ref=GraphRef(ref="Count_Person", label="Population"),
        shape_id="shape",
        slot_values=[],
        constraint_properties=None,
    ),
    StudioRoute: StudioRoute(mode="auto", probability=None),
}


# The public models with a required, nullable field that the `dfo_apis.search.models` package exported
# when it re-exported its submodules' names. The walk below must find exactly these, so a walk
# that finds nothing fails.
_EXPECTED_MODELS = frozenset(
    {
        ConversionCurrency,
        HeldBack,
        IdentityFacetValueAbsent,
        LedgerStep,
        RoleAxisFact,
        ShapeBinding,
        StatVar,
        StudioRoute,
    }
)


def _public_models_with_required_null_fields() -> set[type[BaseModel]]:
    """Every public model of every `dfo_apis.search.models` module that has a required, nullable field."""
    found: set[type[BaseModel]] = set()
    for info in pkgutil.walk_packages(
        dfo_apis.search.models.__path__, prefix=dfo_apis.search.models.__name__ + "."
    ):
        if info.name.rsplit(".", 1)[-1].startswith("_"):
            continue
        module = importlib.import_module(info.name)
        for name, value in vars(module).items():
            if (
                not name.startswith("_")
                and isinstance(value, type)
                and issubclass(value, BaseModel)
                and required_nullable_fields(value)
            ):
                found.add(value)
    return found


def test_every_required_null_field_survives_exclude_none_and_validates_back():
    exported = _public_models_with_required_null_fields()
    assert exported == _EXPECTED_MODELS
    assert exported == set(_NULL_INSTANCES)

    for model, instance in _NULL_INSTANCES.items():
        dumped = instance.model_dump(mode="json", exclude_none=True)
        assert {name: dumped.get(name, "absent") for name in required_nullable_fields(model)} == (
            dict.fromkeys(required_nullable_fields(model))
        ), model.__name__
        assert model.model_validate(dumped) == instance, model.__name__
