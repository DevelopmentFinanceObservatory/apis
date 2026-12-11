"""`WarningModel` as the `dev` image reads it (`src/dfo_apis/datasets/wire/models/manifest.py` on
`origin/dev`), its fields and `extra="forbid"` with no descriptions. A rollback to that image
reads every stored run warning row through it, so a row this image writes must validate.
The nested models are unchanged since then and are imported."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from dfo_apis.datasets.wire.models.manifest import (
    CountedEntityYearsModel,
    CountedRefsModel,
    YearRangeModel,
)


class DevWarningModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str
    severity: str
    message: str
    contributing_member_count: int | None = None
    stat_var_ref: str | None = None
    stat_var_label: str | None = None
    member_count: int | None = None
    off_cadence_members: CountedRefsModel | None = None
    out_of_window_members: CountedRefsModel | None = None
    unserved_members: CountedRefsModel | None = None
    unserved_entities: CountedRefsModel | None = None
    requested_years: YearRangeModel | None = None
    served_years: YearRangeModel | None = None
    withheld_members: CountedRefsModel | None = None
    withheld_provenances: CountedRefsModel | None = None
    omitted_entities: CountedRefsModel | None = None
    omitted_entity_years: CountedEntityYearsModel | None = None
