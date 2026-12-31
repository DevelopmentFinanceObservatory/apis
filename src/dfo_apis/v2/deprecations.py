"""The version 1 operations under notice, for the service document's `deprecations`.

`V1_ROUTE_NOTICES` has the value the website reads under that name to send the `Deprecation`
and `Sunset` headers, so the two announce the same dates.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Self

from dfo_client_contract import route_tombstones
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

_CONTRACT_HREF = "/v2/openapi.json"


class Notice(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    deprecated_at: AwareDatetime
    sunset_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _in_order(self) -> Self:
        if self.sunset_at is not None and self.sunset_at < self.deprecated_at:
            raise ValueError("sunset_at is before deprecated_at")
        return self


class NoticeSettings(BaseSettings):
    model_config = SettingsConfigDict(extra="ignore", populate_by_name=True)

    notices: dict[str, Notice] = Field(default_factory=dict, validation_alias="V1_ROUTE_NOTICES")

    @field_validator("notices")
    @classmethod
    def _known_groups(cls, notices: dict[str, Notice]) -> dict[str, Notice]:
        if unknown := notices.keys() - {row["group"] for row in route_tombstones()["routes"]}:
            raise ValueError(f"unknown route groups: {', '.join(sorted(unknown))}")
        return notices


def _instant(value: datetime) -> str:
    return value.astimezone(UTC).isoformat().replace("+00:00", "Z")


def deprecations(notices: dict[str, Notice]) -> list[dict[str, str]]:
    """An entry for each operation of a group with an end date. `replacement` is present where
    one `/v2` operation takes its place."""
    entries = []
    for row in route_tombstones()["routes"]:
        notice = notices.get(row["group"])
        if notice is None or notice.sunset_at is None:
            continue
        replacements = [step["href"] for step in row["next"] if step["href"] != _CONTRACT_HREF]
        for method in row["methods"]:
            entry = {
                "href": row["path"].replace("/api/", "/api/v1/", 1),
                "method": method,
                "deprecated_at": _instant(notice.deprecated_at),
                "sunset_at": _instant(notice.sunset_at),
            }
            if len(replacements) == 1:
                entry["replacement"] = replacements[0]
            entries.append(entry)
    return entries
