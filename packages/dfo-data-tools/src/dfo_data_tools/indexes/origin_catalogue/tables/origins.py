"""The three Data Commons a fact can come from. The wire field is `data_commons` because Search
already uses `origin` as a provider role key.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

type OriginId = Literal["dfo", "base", "un_system"]


@dataclass(frozen=True, slots=True)
class DataCommons:
    id: OriginId
    label: str


DFO: Final = DataCommons(id="dfo", label="Development Finance Observatory")
BASE: Final = DataCommons(id="base", label="Data Commons by Google")
UN_SYSTEM: Final = DataCommons(id="un_system", label="UN System Data Commons")

ORIGINS: Final[dict[OriginId, DataCommons]] = {
    origin.id: origin for origin in (DFO, BASE, UN_SYSTEM)
}
UN_ID_PREFIX: Final[str] = "undata/"

__all__ = ["BASE", "DFO", "ORIGINS", "UN_ID_PREFIX", "UN_SYSTEM", "DataCommons", "OriginId"]
