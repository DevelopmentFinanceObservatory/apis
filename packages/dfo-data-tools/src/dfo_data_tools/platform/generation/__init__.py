"""Process-wide graph generation stamps shared across API surfaces.

Caches capture one stamp before computing and clear when the token or the loaded origin
catalogue changes. Unreadable sources use the unknown generation's shorter cache lifetime while
requests continue."""

from __future__ import annotations

from dfo_data_tools.platform.generation.fake import FakeGeneration
from dfo_data_tools.platform.generation.protocol import CatalogueBuilds, GenerationProvider
from dfo_data_tools.platform.generation.provider import UNKNOWN_GENERATION, GraphGeneration
from dfo_data_tools.platform.generation.registry import RegistrationHandle
from dfo_data_tools.platform.generation.shared import acquire_shared, release_shared
from dfo_data_tools.platform.generation.source import (
    CloudRunGenerationSource,
    FixedGenerationSource,
    GenerationSource,
    GenerationSourceError,
)
from dfo_data_tools.platform.generation.stamp import UNKNOWN_STAMP, GenerationStamp

__all__ = [
    "UNKNOWN_GENERATION",
    "UNKNOWN_STAMP",
    "CatalogueBuilds",
    "CloudRunGenerationSource",
    "FakeGeneration",
    "FixedGenerationSource",
    "GenerationProvider",
    "GenerationSource",
    "GenerationSourceError",
    "GenerationStamp",
    "GraphGeneration",
    "RegistrationHandle",
    "acquire_shared",
    "release_shared",
]
