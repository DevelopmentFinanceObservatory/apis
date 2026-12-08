"""The name the platform publishes and is cited under.

`dfo_data_tools.description.text.citation` writes it into citation lines and `dfo_data_tools.materialise.download.bundle` into a bundle's
contributors, CFF author and contact. Both import `dfo_data_tools.platform` already, and this
standard-library module does not add any dependency between them.
"""

from __future__ import annotations

from typing import Final

DFO_NAME: Final = "Development Finance Observatory"
"""The DFO's name as publisher, contributor, CFF author and contact."""
