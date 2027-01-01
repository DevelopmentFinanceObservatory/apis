"""Each door contributes to the `Surface`. A classifier returns `None` for an unrecognised exception
so the next door's can try. Admission checks are synchronous, filter requests themselves and run
before FastAPI parses request bodies.
"""

from __future__ import annotations
