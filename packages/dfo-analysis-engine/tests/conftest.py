"""Lets tests import the support modules beside them without a `tests` package."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
