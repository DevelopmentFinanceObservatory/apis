"""Search eval checks: each scores one case against one raw resolve response.

``CHECKS`` maps every registered check name to its function, and ``score`` runs them all.
A check module registers itself on import with ``base.register`` (a case check) or
``base.register_part`` (a part check, which also runs on every part and inside ``parts``),
so adding a check is a new module and one import below.
"""

# Imported for the side effect: each module registers its checks; order sets CHECKS and PART_CHECKS order.
# isort: off
from dfo_apis.search.eval.checks.per_case import agreement  # noqa: F401
from dfo_apis.search.eval.checks.per_part import assumptions  # noqa: F401
from dfo_apis.search.eval.checks.per_part import candidates  # noqa: F401
from dfo_apis.search.eval.checks.per_part import departures  # noqa: F401
from dfo_apis.search.eval.checks.per_case import disposition  # noqa: F401
from dfo_apis.search.eval.checks.per_part import entities  # noqa: F401
from dfo_apis.search.eval.checks.per_case import entry_path  # noqa: F401
from dfo_apis.search.eval.checks.per_part import exclusions  # noqa: F401
from dfo_apis.search.eval.checks.per_case import groundedness  # noqa: F401
from dfo_apis.search.eval.checks.per_case import materialisation  # noqa: F401
from dfo_apis.search.eval.checks.per_part import measure  # noqa: F401
from dfo_apis.search.eval.checks.per_part import operations  # noqa: F401
from dfo_apis.search.eval.checks.per_case import parts  # noqa: F401
from dfo_apis.search.eval.checks.per_part import provenance  # noqa: F401
from dfo_apis.search.eval.checks.per_case import refusal  # noqa: F401
from dfo_apis.search.eval.checks.per_part import request  # noqa: F401
from dfo_apis.search.eval.checks.per_part import skills  # noqa: F401
from dfo_apis.search.eval.checks.per_case import structural  # noqa: F401
from dfo_apis.search.eval.checks.per_case import task_outcome  # noqa: F401
from dfo_apis.search.eval.checks.per_part import total  # noqa: F401
from dfo_apis.search.eval.checks.per_part import warnings  # noqa: F401
# isort: on
