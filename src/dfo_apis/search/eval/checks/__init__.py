"""Search eval checks: each scores one case against one raw resolve response.

``CHECKS`` maps every registered check name to its function, and ``score`` runs them all.
A check module registers itself on import with ``base.register`` (a case check) or
``base.register_part`` (a part check, which also runs on every part and inside ``parts``),
so adding a check is a new module and one import below.
"""

from dfo_apis.search.eval.checks import (  # noqa: F401 (imported to register each check)
    agreement,
    assumptions,
    candidates,
    departures,
    disposition,
    entities,
    entry_path,
    exclusions,
    groundedness,
    materialisation,
    measure,
    operations,
    parts,
    provenance,
    refusal,
    request,
    skills,
    structural,
    task_outcome,
    total,
    warnings,
)
