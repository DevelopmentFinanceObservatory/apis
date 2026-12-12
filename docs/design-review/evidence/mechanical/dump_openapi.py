"""Build the composed app with all five surfaces, offline, mirroring tests/conftest.py setup."""
import os, sys, json, tempfile, contextlib
from pathlib import Path
sys.path.insert(0, "/home/user/apis")
os.environ.setdefault("SEARCH_GRAPH_BASE", "https://graph.offline.invalid")
os.environ.setdefault("DFO_PUBLIC_SITE_URL", "https://site.example")
os.environ["DFO_FREEZE_HEAP"] = "false"
from graph_release.context import URI_ENV_VAR, bound_served_release
from graph_release.service import get_release_service
import origin_catalogue.service as cs
from tests.graph_release.support import build_session_release
from tests.origin_catalogue.fake_catalogue import fake_catalogue_service
d = Path(tempfile.mkdtemp(prefix="rel-"))
os.environ[URI_ENV_VAR] = (d / "releases").as_uri()
stack = contextlib.ExitStack()
stack.enter_context(cs._singleton.poisoned_for_test(fake_catalogue_service()))
build_session_release(os.environ[URI_ENV_VAR])
stack.enter_context(bound_served_release(get_release_service()))
from dfo_platform.app import create_app
from dfo_apis.app import all_surfaces
surfaces = all_surfaces()
app = create_app(surfaces)
json.dump(app.openapi(), open(sys.argv[1], "w"), indent=1)
print("surfaces", [(s.name, s.prefix) for s in surfaces])
print("routes", len(app.routes))

from fastapi.routing import _IncludedRouter, _EffectiveRouteContext
def walk(routes):
    out = []
    for r in routes:
        if isinstance(r, _IncludedRouter):
            out.extend(walk(r.effective_candidates()))
            out.extend(walk(r.effective_low_priority_routes()))
            continue
        if isinstance(r, _EffectiveRouteContext):
            path = r.frontend_prefix + r.path if not r.path.startswith(r.frontend_prefix or "\0") else r.path
            ep = r.endpoint
            out.append({"kind": type(r.original_route).__name__, "path": path, "methods": sorted(r.methods or []),
                        "name": r.name, "include_in_schema": r.include_in_schema, "operation_id": r.operation_id or r.unique_id,
                        "deprecated": r.deprecated, "tags": [str(t) for t in r.tags],
                        "endpoint": f"{ep.__module__}.{getattr(ep,'__qualname__',ep)}" if ep else None})
            continue
        ep = getattr(r, "endpoint", None)
        out.append({"kind": type(r).__name__, "path": getattr(r, "path", ""), "methods": sorted(getattr(r, "methods", None) or []),
                    "name": getattr(r, "name", None), "include_in_schema": getattr(r, "include_in_schema", None),
                    "operation_id": None, "deprecated": None, "tags": [],
                    "endpoint": f"{ep.__module__}.{getattr(ep,'__qualname__',ep)}" if ep else None})
    return out
rows = walk(app.routes)
json.dump(rows, open(sys.argv[2], "w"), indent=1)
print(len(rows), "route entries;", sum(1 for r in rows if r["include_in_schema"] is False), "excluded")

# problem codes per surface
codes = {}
for s in surfaces:
    codes[s.name] = {k: list(v) if isinstance(v, (tuple, list)) else v for k, v in s.codes.items()}
from dfo_platform.codes import PLATFORM_CODE_CATALOGUE
codes["_platform"] = {k: list(v) if isinstance(v, (tuple, list)) else str(v) for k, v in PLATFORM_CODE_CATALOGUE.items()}
json.dump(codes, open(os.path.join(os.path.dirname(sys.argv[1]), "problem_codes.json"), "w"), indent=1, default=str)
print({k: len(v) for k, v in codes.items()})
