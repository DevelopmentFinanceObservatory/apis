"""Offline cold-start probe: import time, surface construction, app construction, OpenAPI build.
Mirrors evidence/mechanical/dump_openapi.py. Read-only: writes only to the path in argv[1]."""
import os, sys, json, tempfile, contextlib, time, resource, gc
T0 = time.perf_counter()
sys.path.insert(0, "/home/user/apis")
os.environ.setdefault("SEARCH_GRAPH_BASE", "https://graph.offline.invalid")
os.environ.setdefault("DFO_PUBLIC_SITE_URL", "https://site.example")
os.environ["DFO_FREEZE_HEAP"] = "false"
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
out = {}
def mark(name, t):
    out[name] = {"s": round(time.perf_counter() - t, 3), "maxrss_mib": rss(), "gc_objects": len(gc.get_objects())}
    print(name, out[name], flush=True)
t = time.perf_counter()
import search.engine.app  # noqa
mark("import_search_engine_app", t)
t = time.perf_counter()
import datasets_api.app, graph_api.app, presentation_api.app, skills_api.app, dfo_apis.app  # noqa
mark("import_other_surfaces", t)
from graph_release.context import URI_ENV_VAR, bound_served_release
from graph_release.service import get_release_service
import origin_catalogue.service as cs
from tests.graph_release.support import build_session_release
from tests.origin_catalogue.fake_catalogue import fake_catalogue_service
d = tempfile.mkdtemp(prefix="rel-")
os.environ[URI_ENV_VAR] = "file://" + d + "/releases"
stack = contextlib.ExitStack()
stack.enter_context(cs._singleton.poisoned_for_test(fake_catalogue_service()))
t = time.perf_counter()
build_session_release(os.environ[URI_ENV_VAR])
stack.enter_context(bound_served_release(get_release_service()))
mark("fixture_release_bind (test fixture, not production)", t)
from dfo_platform.app import create_app
from dfo_apis.app import all_surfaces
t = time.perf_counter()
surfaces = all_surfaces()
mark("all_surfaces", t)
t = time.perf_counter()
app = create_app(surfaces)
mark("create_app", t)
t = time.perf_counter()
doc = app.openapi()
mark("openapi_build", t)
b = json.dumps(doc).encode()
out["openapi_bytes"] = len(b)
import gzip
out["openapi_gzip1_bytes"] = len(gzip.compress(b, 1))
out["total_s"] = round(time.perf_counter() - T0, 3)
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(out)
