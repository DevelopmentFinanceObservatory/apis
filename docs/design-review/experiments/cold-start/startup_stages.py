"""Stage timer for dfo_apis.app.create_app and the composed lifespan, run offline.
Does not edit source. It binds the suite's fixture release (a small test release, not the
production one) and a fake origin catalogue, patches the Gemini key check to a no-op (no key or
network here), and wraps named functions with timers at run time.
usage: startup_stages.py OUT.json [surface flags comma list: datasets,graph,presentation,skills]"""
import asyncio, contextlib, json, os, sys, tempfile, time, resource, threading, functools, gc
sys.path.insert(0, "/home/user/apis")
out_path = sys.argv[1]
flags = [f for f in (sys.argv[2].split(",") if len(sys.argv) > 2 else []) if f]
os.environ.setdefault("SEARCH_GRAPH_BASE", "https://graph.offline.invalid")
os.environ.setdefault("DFO_PUBLIC_SITE_URL", "https://site.example")
os.environ.setdefault("TYPESAFE_API_KEY", "offline-dummy")
os.environ.setdefault("GEMINI_API_KEY", "offline-dummy")
os.environ["RESOLVEKIT_CACHE_DIR"] = os.environ.get("RESOLVEKIT_CACHE_DIR", "/tmp/claude-0/s/798083557427/scratchpad/cold-start/rk")
for f in flags:
    os.environ[f"DFO_{f.upper()}_SURFACE"] = "1"
if "graph" in flags:
    os.environ.setdefault("GRAPH_DCP_BASE_URL", "https://dcp.offline.invalid")
import logging
from dfo_platform.cloud_logging import JsonFormatter
_h = logging.StreamHandler(sys.stdout); _h.setFormatter(JsonFormatter(project=None))
logging.basicConfig(level=logging.INFO, handlers=[_h])
stages = []  # (name, start_offset, duration)
T0 = time.perf_counter()
def rec(name, t, note=""):
    stages.append({"stage": name, "start_s": round(t - T0, 3), "s": round(time.perf_counter() - t, 3), "note": note})
    print(f"{name:55s} {stages[-1]['s']:7.3f} s (at +{stages[-1]['start_s']:.2f})", note, flush=True)
def wrap(mod, name, label=None):
    fn = getattr(mod, name)
    if asyncio.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def aw(*a, **k):
            t = time.perf_counter()
            try: return await fn(*a, **k)
            finally: rec(label or f"{mod.__name__}.{name}", t)
        setattr(mod, name, aw)
    else:
        @functools.wraps(fn)
        def w(*a, **k):
            t = time.perf_counter()
            try: return fn(*a, **k)
            finally: rec(label or f"{mod.__name__}.{name}", t)
        setattr(mod, name, w)
t = time.perf_counter()
import dfo_apis.app as apis_app
import search.engine.app as sea
import datasets_api.app, graph_api.app, presentation_api.app, skills_api.app  # noqa
rec("import (dfo_apis.app + 4 gated surfaces)", t)
from graph_release.context import URI_ENV_VAR
import graph_release.service as grs
import origin_catalogue.service as cs
from tests.graph_release.support import build_session_release
from tests.origin_catalogue.fake_catalogue import fake_catalogue_service
d = tempfile.mkdtemp(prefix="rel-", dir="/tmp/claude-0/s/798083557427/scratchpad/cold-start")
os.environ[URI_ENV_VAR] = "file://" + d + "/releases"
stack = contextlib.ExitStack()
stack.enter_context(cs._singleton.poisoned_for_test(fake_catalogue_service()))
t = time.perf_counter(); build_session_release(os.environ[URI_ENV_VAR]); rec("(fixture) publish test release", t)
# patches: no Gemini call
async def _noop(): return None
sea._llm_mod.warm = _noop
os.environ["DFO_FREEZE_HEAP"] = "true"
for item in [(sea, "acquire_shared_generation"), (sea, "prepare_index_views"), (sea, "_warm_sources"),
             (sea, "acquire_shared"), (sea, "search_catalogue_service"), (sea, "acquire_shared_index"),
             (sea, "acquire_shared_profiles"), (sea, "_wait_for_conversion_catalogue"),
             (sea, "search_documents"), (sea, "get_release_service"), (sea, "get_catalogue_service")]:
    try: wrap(*item, label=f"search: {item[1]}")
    except AttributeError as e: print("no such name", item[1])
import entity_resolution.shared as ers
wrap(ers, "shared_memberships", "  resolver: shared_memberships (group registry, policy)")
wrap(ers.pack, "warm_geo_forms", "  resolver: warm_geo_forms")
wrap(ers, "_build_pack", "  resolver: _build_pack (dfo_graph pack, alias index, group wordings)")
import dfo_platform.app as pa_
import dfo_platform.heap as heap
wrap(pa_, "freeze_heap", "platform: freeze_heap")
gc.collect()
n_obj_before = len(gc.get_objects())
t = time.perf_counter()
app = apis_app.create_app()
rec("create_app() total (surface construction, offline)", t, f"objects +{len(gc.get_objects())-n_obj_before}")
rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024
async def run():
    t = time.perf_counter()
    async with app.router.lifespan_context(app):
        rec("lifespan startup total (all surfaces, serial)", t)
        await asyncio.sleep(0.2)
        t2 = time.perf_counter()
    rec("lifespan shutdown", t2)
t = time.perf_counter()
try:
    asyncio.run(run())
except BaseException as e:
    rec("lifespan FAILED", t, repr(e)[:300])
rec("total process incl. everything above", T0)
out = {"flags": flags, "stages": stages, "maxrss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024}
json.dump(out, open(out_path, "w"), indent=1)
