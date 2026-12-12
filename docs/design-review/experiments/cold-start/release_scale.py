"""How the graph release view build scales with series rows. Builds a synthetic release from the
suite's session release with the `series` part repeated K times (entity1 suffixed per copy so rows
stay distinct), then opens it through ReleaseService and prints the `graph_release_opened` build
times. A synthetic scaling probe, not the production release: its parts are not the real shape.
usage: release_scale.py K [K...]"""
import sys, os, tempfile, json, time, logging, re
sys.path.insert(0, "/home/user/apis")
import pyarrow as pa, pyarrow.compute as pc
from tests.graph_release import support as sup
from graph_release.format import conform_part
from graph_release.context import URI_ENV_VAR
import graph_release.service as grs
from graph_release.service import get_release_service, release_release_service
from graph_release.declarations import DECLARATIONS
from tests.code_index.support import INDEX_FIXTURE
msgs = []
class H(logging.Handler):
    def emit(self, r):
        f = getattr(r, "dfo_json_fields", None) or {}
        for k, v in r.__dict__.items():
            if isinstance(v, dict) and v.get("event") == "graph_release_opened": msgs.append(v)
logging.getLogger("graph_release.service").addHandler(H()); logging.getLogger("graph_release.service").setLevel(logging.INFO)
res = []
for k in map(int, sys.argv[1:]):
    tables = dict(sup.platform_parts().tables())
    for name, rows in sup.slice_series_tables().items():
        base = tables[name] if name != "series" else tables[name].slice(0, 0)
        if name == "series" and k > 1:
            copies = [rows] + [rows.set_column(rows.schema.get_field_index("entity1"), "entity1",
                      pc.binary_join_element_wise(rows["entity1"], pa.scalar(f"_{i}"), "")).cast(rows.schema) for i in range(1, k)]
            rows = pa.concat_tables(copies)
        tables[name] = conform_part(pa.concat_tables([base.cast(sup._plain(base.schema)), rows], promote_options="default"), name=name)
    d = tempfile.mkdtemp(prefix="rs-", dir="/tmp/claude-0/s/798083557427/scratchpad/cold-start")
    uri = "file://" + d + "/releases"
    t = time.perf_counter()
    sup.build_test_release(uri, tables=tables, blobs={"code_index_blocks": INDEX_FIXTURE.read_bytes(),
        "declarations": DECLARATIONS.declarations_json(), "entities": sup.ENTITIES_FIXTURE.read_bytes()})
    built = time.perf_counter() - t
    os.environ[URI_ENV_VAR] = uri
    grs.reset_release_service()
    msgs.clear()
    t = time.perf_counter()
    try:
        svc = get_release_service()
    except Exception as e:
        print(k, "refused:", repr(e)[:300]); continue
    wall = time.perf_counter() - t
    series_rows = tables["series"].num_rows
    size = sum(os.path.getsize(os.path.join(d, "releases/parts", f)) for f in os.listdir(os.path.join(d, "releases/parts")))
    m = msgs[-1] if msgs else {}
    row = {"K": k, "series_rows": series_rows, "part_bytes": size, "open_wall_s": round(wall, 2), "build_seconds": m.get("build_seconds"), "build_ms_by_view": m.get("build_ms_by_view"), "rss_mib": round((m.get("rss_bytes") or 0) / 2**20)}
    print(json.dumps(row), flush=True); res.append(row)
    release_release_service(svc); grs.reset_release_service()
json.dump(res, open("/home/user/apis/docs/design-review/experiments/cold-start/release_scale.json", "w"), indent=1)
