"""The `api` stand-in: FastAPI on uvicorn in one process, with jobs run in worker threads of
the same process (asyncio.to_thread), as 06 section 6 says inline builds run.

Endpoints
  GET  /ping            a trivial handler: about 3 ms of Python work (a busy loop), JSON reply
  POST /job             body {"kind", "lanes", "runs"}: runs `lanes` jobs at once, each `runs`
                        times back to back, each run in asyncio.to_thread. Replies with the
                        start and end epoch seconds of every run.
  POST /lag/reset, GET /lag   event-loop lag samples (a task sleeping 10 ms, lateness recorded)

Run: stall_server.py PORT ROWS [SWITCH_INTERVAL_S]   (ROWS is the size of the frame and of the SDMX-CSV body)
"""
import asyncio
import io
import sys
import time

import uvicorn
from fastapi import FastAPI

import common

PORT = int(sys.argv[1])
ROWS = int(sys.argv[2])
BUSY_S = 0.003
if len(sys.argv) > 3:  # optional GIL switch interval in seconds (default 0.005)
    sys.setswitchinterval(float(sys.argv[3]))

state: dict = {}
lags: list[tuple[float, float]] = []


def _busy(seconds: float) -> None:
    end = time.perf_counter() + seconds
    x = 0
    while time.perf_counter() < end:
        x += 1


async def _lag_monitor() -> None:
    while True:
        t = time.perf_counter()
        await asyncio.sleep(0.010)
        lags.append((time.time(), (time.perf_counter() - t - 0.010) * 1000))


from contextlib import asynccontextmanager


@asynccontextmanager
async def lifespan(_app):
    state["body"] = common.sdmx_csv_body(ROWS)
    state["frame"] = common.make_frame(ROWS)
    task = asyncio.create_task(_lag_monitor())
    yield
    task.cancel()


app = FastAPI(lifespan=lifespan)


@app.get("/ping")
async def ping():
    _busy(BUSY_S)
    return {"ok": True}


def _rows_parse() -> int:
    from dc_sdmx.results import iter_data_csv_rows

    w = io.TextIOWrapper(io.BytesIO(state["body"]), encoding="utf-8", newline="")
    _roles, rows = iter_data_csv_rows(w)
    return sum(1 for _ in rows)


def _bundle_deflated() -> int:
    import zipfile

    from materialise.formats import Rendering, write_csv

    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        with zf.open(zipfile.ZipInfo("data/x.csv", date_time=(1980, 1, 1, 0, 0, 0)), "w",
                     force_zip64=True) as entry:
            write_csv([state["frame"]], rendering=Rendering(), sink=entry)
    return len(out.getvalue())


def _spin() -> int:
    """Control: 9 s of a pure-Python bytecode loop, no I/O, no allocation. The floor a GIL-holding
    Python job sets for a request on the same interpreter, whatever the job does."""
    end = time.perf_counter() + 9.0
    x = 0
    while time.perf_counter() < end:
        x += 1
    return x


JOBS = {
    "spin": _spin,
    "build": lambda: common.build_job(state["body"]),
    "xlsx": lambda: common.xlsx_job(state["frame"]),
    "rows_parse": _rows_parse,
    "bundle_csv_deflated": _bundle_deflated,
}


async def _lane(kind: str, runs: int, out: list) -> None:
    for _ in range(runs):
        start = time.time()
        await asyncio.to_thread(JOBS[kind])
        out.append((start, time.time()))


@app.post("/job")
async def job(body: dict):
    kinds = body["kinds"]  # one kind per lane, e.g. ["build", "xlsx"]
    runs = int(body.get("runs", 1))
    spans: list = []
    await asyncio.gather(*[_lane(k, runs, spans) for k in kinds])
    return {"spans": spans}


@app.post("/lag/reset")
async def lag_reset():
    lags.clear()
    return {"ok": True}


@app.get("/lag")
async def lag_get():
    return {"lags": lags}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=PORT, log_level="warning", access_log=False)
