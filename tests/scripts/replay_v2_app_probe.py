"""Build the replay's `/v2` app as `scripts.replay_v1_v2` builds it (`_v2_app` over an
uncached `SearchDepsCell`), over the offline fakes and no bank, post one recorded route 4
question, and print what it answered as JSON: `status`, and `checks`, the graph each edit
checks the app built read, `engine` where it is the graph the engine's deps hold.

Run as `python -m tests.scripts.replay_v2_app_probe` in a fresh process, so no pytest
fixture binds anything the replay does not bind itself (`test_replay_v2_app_process.py`).
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
from contextlib import ExitStack, nullcontext
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

# Imported here, before a caller patches `search.engine.app.create_app` with `offline_app`,
# so `search_app` builds Search's own app.
from tests.apis.search.support._search_app import search_app

PROBE_CASE = "std-02"
"""The recorded corpus case the probe posts to route 4."""


def offline_app(*, llm: Any, generation: Any, rate_cache: Any, deps_cell: Any = None) -> Any:
    """Search's app over `FakeGraph`, its resolver and `FakeSdmxClient`, with no lifespan;
    `deps_cell`, when given, holds its deps."""
    from unittest.mock import AsyncMock

    from dfo_data_tools.indexes.skills_index.shared import SharedSkillsIndex
    from dfo_data_tools.indexes.skills_index.types import SkillsIndex
    from tests.apis.search.support._fake_sdmx import FakeSdmxClient
    from tests.fixtures import FakeGraph, make_resolver

    graph = FakeGraph()
    skills = Mock(spec=SharedSkillsIndex)
    skills.index = SkillsIndex(
        skills={}, node_to_skills={}, issues=(), may_omit_published_skills=False
    )
    skills.ready = AsyncMock(return_value=skills.index)
    skills.wait_for_first_build_attempt = AsyncMock()
    application = search_app(
        graph=graph,
        resolver=make_resolver(graph),
        sdmx=FakeSdmxClient(),
        llm=llm,
        skills_index=skills,
        rate_cache=rate_cache,
        generation=generation,
    )
    application.router.lifespan_context = lambda _: nullcontext()
    if deps_cell is not None:
        from fastapi import Request

        from search.engine.deps import SEARCH_DEPS_SLOT

        deps = SEARCH_DEPS_SLOT(Request({"type": "http", "app": application}))
        deps_cell.set(deps, request_scope=nullcontext)
    return application


async def _probe() -> dict[str, Any]:
    import httpx

    from dfo_apis.v2 import edit_checks as checks_module
    from dfo_apis.v2.mount import mount_v2
    from scripts import replay_v1_v2 as replay
    from search.eval.cases import load_cases
    from search.eval.runner import build_request
    from tests.apis.v2.answer.doubles import Definitions, Ledger
    from tests.apis.v2.options_support import StoredDatasets
    from tests.fixtures import FakeLLM

    graphs: list[Any] = []
    real = checks_module.edit_checks

    def spied(*, code_index: Any, graph: Any) -> Any:
        graphs.append(graph)
        return real(code_index=code_index, graph=graph)

    (case,) = (c for c in load_cases() if c.id == PROBE_CASE)
    body = replay.route_4_body(build_request(case))
    cell = replay._uncached_cell()
    with patch.object(checks_module, "edit_checks", spied):
        app = offline_app(llm=FakeLLM(), generation=None, rate_cache=None, deps_cell=cell)
        mount_v2(app, replay._v2_app(cell))
        token = replay._CASE.set(
            replay._V2Case(definitions=Definitions(), ledger=Ledger(), stored=StoredDatasets({}))
        )
        try:
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://replay"
            ) as client:
                reply = await client.post(
                    replay.V2_PATH,
                    json=body,
                    headers={
                        "accept": "application/json",
                        replay._PRINCIPAL_HEADER: replay._PRINCIPAL,
                    },
                )
        finally:
            replay._CASE.reset(token)
    engine = cell.get().graph
    return {
        "status": reply.status_code,
        "checks": ["engine" if g is engine else type(g).__name__ for g in graphs],
    }


def main() -> None:
    import dfo_data_tools.indexes.origin_catalogue.serving.service as catalogue_service
    from dfo_data_tools.indexes.binding.catalogue import bound_catalogue
    from dfo_data_tools.indexes.binding.release import URI_ENV_VAR, bound_served_release
    from dfo_data_tools.release.serving.service import get_release_service
    from tests.data_tools.indexes.origin_catalogue.fake_catalogue import (
        FakeCatalogue,
        fake_catalogue_service,
    )
    from tests.data_tools.release.support import build_session_release

    with tempfile.TemporaryDirectory(prefix="replay-probe-release-") as directory:
        root = (Path(directory) / "releases").as_uri()
        os.environ[URI_ENV_VAR] = root
        # The offline resolver builds from an empty cache, as the suite's does.
        os.environ["RESOLVEKIT_CACHE_DIR"] = str(Path(directory) / "resolvekit")
        os.environ["RESOLVEKIT_OFFLINE"] = "1"
        build_session_release(root)
        with ExitStack() as stack:
            stack.enter_context(bound_served_release(get_release_service()))
            stack.enter_context(bound_catalogue(FakeCatalogue()))
            stack.enter_context(
                catalogue_service.singleton.poisoned_for_test(fake_catalogue_service())
            )
            print(json.dumps(asyncio.run(_probe())))


if __name__ == "__main__":
    main()
