"""Count a revision's parser replay without replacing its parser."""

from __future__ import annotations

import sys

if __name__ == "__main__":
    # This file may be in head while the app is in base, so head's scripts must not shadow modules.
    sys.path.pop(0)

import os
from collections import Counter
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from unittest.mock import patch

REQUEST_ID_HEADER = "x-eval-request"
COUNT_PATH = "/eval/reads/"


def instrument(server):
    """Count parse calls per eval request around the server's handler, keeping its exact response.

    Calls without an `x-eval-request` id count as `unattributed`.
    """
    original = server.RequestHandlerClass
    lock = Lock()
    calls: Counter[str | None] = Counter()

    class Observed(original):
        def do_GET(self):
            if not self.path.startswith(COUNT_PATH):
                super().do_GET()
                return
            with lock:
                found = {
                    "count": calls[self.path.removeprefix(COUNT_PATH)],
                    "unattributed": calls[None],
                }
            self._send(200, found)

        def do_POST(self):
            if self.path == "/parse":
                with lock:
                    calls[self.headers.get(REQUEST_ID_HEADER)] += 1
            super().do_POST()

    server.RequestHandlerClass = Observed
    return server


def main():
    import dfo_apis
    import dfo_data_tools
    import search.eval.reader_bank as reader_bank

    root = Path(os.environ["EVAL_SELECTED_CHECKOUT"]).resolve()
    for module in (dfo_apis, dfo_data_tools, reader_bank):
        if not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f"{module.__name__} was not loaded from the selected checkout")
    original = reader_bank.replay_server

    def replay(*args, **kwargs) -> ThreadingHTTPServer:
        return instrument(original(*args, **kwargs))

    with patch.object(reader_bank, "replay_server", replay):
        reader_bank.main()


if __name__ == "__main__":
    main()
