"""Count a revision's actual local parser replay without replacing its parser."""

from __future__ import annotations

import sys

if __name__ == "__main__":
    # This file may be in the head checkout while the app being measured is in base.
    # Do not let the head's scripts directory shadow modules in the selected tree.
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
    """Count the parse calls of each eval request around the server's own handler, retaining
    its exact response.

    The app under measure copies the `x-eval-request` id of the question it answers onto its
    parse call. `GET /eval/reads/<id>` answers the calls with that id as `count`, and as
    `unattributed` the calls that had none, any of which may be that request's.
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
