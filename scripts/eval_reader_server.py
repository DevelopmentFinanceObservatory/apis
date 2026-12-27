"""Count a revision's actual local parser replay without replacing its parser."""

from __future__ import annotations

import sys

if __name__ == "__main__":
    # This file may be in the head checkout while the app being measured is in base.
    # Do not let the head's scripts directory shadow modules in the selected tree.
    sys.path.pop(0)

import os
from http.server import ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from unittest.mock import patch


def instrument(server):
    """Count calls around the server's own handler, retaining its exact response."""
    original = server.RequestHandlerClass
    lock = Lock()
    calls = [0]

    class Observed(original):
        def do_GET(self):
            if self.path == "/eval/reads":
                with lock:
                    count = calls[0]
                self._send(200, {"count": count})
                return
            super().do_GET()

        def do_POST(self):
            if self.path == "/parse":
                with lock:
                    calls[0] += 1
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

    def replay(
        store: Path, *, port: int, misses: Path, reads: Path | None = None
    ) -> ThreadingHTTPServer:
        if reads is None:
            return instrument(original(store, port=port, misses=misses))
        return instrument(original(store, port=port, misses=misses, reads=reads))

    with patch.object(reader_bank, "replay_server", replay):
        reader_bank.main()


if __name__ == "__main__":
    main()
