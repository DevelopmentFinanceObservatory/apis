"""Give each runner an exclusive localhost socket, including during startup."""

import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx


def start(port: int = 0) -> tuple[subprocess.Popen, str]:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", port))
        url = f"http://127.0.0.1:{listener.getsockname()[1]}/w"
        fd = listener.fileno()
        server = subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).with_name("mock_server.py")),
                "--fd",
                str(fd),
                "--capture-bodies",
            ],
            pass_fds=(fd,),
        )
    try:
        with httpx.Client(timeout=1, trust_env=False) as client:
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError(f"Trial mock exited with {server.returncode}")
                try:
                    client.get(f"{url}/R01-ping/v2").raise_for_status()
                    return server, url
                except httpx.TransportError:
                    time.sleep(0.1)
        raise TimeoutError("Trial mock did not start")
    except BaseException:
        server.terminate()
        server.wait(timeout=10)
        raise
