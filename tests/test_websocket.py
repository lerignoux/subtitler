"""The websocket, over a real server.

TestClient never notices that uvicorn was started without a websocket implementation:
in-process, the route answers. In the container it did not, and every browser fell back
to polling `/api/jobs/` forever (2026-12-17: the app log is nothing but those polls).

So this test runs the same command the image runs, and asks the question the browser
asks. `requirements.txt` names the websocket library for the same reason.
"""

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_server(port: int, proc) -> None:
    deadline = time.time() + 30
    while time.time() < deadline:
        if proc.poll() is not None:
            raise AssertionError(f"uvicorn exited early: {proc.stdout.read()}")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.2)
    raise AssertionError("uvicorn did not start")


@pytest.fixture
def server(tmp_path):
    """The app, started the way the Dockerfile starts it."""
    port = free_port()
    env = {"SUBTITLER_JOBS_DIR": str(tmp_path / "jobs"), "PATH": "/usr/bin:/bin",
           "PYTHONPATH": str(ROOT), "HOME": str(Path.home())}
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "subtitler.api:app",
         "--host", "127.0.0.1", "--port", str(port)],
        cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    try:
        wait_server(port, proc)
        yield port
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()


def test_the_upgrade_is_negotiated(server):
    """The handshake is the whole point: without a websocket library uvicorn answers
    404 to `GET /ws/...`, which is what the container did on 2026-12-17."""
    import base64

    key = base64.b64encode(b"0123456789abcdef").decode()
    s = socket.create_connection(("127.0.0.1", server), timeout=10)
    s.sendall(("GET /ws/jobs/nobody HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\n"
               "Connection: Upgrade\r\nSec-WebSocket-Key: " + key + "\r\n"
               "Sec-WebSocket-Version: 13\r\n\r\n").encode())
    head = s.recv(4096).decode(errors="replace").split("\r\n")[0]
    s.close()
    assert "101" in head, f"the websocket handshake is refused: {head}"


def test_the_websocket_speaks_the_job_language(server):
    """Once upgraded, the socket says the same thing the polling endpoint would: an
    unknown job is a frame, not a closed connection."""
    import websockets.sync.client

    with websockets.sync.client.connect(f"ws://127.0.0.1:{server}/ws/jobs/nobody") as sock:
        body = json.loads(sock.recv(timeout=20))
    assert body == {"status": "error", "job_id": "nobody", "message": "unknown job"}


def test_requirements_name_the_websocket_library():
    """The app declares a websocket route, so the image must install an ASGI websocket
    implementation: uvicorn alone cannot answer the Upgrade it logs."""
    reqs = (ROOT / "requirements.txt").read_text()
    assert "websockets" in reqs, "uvicorn needs it for /ws/jobs/{id}"
