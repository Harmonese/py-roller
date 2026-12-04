import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.error import HTTPError

import pytest

from pyroller.backends import llm
from pyroller.config import EngineConfig


@pytest.mark.parametrize("code", [301, 302, 303, 307, 308])
def test_redirect_never_reaches_another_endpoint_or_saves_credentials(
    tmp_path, monkeypatch, code
):
    secret = "dummy-redirect-key"
    monkeypatch.setenv("PYROLLER_TEST_REDIRECT_KEY", secret)
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            requests.append((self.path, self.headers.get("Authorization")))
            self.send_response(code)
            self.send_header("Location", destination)
            self.send_header("Content-Length", str(len(secret)))
            self.end_headers()
            self.wfile.write(secret.encode())

        def do_GET(self):
            requests.append((self.path, self.headers.get("Authorization")))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *args):
            pass

    source = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    target = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    destination = f"http://127.0.0.1:{target.server_port}/redirected"
    threads = [
        Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
        for server in (source, target)
    ]
    for thread in threads:
        thread.start()
    cfg = EngineConfig(
        alignment_backend="llm",
        llm_base_url=f"http://127.0.0.1:{source.server_port}/v1",
        llm_model="test",
        llm_api_key_env="PYROLLER_TEST_REDIRECT_KEY",
        cache_dir=tmp_path / "cache",
    )
    try:
        with pytest.raises(RuntimeError, match="redirect.*refused"):
            llm.complete(cfg, {"model": "test"}, tmp_path / "out", lambda p: p)
    finally:
        for server in (source, target):
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join(timeout=2)
    assert requests == [("/v1/chat/completions", "Bearer " + secret)]
    error = json.loads((tmp_path / "out/error.json").read_text())
    assert error["status"] == code and secret not in error["message"]
    assert not list((tmp_path / "cache").rglob("response.json"))


def test_broken_error_body_does_not_hide_redirect_refusal(tmp_path, monkeypatch):
    monkeypatch.setenv("PYROLLER_TEST_REDIRECT_KEY", "dummy-key")
    closed = []

    class BrokenBody:
        def read(self, *args):
            raise ConnectionResetError("reset")

        def close(self):
            closed.append(True)

    def transport(*args, **kwargs):
        raise HTTPError("http://example.test/v1", 302, "redirect", {}, BrokenBody())

    monkeypatch.setattr(llm, "open_request", transport)
    cfg = EngineConfig(
        alignment_backend="llm",
        llm_base_url="http://example.test/v1",
        llm_model="test",
        llm_api_key_env="PYROLLER_TEST_REDIRECT_KEY",
        cache_dir=tmp_path / "cache",
    )
    with pytest.raises(RuntimeError, match="redirect.*refused"):
        llm.complete(cfg, {}, tmp_path / "out", lambda p: p)
    assert closed
