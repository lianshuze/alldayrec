"""infer.py without its model files (none in CI): the CMVN reader, and check() naming every missing or different file."""
import struct

import numpy as np
import pytest

from alldayrec import infer


def test_cmvn_and_check(tmp_path, monkeypatch):
    stats = np.array([[2.0, 4.0, 2.0], [6.0, 20.0, 0.0]])  # count 2: means 1, 2; variances 2, 6
    (tmp_path / infer.CMVN).write_bytes(b"\0BDM \4" + struct.pack("<i", 2) + b"\4" + struct.pack("<i", 3) + stats.astype("<f8").tobytes())
    mean, istd = infer.cmvn(tmp_path / infer.CMVN)
    assert np.allclose(mean, [1, 2]) and np.allclose(istd, [1 / np.sqrt(2), 1 / np.sqrt(6)])
    with pytest.raises(SystemExit) as e:
        infer.check(tmp_path)
    assert infer.MN10 not in str(e.value), "a scene model only when SOUND_MODEL names it"
    assert infer.DNSMOS not in str(e.value), "the quality model only with QUALITY=1"
    monkeypatch.setenv("SOUND_MODEL", "mn10_as")
    monkeypatch.setenv("QUALITY", "1")
    with pytest.raises(SystemExit) as e:
        infer.check(tmp_path)
    assert all(n in str(e.value) for n in infer.MODELS) and "another sha256" in str(e.value) and "is missing" in str(e.value)
    assert all(u in str(e.value) for u in infer.SOURCES.values()) and "delete a wrong one and restart" in str(e.value), "where the pinned one is"


def test_fetch(tmp_path, monkeypatch):
    """fetch(): a missing file is downloaded and kept only with the pinned sha256; one already there is left to check();
    a download that fails stops the start once, saying where the file is."""
    import hashlib
    import io
    import urllib.error
    import urllib.request
    body = {"http://m/a": b"model a", "http://m/b": b"not b"}

    def urlopen(url, timeout):
        if url not in body:
            raise urllib.error.HTTPError(url, 404, "Not Found", {}, None)
        return io.BytesIO(body[url])
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(infer, "MODELS", {"a": hashlib.sha256(b"model a").hexdigest(), "b": "0" * 64, "c": "1" * 64, "d": "2" * 64})
    (tmp_path / "m").mkdir()
    (tmp_path / "m/c").write_bytes(b"there")
    monkeypatch.setattr(infer, "SOURCES", {"a": "http://m/a", "c": "http://m/c"})
    infer.fetch(tmp_path / "m")
    assert sorted(p.name for p in (tmp_path / "m").iterdir()) == ["a", "c"] and (tmp_path / "m/a").read_bytes() == b"model a"
    monkeypatch.setattr(infer, "SOURCES", {"b": "http://m/b"})
    with pytest.raises(SystemExit, match="http://m/b has sha256"):
        infer.fetch(tmp_path / "m")
    monkeypatch.setattr(infer, "SOURCES", {"d": "http://m/d"})
    with pytest.raises(SystemExit, match=r"downloading d from http://m/d failed: HTTP Error 404.*only the file at its URL.*put it in"):
        infer.fetch(tmp_path / "m")
    assert sorted(p.name for p in (tmp_path / "m").iterdir()) == ["a", "c"], "nothing kept of a bad or failed download"


def test_npu_voiceprints(monkeypatch):
    """embedder(): the service's /health must name the model this server expects, and each answer must be that model's
    dimension; a 204 (too little speech), another dimension and no answer at all each mean no voiceprint for that
    sentence, never an exception (a service restart must not stop a pass)."""
    import json
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    state = {"model": infer.NPU_EMBED_MODEL, "dim": infer.NPU_EMBED_DIM, "status": 200}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._send(200, json.dumps({"ok": True, "model": state["model"], "dim": state["dim"]}).encode())

        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if state["status"] != 200:
                return self._send(state["status"], b"")
            self._send(200, np.ones(state["dim"], np.float32).tobytes(), "application/octet-stream")

    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setattr(infer, "NPU_EMBED_URL", f"http://127.0.0.1:{srv.server_port}/embed")
    monkeypatch.setattr(infer, "NPU_EMBED_TRIES", 1)
    try:
        embed = infer.embedder()
        v = embed(np.zeros(16000, np.int16))
        assert v is not None and abs(float(np.linalg.norm(v)) - 1) < 1e-6, "a unit voiceprint"
        state["status"] = 204
        assert embed(np.zeros(16000, np.int16)) is None, "too little speech for a frame: none"
        state["status"] = 200
        state["dim"] = 512  # what a swapped model once was
        assert embed(np.zeros(16000, np.int16)) is None, "another dimension: none"
        state["model"] = "eres2net.rknn"
        with pytest.raises(SystemExit, match="another model's voiceprints"):
            infer.embedder()
    finally:
        srv.shutdown()
        srv.server_close()
