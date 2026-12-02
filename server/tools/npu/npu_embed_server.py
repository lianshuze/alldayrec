"""The voiceprint service: CAM++ on the RK3566's NPU, over HTTP, for the AllDayRec container's infer.embedder().

POST /embed   body: mono 16 kHz little-endian int16 PCM, any length up to MAX_BODY
              200: the sentence's unit voiceprint, float32 little-endian, DIM of them (192 for campplus)
              204: too little speech for one fbank frame (the caller then leaves that sentence without one)
GET  /health {"ok": true, "model": <file name>, "dim": DIM, "frames": FRAMES}: what the caller checks its own
             NPU_EMBED_MODEL/NPU_EMBED_DIM against, so another model's voiceprints are never mixed with stored ones
GET  /metrics calls, errors, seconds, windows since the start

It runs on the host, not in the container: rknn-toolkit-lite2's own check wants /dev/dri/renderD129 (RK3588's second
NPU), the RK3566 has only renderD128, and remapping does not pass it either. See README.md.

The features: kaldi 80-bin log-mel (25 ms window, 10 ms hop, snip edges, no dither) with the sentence's own mean
subtracted. The model's shape is fixed at FRAMES (2 s) frames, so a longer sentence is cut into overlapping windows and
their unit voiceprints averaged: that is the voiceprint the stored rows were made with, and a whole-span embedding
(what sherpa-onnx's extractor does) is not the same vector (cosine 0.91, sometimes 0.36).
"""
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import kaldi_native_fbank as knf
import numpy as np
from rknnlite.api import RKNNLite

MODEL = os.environ.get("NPU_VOICEPRINT_MODEL", "/vol1/alldayrec/rknn-test/campplus-npu.rknn")
PORT = int(os.environ.get("NPU_EMBED_PORT", "8799"))
HOST = os.environ.get("NPU_EMBED_HOST", "0.0.0.0")
FRAMES = 200            # 2 s at a 10 ms hop: the rknn model's static shape
MAX_BODY = 2 << 20      # 30 s of int16 at 16 kHz is 960 kB; the server asks for 15 s or less
LOG_SLOW_S = 2.0

_lock = threading.Lock()  # the NPU is one resource
_stats = {"calls": 0, "errors": 0, "seconds": 0.0, "windows": 0}


def _runtime() -> RKNNLite:
    r = RKNNLite()
    if r.load_rknn(MODEL) != 0:
        raise SystemExit(f"load_rknn failed: {MODEL}")
    if r.init_runtime() != 0:  # no core_mask: RK3566 does not take one (only RK3588/RK3576 do)
        raise SystemExit("init_runtime failed")
    return r


RUNTIME = _runtime()


def _probe() -> int:
    """The model's output size, from one run at start: /health reports this model's, not a constant's (a swapped
    model that answers the wrong dimension is exactly what the caller must catch)."""
    out = np.asarray(RUNTIME.inference(inputs=[np.zeros((1, FRAMES, 80), np.float32)])[0]).reshape(-1)
    if out.size == 0:
        raise SystemExit(f"{MODEL}: no output for a probe input")
    return int(out.size)


DIM = _probe()


def _fbank(x: np.ndarray) -> np.ndarray | None:
    """80 log-mel frames of int16 samples, the sentence's mean removed (CMN: CAM++ loses half its separation without
    it); None when there is not one frame."""
    o = knf.FbankOptions()
    o.frame_opts.samp_freq, o.frame_opts.dither, o.frame_opts.snip_edges, o.mel_opts.num_bins = 16000, 0, True, 80
    f = knf.OnlineFbank(o)
    f.accept_waveform(16000, x.astype(np.float32).tolist())
    f.input_finished()
    n = f.num_frames_ready
    if n == 0:
        return None
    feat = np.vstack([f.get_frame(i) for i in range(n)]).astype(np.float32)
    return feat - feat.mean(axis=0, keepdims=True)


def embed(pcm: bytes) -> tuple[np.ndarray | None, int]:
    """int16 PCM -> (unit voiceprint, windows used); (None, 0) when there is no frame to take."""
    feat = _fbank(np.frombuffer(pcm, dtype=np.int16))
    if feat is None:
        return None, 0
    if feat.shape[0] < FRAMES:
        pad = np.full((FRAMES - feat.shape[0], feat.shape[1]), float(feat.min()), np.float32)
        wins = [np.vstack([feat, pad])]
    else:
        step = FRAMES // 2
        wins = [feat[i:i + FRAMES] for i in range(0, feat.shape[0] - FRAMES + 1, step)]
    outs = []
    for w in wins:
        e = np.asarray(RUNTIME.inference(inputs=[w[None]])[0])[0].astype(np.float32)
        n = float(np.linalg.norm(e))
        if n > 0:
            outs.append(e / n)
    if not outs:
        return None, 0
    acc = np.mean(outs, axis=0).astype(np.float32)
    n = float(np.linalg.norm(acc))
    return (acc / n if n > 0 else acc), len(wins)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):  # no per-request line: /metrics has the numbers
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json"):
        try:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):  # the caller gave up (its timeout): not this service's error
            pass

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, json.dumps({"ok": True, "model": os.path.basename(MODEL), "dim": DIM,
                                               "frames": FRAMES}).encode())
        if self.path == "/metrics":
            return self._send(200, json.dumps({**_stats, "model": os.path.basename(MODEL), "dim": DIM}).encode())
        self._send(404, b'{"error":"not found"}')

    def do_POST(self):
        if self.path != "/embed":
            return self._send(404, b'{"error":"not found"}')
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return self._send(400, b'{"error":"empty body"}')
        if n > MAX_BODY:
            return self._send(413, json.dumps({"error": f"{n} bytes, at most {MAX_BODY}"}).encode())
        body = self.rfile.read(n)
        t0 = time.perf_counter()
        try:
            with _lock:
                vec, windows = embed(body)
            if vec is None:
                _stats["errors"] += 1
                return self._send(204, b"")
            dt = time.perf_counter() - t0
            _stats["calls"] += 1
            _stats["seconds"] += dt
            _stats["windows"] += windows
            if dt > LOG_SLOW_S:
                print(f"slow: {n} bytes, {windows} windows, {dt:.1f}s", flush=True)
            self._send(200, vec.astype("<f4").tobytes(), "application/octet-stream")
        except Exception as e:
            _stats["errors"] += 1
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}).encode())


if __name__ == "__main__":
    print(f"voiceprint service: model={MODEL} port={PORT} dim={DIM} frames={FRAMES}", flush=True)
    ThreadingHTTPServer((HOST, PORT), Handler).serve_forever()
