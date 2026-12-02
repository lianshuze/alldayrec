"""Local ONNX speech detection and audio classification (FireRedVAD Stream-VAD, YAMNet, pyannote's segmentation,
EfficientAT), with voiceprints from the NPU service (server/tools/npu, one HTTP call a sentence).

The local model files are pinned by their sha256 below and checked at startup: at start fetch() downloads the missing
ones (sha256-checked), then check() stops the server when one is missing or different, there is no fallback. Where they
come from: SOURCES; how the maintainer makes them: export_onnx.py. ReDimNet2 B6 is not one of them any more: the
RK3566's NPU cannot take it (server/tools/npu/README.md), so the voiceprint model lives with that service instead.
"""
import hashlib
import logging
import os
import shutil
import struct
import time
import urllib.request
from functools import cache
from pathlib import Path

import kaldi_native_fbank as knf
import numpy as np
import onnxruntime as ort

from alldayrec import tenant
from alldayrec.vad_postprocessor import StreamVadPostprocessor

DIR = Path(os.environ.get("MODELS_DIR") or tenant.DATA_DIR / "models")
THREADS = int(os.environ.get("INFER_THREADS", "4"))  # onnxruntime threads per voiceprint call (threads.INFER: calls at once)
# extended skips onnxruntime's NCHWc conv layout: on some Intel CPUs (a Xeon 6975P-C CI runner) ReDimNet2 ran 5.6x faster
# without it, on AMD (a Zen 3 desktop, EPYC 7302) 11-14 % slower; all stays the default
GRAPH_OPT = {"all": ort.GraphOptimizationLevel.ORT_ENABLE_ALL,
             "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED}[os.environ.get("INFER_GRAPH_OPT", "all")]
# The VAD hears its stream lifted to a level: its features take a fixed global CMVN, so speech 6-10 dB below the
# usual (a far lecture through a PA, a quieter speaker) had p > 0.5 on no frame at all and was never sent. Each frame is
# lifted by what brings the 90th percentile of the last 10 s's frame levels to VAD_TARGET_DB, 0 to VAD_GAIN_MAX_DB;
# only the VAD's features: the audio every other path takes (engines, voiceprints, playback) stays as it came.
VAD_TARGET_DB = -42.0
VAD_GAIN_MAX_DB = float(os.environ.get("VAD_GAIN_MAX_DB", "16"))  # 0: off, the VAD as before
LEVEL_FRAMES = 1000  # 10 s of frames
VAD, CMVN, YAMNET = "fireredvad-stream-vad.onnx", "fireredvad-cmvn.ark", "yamnet.onnx"  # YAMNET: music.py
EMB = "redimnet2-b6.onnx"  # Used by the upstream export utility only; voiceprints come from the NPU service
SEG = "pyannote-segmentation-3.0.onnx"  # transcript.turns
MN10 = "mn10_as.onnx"  # sound.py's EfficientAT, only when SOUND_MODEL names mn10_as
DNSMOS = "dnsmos-p808.onnx"  # quality.py's speech quality, only with QUALITY=1
MODELS = {  # file: sha256 (sources and licenses: export_onnx.py)
    VAD: "b3c97836130dc34fc32d56fab551e88cf9454511de2b3c250a5e6578dee74b93",
    CMVN: "c87f6f13edf0f0ec7535ddfc9cc3387d9268cb234b70182d566c5e2edf3ca473",
    YAMNET: "c114cb542a267e797c0d49cd3ad4ec7ede55d4328dc605f815d4474cec099d87",
    SEG: "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    MN10: "58d4c290739ef8f9d789cb5caa9ede47cef77866914984b9d5225e28de1fc069",
    DNSMOS: "9246480c58567bc6affd4200938e77eef49468c8bc7ed3776d109c07456f6e91",
}
FIRERED = "https://raw.githubusercontent.com/FireRedTeam/FireRedVAD/71352f2c93c110410189e0ed98ab85ea24e8ad1c/pretrained_models/onnx_models/"
SOURCES = {  # file: where fetch() downloads it from when it is missing
    VAD: FIRERED + "fireredvad_stream_vad_with_cache.onnx",
    CMVN: FIRERED + "cmvn.ark",
    YAMNET: "https://github.com/suyiiyii/alldayrec/releases/download/models-v1/yamnet.onnx",  # made as export_onnx.py says
    SEG: "https://github.com/suyiiyii/alldayrec/releases/download/models-v1/pyannote-segmentation-3.0.onnx",  # sherpa-onnx's export
    MN10: "https://github.com/suyiiyii/alldayrec/releases/download/models-v1/mn10_as.onnx",  # made as export_onnx.py says
    # DNS-Challenge's DNSMOS/DNSMOS/model_v8.onnx at 785ab12 as it is (CC BY 4.0, Microsoft)
    DNSMOS: "https://github.com/suyiiyii/alldayrec/releases/download/models-v1/dnsmos-p808.onnx",
}
FIX = ("only the file at its URL is accepted: delete a wrong one and restart to download it again, or put it in {d} "
       "yourself (export_onnx.py is how the maintainer makes a new release file, not a way to get this one)")


def sha(p: Path) -> str:
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(url: str, dest: Path, sha256: str):
    """url to dest, kept only when its sha256 is the pinned one: through dest.part (removed on any failure), renamed
    into place. RuntimeError when it is another file; honours https_proxy."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    try:
        with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as o:
            shutil.copyfileobj(r, o)
        if (got := sha(part)) != sha256:
            raise RuntimeError(f"{url} has sha256 {got}, not the pinned {sha256}")
        part.replace(dest)
    finally:
        part.unlink(missing_ok=True)


def unused() -> set:
    """The scene model files SOUND_MODEL does not name, and DNSMOS without QUALITY=1: never downloaded nor checked."""
    return ({MN10} - ({MN10} if "mn10_as" in os.environ.get("SOUND_MODEL", "").replace(" ", "").split(",") else set())
            | (set() if os.environ.get("QUALITY", "0") == "1" else {DNSMOS}))


def fetch(d: Path = DIR, skip=()):
    """Download every model file missing in d, once: one that fails to come, or is not the pinned one, stops the
    start (a file already there is left to check()). skip: those this process does without (compute.served), and
    unused()'s."""
    skip = set(skip) | unused()
    for name, url in SOURCES.items():
        if name in skip or (d / name).is_file():
            continue
        logging.getLogger(__name__).info("models: downloading %s from %s", name, url)
        try:
            download(url, d / name, MODELS[name])
        except Exception as e:  # 401/404, no network, cut short, d not writable, another file
            raise SystemExit(f"models: downloading {name} from {url} failed: {e} ({FIX.format(d=d)})")


def check(d: Path = DIR, skip=()):
    """SystemExit naming every model file that is missing in d or not the pinned one, and its URL (but skip's and
    unused()'s)."""
    skip = set(skip) | unused()
    bad = [f"{d / n} {'is missing' if not (d / n).is_file() else 'has another sha256'} (the pinned one: {SOURCES[n]})"
           for n, h in MODELS.items() if n not in skip and (not (d / n).is_file() or sha(d / n) != h)]
    if bad:
        raise SystemExit(f"models: {'; '.join(bad)}; {FIX.format(d=d)}")


def session(name: str, threads: int) -> ort.InferenceSession:
    o = ort.SessionOptions()
    o.intra_op_num_threads, o.inter_op_num_threads = threads, 1
    o.graph_optimization_level = GRAPH_OPT
    # No arena: it grows to the biggest calls (voiceprints of 15 s, 2 at once) and never gives back, 2.65 GB after 600 of
    # them; without it 0.6 GB idle, ~10 % slower (16-core desktop, the main instance's lengths). kSameAsRequested kept 3.5 GB.
    o.enable_cpu_mem_arena = False
    return ort.InferenceSession(str(DIR / name), o, providers=["CPUExecutionProvider"])


def cmvn(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Means and inverse deviations from a Kaldi binary stats matrix (2 x dim+1, doubles), as FireRedVAD computes them."""
    b = path.read_bytes()
    if b[:6] != b"\0BDM \4" or b[10:11] != b"\4":
        raise ValueError(f"{path}: not a Kaldi binary double matrix")
    rows, cols = struct.unpack_from("<i", b, 6)[0], struct.unpack_from("<i", b, 11)[0]
    s = np.frombuffer(b, "<f8", rows * cols, 15).reshape(rows, cols)
    mean = s[0, :-1] / s[0, -1]
    return mean, 1.0 / np.sqrt(np.maximum(s[1, :-1] / s[0, -1] - mean * mean, 1e-20))


@cache
def _vad() -> tuple[ort.InferenceSession, np.ndarray, np.ndarray]:
    return session(VAD, 1), *cmvn(DIR / CMVN)  # one session for every stream: run() is thread-safe, a stream's state is its caches


def fbank(x: np.ndarray, gain_db: np.ndarray | float = 0.0) -> np.ndarray:
    """80 log-mel frames (25 ms / 10 ms, snip edges, no dither) of int16 samples, CMVN applied: FireRedVAD's features.
    gain_db (per frame): as if x were that much louder there (a log-mel is the log of a power, without clipping)."""
    o = knf.FbankOptions()
    o.frame_opts.samp_freq, o.frame_opts.dither, o.frame_opts.snip_edges, o.mel_opts.num_bins = 16000, 0, True, 80
    f = knf.OnlineFbank(o)
    for i in range(0, len(x), 160000):
        f.accept_waveform(16000, x[i:i + 160000].tolist())
    _, mean, istd = _vad()
    feat = np.vstack([f.get_frame(i) for i in range(f.num_frames_ready)]) + np.reshape(gain_db, (-1, 1)) * (np.log(10) / 10)
    return ((feat - mean) * istd).astype(np.float32)


def levels(x: np.ndarray) -> np.ndarray:
    """dBFS of each fbank frame of int16 samples (mean square over its 25 ms)."""
    frames = np.lib.stride_tricks.sliding_window_view(x, 400)[::160]
    out = np.empty(len(frames))
    for i in range(0, len(frames), 1000):
        fr = frames[i:i + 1000].astype(np.float64)
        out[i:i + 1000] = 10 * np.log10((fr * fr).mean(1) / 32768 ** 2 + 1e-12)
    return out


class StreamVad:
    """FireRedStreamVad as the Segmenter uses it (detect_chunk, postprocessor) on onnxruntime: the 8 FSMN layers' caches
    carry the stream from one chunk to the next (zeros at the start, the same as none)."""

    def __init__(self):
        self.postprocessor = StreamVadPostprocessor(5, 0.5, 5, 8, 2000, 20)  # FireRedStreamVadConfig()'s defaults
        self.caches = np.zeros((8, 1, 128, 19), np.float32)
        self.levels = np.full(LEVEL_FRAMES - 1, VAD_TARGET_DB)  # its last frames' levels; at the start as if at the target: no lift

    def gain(self, x: np.ndarray) -> np.ndarray:
        """dB for each frame of x (whole frames, a chunk of the stream): up to the target, from the levels of the
        LEVEL_FRAMES up to and including it. The 90th percentile is the speech when there is some, 10 % of the frames."""
        lv = np.concatenate([self.levels, levels(x)])
        self.levels = lv[len(lv) - LEVEL_FRAMES + 1:].copy()
        windows = np.lib.stride_tricks.sliding_window_view(lv, LEVEL_FRAMES)
        # partition materializes its input: a whole hour x 1000 doubles is 2.7 GiB.
        # Bound that scratch matrix while keeping the exact order statistic per frame.
        p90 = np.empty(len(windows))
        for i in range(0, len(windows), 1000):
            p90[i:i + 1000] = np.partition(windows[i:i + 1000], LEVEL_FRAMES * 9 // 10, axis=1)[:, LEVEL_FRAMES * 9 // 10]
        return np.clip(VAD_TARGET_DB - p90, 0, VAD_GAIN_MAX_DB)

    def detect_chunk(self, x: np.ndarray) -> list:
        probs, self.caches = _vad()[0].run(None, {"feat": fbank(x, self.gain(x))[None], "caches_in": self.caches})
        return [self.postprocessor.process_one_frame(p) for p in probs.reshape(-1).tolist()]


# The voiceprint service (server/tools/npu, systemd on the NAS): POST mono 16 kHz little-endian int16 PCM, get a unit
# float32 voiceprint back. It runs CAM++ in 2 s windows on the RK3566's NPU. EMBED_TAG names that model in the rows the
# pipeline stores (seg_emb's model, voice_tools'), so a swapped model shows in the data instead of blending in: its
# sha256 is the pinned campplus-npu.rknn, and the dimension is checked on every answer (a 512-dim model once made every
# pass fail on a matmul).
NPU_EMBED_URL = os.environ.get("NPU_EMBED_URL", "http://192.168.124.9:8799/embed")
NPU_EMBED_TIMEOUT = float(os.environ.get("NPU_EMBED_TIMEOUT", "30"))
NPU_EMBED_MODEL = os.environ.get("NPU_EMBED_MODEL", "campplus-npu.rknn")  # the service's /health "model"
NPU_EMBED_DIM = int(os.environ.get("NPU_EMBED_DIM", "192"))
NPU_EMBED_SHA256 = os.environ.get(
    "NPU_EMBED_SHA256", "80590e4339efaf678a92cb3ac6ca828fc3e516d8a818fa3df77fbed12c49d20d")
NPU_EMBED_TRIES = int(os.environ.get("NPU_EMBED_TRIES", "2"))  # a restart of the service is one refused connection
EMBED_TAG = f"{NPU_EMBED_MODEL}@{NPU_EMBED_SHA256[:12]}"


def npu_health(wait: float = 0.0) -> dict:
    """The voiceprint service's /health, or {} when it cannot be reached (the service may start after this server:
    wait up to wait seconds for it)."""
    import httpx2
    url = NPU_EMBED_URL.rsplit("/", 1)[0] + "/health"
    end, err = time.monotonic() + wait, "no answer"
    while True:
        try:
            with httpx2.Client(timeout=5, trust_env=False) as http:  # private network: never a proxy from the environment
                r = http.get(url)
            if r.status_code == 200:
                return r.json()
            err = f"HTTP {r.status_code}"
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
        if time.monotonic() >= end:
            logging.warning("npu voiceprints: %s is not answering (%s): every sentence gets none until it does", url, err)
            return {}
        time.sleep(1.0)


def embedder():
    """int16 audio -> a unit voiceprint from the NPU service. None when the service is down or answers another model:
    that sentence is labelled S? instead (transcript.voices), a service restart must not stop a pass."""
    import httpx2
    health = npu_health(wait=float(os.environ.get("NPU_EMBED_WAIT", "10")))
    if health and (health.get("model"), health.get("dim")) != (NPU_EMBED_MODEL, NPU_EMBED_DIM):
        # Not a warning: stored voiceprints are that model's, and another model's would silently never match them
        raise SystemExit(
            f"npu voiceprints: {NPU_EMBED_URL} runs {health.get('model')} at {health.get('dim')} dims, this server "
            f"expects {NPU_EMBED_MODEL} at {NPU_EMBED_DIM} (NPU_EMBED_MODEL/NPU_EMBED_DIM, or the service's "
            f"NPU_VOICEPRINT_MODEL): another model's voiceprints do not match the ones already stored")
    http = httpx2.Client(timeout=httpx2.Timeout(NPU_EMBED_TIMEOUT, connect=2), trust_env=False)  # thread-safe, keeps the connection

    def embed(x: np.ndarray) -> np.ndarray:
        body = np.ascontiguousarray(x, dtype=np.int16).tobytes()
        for n in range(1, NPU_EMBED_TRIES + 1):
            try:
                r = http.post(NPU_EMBED_URL, content=body, headers={"Content-Type": "application/octet-stream"})
                if r.status_code == 204:  # too little speech for one fbank frame
                    return None
                r.raise_for_status()
                v = np.frombuffer(r.content, dtype="<f4")
                if v.size != NPU_EMBED_DIM:
                    raise ValueError(f"{v.size} dims, not {NPU_EMBED_DIM}")
                norm = float(np.linalg.norm(v))
                return v / norm if norm > 0 and np.isfinite(v).all() else None
            except Exception as e:  # a sentence without a voiceprint, not a failed pass
                if n < NPU_EMBED_TRIES:
                    time.sleep(0.2)
                    continue
                logging.warning("npu voiceprints: %s failed %d times: %s: %s", NPU_EMBED_URL, n, type(e).__name__, e)
                return None
    return embed
