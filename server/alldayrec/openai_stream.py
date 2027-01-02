"""Growing-window draft ASR. The pump awaits each decode, so a slow server applies backpressure."""
import base64
import math
import os
import re
from dataclasses import dataclass
from os.path import commonprefix

import anyio
import numpy as np

from alldayrec import asr, audio, openai_asr, tenant
from alldayrec.segmenter import SR


@dataclass(frozen=True)
class Config:
    api: str
    step: int
    window: int
    penalty: float
    tokens: int

    @classmethod
    def read(cls):
        def get(name, default):
            return os.getenv("OPENAI_STREAM_" + name, "").strip() or default

        def number(name, default, cast=float):
            try:
                value = cast(get(name, default))
                if math.isfinite(value) and value > 0:
                    return value
            except (ValueError, OverflowError):
                pass
            raise asr.ASRError("config", user_hint=f"Check OPENAI_STREAM_{name}")

        api = get("API", "chat")
        if api not in ("chat", "transcriptions"):
            raise asr.ASRError("config", user_hint="Check OPENAI_STREAM_API")
        if api == "chat" and not os.getenv("OPENAI_ASR_BASE_URL", "").strip():
            raise asr.ASRError("config", user_hint="Set OPENAI_ASR_BASE_URL for chat")
        step, window = number("STEP_S", .5), number("WINDOW_S", 15)
        if not .01 <= step <= window <= 60:
            raise asr.ASRError("config", user_hint="Check OPENAI_STREAM_STEP_S and OPENAI_STREAM_WINDOW_S")
        return cls(api, round(step * SR), round(window * SR),
                   number("REPETITION_PENALTY", 1.12), number("MAX_TOKENS", 256, int))


def usage(session, duration):
    return dict(attempts=[asr.OPENAI_STREAM] * session.requests, sent_s=session.sent / SR)


def _display(prefix, text):
    """Keep the agreed words even when a later punctuation edit shifts the suffix."""
    if text.startswith(prefix):
        return text
    words = re.sub(r"\W", "", prefix)
    if words and re.sub(r"\W", "", text).startswith(words):
        end = list(re.finditer(r"\w", text))[len(words)-1].end()
        # A newly inserted opening quote was discarded with the replacement prefix.
        tail = text[end:]
        for left, right in (("“", "”"), ("「", "」")):
            if text[:end].count(left) > prefix.count(left):
                tail = tail.replace(right, "", 1)
        if not prefix[-1].isalnum():
            tail = tail.lstrip("，。！？,.!? ")
        return prefix + tail
    return prefix + text[len(prefix):]


class Session:
    """One producer (send, then finish) and one concurrent consumer (results). Times are session-relative."""

    def __init__(self):
        self.requests = self.sent = 0
        self.start = 0
        self._reset()

    def _reset(self):
        self.pcm = bytearray()
        self.previous = self.committed = ""
        self.decoded = 0

    async def __aenter__(self):
        self.adapter = asr.compatible()
        self.config = Config.read()
        self.tx, self.rx = anyio.create_memory_object_stream(32)
        return self

    async def __aexit__(self, *exc):
        self.tx.close()
        self.rx.close()

    async def results(self):
        async for event in self.rx:
            yield event

    async def recognize(self, samples):
        """Reuse the batch adapter's validated destination, total timeout, redirect ban and response limit."""
        c, cfg = self.adapter.config, self.config
        wav = audio.wav(samples)
        if len(wav) > c.max_bytes:
            raise openai_asr._error("size", 413)
        url = c.endpoint
        if cfg.api == "chat":
            url = url.removesuffix("/audio/transcriptions") + "/chat/completions"
            data = "data:audio/wav;base64," + base64.b64encode(wav).decode("ascii")
            part = {"type": "audio_url", "audio_url": {"url": data}}
            payload = dict(model=c.model, messages=[dict(role="user", content=[part])], temperature=0,
                           max_tokens=min(cfg.tokens, 32 + math.ceil(16 * len(samples) / SR)))
            if cfg.penalty > 1:
                payload["repetition_penalty"] = cfg.penalty
            kwargs = dict(json=payload)
        else:
            fields = dict(model=c.model, response_format="json")
            if c.language:
                fields["language"] = c.language
            kwargs = dict(data=fields, files={"file": ("audio.wav", wav, "audio/wav")})
        async with self.adapter.stream_lock, self.adapter.slot(True):
            await tenant.require_processing()
            self.requests += 1
            self.sent += len(samples)
            result = await self.adapter.request("POST", url, **kwargs)
        try:
            raw = result["choices"][0]["message"]["content"] if cfg.api == "chat" else result["text"]
        except (KeyError, IndexError, TypeError):
            raise openai_asr._error("json") from None
        return openai_asr.transcript(raw).strip()

    async def _decode(self, final):
        samples = np.frombuffer(self.pcm, np.int16)
        if len(samples) == self.decoded:
            # finish() on a step boundary: reuse the full decode without billing it twice.
            text = self.previous
        else:
            quiet = np.mean(samples[self.decoded:].astype(np.float32) ** 2) < 64 ** 2
            if quiet and not self.decoded:
                self.start += len(samples)
                self._reset()
                return
            final = final or quiet or len(samples) == self.config.window
            text = await self.recognize(samples)
            # LocalAgreement-2: only consecutive matching hypotheses may extend the stable prefix.
            agreed = commonprefix((self.previous, text))
            if agreed.startswith(self.committed):
                self.committed = agreed
        display = _display(self.committed, text or self.previous)
        self.previous, self.decoded = text, len(samples)
        end = self.start + len(samples)
        if display:
            await self.tx.send(dict(start_ms=round(self.start * 1000 / SR), end_ms=round(end * 1000 / SR),
                                    text=display, final=final))
        if final:
            self.start = end
            self._reset()

    async def send(self, pcm: bytes):
        remaining = memoryview(pcm)
        while remaining:
            target = 2 * min(self.config.window, self.decoded + self.config.step)
            n = min(len(remaining), target - len(self.pcm))
            self.pcm.extend(remaining[:n])
            remaining = remaining[n:]
            if len(self.pcm) == target:
                await self._decode(False)

    async def finish(self):
        if self.pcm:
            await self._decode(True)
        self.tx.close()
