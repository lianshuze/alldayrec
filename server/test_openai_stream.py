"""Synthetic PCM, real streaming state machine and draft pipeline."""
import base64
import datetime as dt
import json
import os
import time

import anyio
import httpx2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from alldayrec import asr, auth, db, device_pipeline, net, openai_stream, routes_api, server, setup, tenant, ws
from test_backlog import DEVICE, SR, rig, save, tone, wav
from test_openai_asr import service


def chat(text):
    return {"choices": [{"message": {"content": "language Chinese<asr_text>" + text}}]}


@pytest.fixture
def stream(service, monkeypatch):
    for name in list(os.environ):
        if name.startswith("OPENAI_STREAM_"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(asr, "DRAFT_ENGINE", asr.OPENAI_STREAM)
    monkeypatch.setattr(asr, "ASR_VOICE_ENGINE", "")
    return service


async def decode(*chunks):
    async with openai_stream.Session() as session:
        for chunk in chunks:
            await session.send(chunk)
        await session.finish()
        return [event async for event in session.results()], openai_stream.usage(session, 0)


def test_chat_agreement_and_usage(stream, monkeypatch):
    req, resp = stream
    monkeypatch.setenv("OPENAI_ASR_API_KEY", "example")
    resp.extend((200, chat(t)) for t in ("今天", "今天好", "昨", "昨天晴晴晴晴晴晴"))
    pcm = tone(1, 1.75).tobytes()
    events, usage = anyio.run(decode, pcm[:8000], pcm[8000:])
    assert [e["end_ms"] for e in events] == [500, 1000, 1500, 1750]
    assert [e["text"] for e in events] == ["今天", "今天好", "今天", "今天晴"]
    assert [e["final"] for e in events] == [False, False, False, True]
    assert usage == dict(attempts=["openai-stream"] * 4, sent_s=4.75)
    db.add_call("draft", asr.OPENAI_STREAM, None, 10, **usage)
    assert db.usage_totals(0)["submitted_ms"] == 4750
    for (path, headers, body), e in zip(req, events):
        assert path == "/v1/chat/completions" and headers["Authorization"] == "Bearer example"
        data = json.loads(body)
        assert data["repetition_penalty"] == 1.12 and 0 < data["max_tokens"] <= 256
        part = data["messages"][0]["content"][0]
        assert part["type"] == "audio_url"
        prefix, encoded = part["audio_url"]["url"].split(",")
        assert prefix == "data:audio/wav;base64"
        assert base64.b64decode(encoded)[44:] == pcm[:32 * e["end_ms"]]


def test_quote_shift_and_exact_finish(stream):
    req, resp = stream
    resp.extend((200, chat(t)) for t in ("我说，然后然。", "我说，然后，然后然。", "我说：“然后，然后，然后。”"))
    events, _ = anyio.run(decode, tone(1, 1.5).tobytes())
    assert len(req) == 3 and events[-1]["final"]
    assert events[-1]["text"] == events[-2]["text"] == "我说，然后。"


def test_transcriptions_and_boundaries(stream, monkeypatch):
    req, resp = stream
    monkeypatch.setenv("OPENAI_STREAM_API", "transcriptions")
    monkeypatch.setenv("OPENAI_STREAM_WINDOW_S", "1.2")
    resp.extend([(200, {"text": "谢谢"})] * 6)
    voice, silence = tone(1, .5).tobytes(), bytes(SR)
    events, _ = anyio.run(decode, silence, voice, silence, voice * 3)
    assert [(e["start_ms"], e["end_ms"]) for e in events if e["final"]] == [(500, 1500), (1500, 2700), (2700, 3000)]
    assert all(e["text"] == "谢谢" for e in events)
    assert all(p == "/v1/audio/transcriptions" and b"RIFF" in b for p, _, b in req)
    assert max(len(b) for _, _, b in req) < 1.2 * 2 * SR + 1024
    assert anyio.run(decode) == ([], dict(attempts=[], sent_s=0))


def test_thirty_minutes(stream, monkeypatch):
    calls = []
    async def recognize(self, samples):
        calls.append(len(samples))
        return "ok"
    monkeypatch.setattr(openai_stream.Session, "recognize", recognize)

    async def run():
        async with openai_stream.Session() as s, anyio.create_task_group() as tg:
            async def pump():
                chunk = tone(1, 30).tobytes()
                for _ in range(60):
                    await s.send(chunk)
                await s.finish()
            tg.start_soon(pump)
            return [event["end_ms"] async for event in s.results() if event["final"]]
    assert anyio.run(run) == list(range(15000, 1800001, 15000))
    assert len(calls) == 3600 and max(calls) == 15 * SR


@pytest.mark.parametrize("setting", ["API", "STEP_S", "WINDOW_S", "REPETITION_PENALTY", "MAX_TOKENS"])
def test_invalid_stream_config(stream, monkeypatch, setting):
    monkeypatch.setenv("OPENAI_STREAM_" + setting, "nan")
    with pytest.raises(SystemExit, match="OPENAI_STREAM"):
        asr.validate()


def test_probe_and_status(stream, monkeypatch):
    req, resp = stream
    monkeypatch.setenv("OPENAI_STREAM_REPETITION_PENALTY", "1")
    monkeypatch.setenv("OPENAI_STREAM_MAX_TOKENS", "23")
    assert not asr.validate() and not setup.configure(0, asr.engines())
    client = TestClient(server.app)
    monkeypatch.setattr(auth, "hide_operator_diagnostics", lambda: False)
    status = client.get("/api/status").json()
    assert status["draft_engine"] == asr.OPENAI_STREAM and "asr" in status
    resp.append((200, chat("")))
    assert client.post("/api/asr/test").json() == {"ok": True, "timing": "vad"}
    assert len(req) == 1 and req[0][0] == "/v1/chat/completions"
    payload = json.loads(req[0][2])
    assert payload["max_tokens"] == 23 and "repetition_penalty" not in payload
    monkeypatch.setattr(asr, "ENGINE", "qwen")
    assert routes_api.voice_engine() == asr.window_engine() == asr.OPENAI
    monkeypatch.setattr(asr, "ENGINE", asr.OPENAI_STREAM)
    with pytest.raises(SystemExit, match="DRAFT_ENGINE"):
        asr.validate()


def test_failure_and_cancellation(stream, monkeypatch):
    req, resp = stream
    resp.append((503, {"message": "private"}))
    pcm = tone(1, .5).tobytes()
    with pytest.raises(asr.ASRError, match="busy") as err:
        anyio.run(decode, pcm)
    assert "private" not in repr(err.value) and len(req) == 1
    active = 0

    async def slow(request):
        nonlocal active
        active += 1
        try:
            assert active == 1
            await anyio.sleep_forever()
        finally:
            active -= 1
    monkeypatch.setattr(net, "TRANSPORT", httpx2.MockTransport(slow))
    monkeypatch.setenv("OPENAI_ASR_CONCURRENCY", "2")
    monkeypatch.setattr(asr, "_adapter", None)

    async def cancel():
        async with anyio.create_task_group() as tg:
            tg.start_soon(decode, pcm)
            tg.start_soon(decode, pcm)
            with anyio.fail_after(2):
                while not active:
                    await anyio.sleep(.01)
            tg.cancel_scope.cancel()
        assert active == asr.compatible().active == 0
    anyio.run(cancel)

    async def paused():
        raise RuntimeError("paused")
    monkeypatch.setattr(tenant, "require_processing", paused)
    with pytest.raises(RuntimeError, match="paused"):
        anyio.run(decode, pcm)


def test_pipeline_idle_flush(stream, tmp_path, monkeypatch):
    async def never(x, partial=None):
        await anyio.sleep_forever()
    monkeypatch.setattr(asr, "ENGINE", "qwen")
    rig(tmp_path, monkeypatch, never)
    monkeypatch.setattr(asr, "DRAFT_ENGINE", asr.OPENAI_STREAM)
    monkeypatch.setattr(device_pipeline, "STREAM_IDLE_S", .4)
    pushed = []

    async def broadcast(message):
        if message["type"] == "partial" and message["row"]:
            pushed.append(message["row"])
    monkeypatch.setattr(ws, "broadcast", broadcast)
    stream[1].extend([(200, chat("听到了"))] * 5)

    async def run():
        async with anyio.create_task_group() as tg:
            tg.start_soon(device_pipeline.pipeline, DEVICE)
            await anyio.sleep(.1)
            await anyio.to_thread.run_sync(save, dt.datetime.now() - dt.timedelta(seconds=2), wav(tone(1, 2)))
            with anyio.fail_after(10):
                while not db.drafts("", None, DEVICE):
                    await anyio.sleep(.1)
            rows = db.drafts("", None, DEVICE)
            assert pushed and len(rows) == 1
            assert all(r["engine"] == "openai-stream" and r["text"] == "听到了" for r in pushed + rows)
            tg.cancel_scope.cancel()
    anyio.run(run)


def test_diagnose_ignores_saved_cloud_key(stream, monkeypatch):
    monkeypatch.delenv("LLM_API_KEY")
    monkeypatch.setattr(setup, "saved", lambda: "unused")
    monkeypatch.setattr(setup, "probe", lambda *a: pytest.fail("unexpected cloud probe"))
    stream[1].append((200, chat("")))
    report = anyio.run(setup.report, 1, True)
    assert report["asr"]["ok"] and report["key_check"] == "not_configured"
