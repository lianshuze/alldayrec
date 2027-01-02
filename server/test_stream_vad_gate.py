"""VAD gate for DRAFT_ENGINE=qwen-stream: isolated silent keepalive pieces (e.g. 100 ms every 30 s) defer opening a
WebSocket while keeping a short contiguous pre-roll so quiet, short, mid-keepalive, and post-keepalive speech starts
are sent intact; DRAFT_STREAM_VAD_GATE=0 restores immediate open."""
import datetime as dt
import time

import anyio
import numpy as np

from alldayrec import asr
from alldayrec import audio
from alldayrec import core
from alldayrec import db
from alldayrec import device_pipeline
from alldayrec import infer
from alldayrec import monitor
from alldayrec import pipeline_state
from alldayrec import qwen_stream
from alldayrec import segmenter
from alldayrec import ws
from alldayrec.tenant import T
from test_backlog import DEVICE, SR, EnergyVad, hear, rig, save, st, tone, wav
from test_stream import FakeSession


def quiet_noise(seconds: float, *, db_rms: float = -69.3, seed: int = 0) -> np.ndarray:
    """Realistic low-level room floor (~-69.3 dBFS RMS, zero runs = 0) matching a silent keepalive piece."""
    rng = np.random.default_rng(seed)
    n = round(seconds * SR)
    amp = 32768.0 * (10.0 ** (db_rms / 20.0))
    x = np.round(rng.normal(0.0, amp, n)).astype(np.int16)
    # Ensure no artificial 10 ms all-zero runs while preserving target RMS.
    x[x == 0] = 1
    return x


def _patch_fast_sleep(monkeypatch, *, stream_s: float = 0.005):
    """Speed up stream_loop's 1 s poll and 0.2 s pump sleeps for deterministic fast replay tests."""
    real_sleep = anyio.sleep

    async def fast_sleep(delay: float):
        if delay == 1:
            await real_sleep(stream_s)
        elif delay == 0.2:
            await real_sleep(0.002)
        else:
            await real_sleep(delay)

    monkeypatch.setattr(device_pipeline.anyio, "sleep", fast_sleep)


async def _upload_and_wait_edge(t: dt.datetime, pcm: np.ndarray, *, poll_s: float = 0.02):
    """Save a piece, wake audio.stream via audio.piece_in (as routes_upload does), and wait until edge_feed ingests it."""
    await anyio.to_thread.run_sync(save, t, wav(pcm))
    audio.piece_in(DEVICE)
    want_end = t + dt.timedelta(seconds=len(pcm) / SR - 0.005)
    with anyio.fail_after(5):
        while DEVICE not in T().devices or not st().edge_end or st().edge_end < want_end:
            await anyio.sleep(poll_s)
    # Give stream_loop several ticks to evaluate the newly ingested audio.
    for _ in range(4):
        await anyio.sleep(poll_s)


def test_8h_silent_keepalive_replay_opens_zero_sessions(tmp_path, monkeypatch):
    """8 hours of 100 ms low-level silent keepalives every 30 s (960 pieces) under continuous watch:
    0 qwen-stream sessions opened, 0 draft calls recorded, keepalive/online state intact, draft_to tracks cleanly."""
    async def never(x, partial=None):
        await anyio.sleep_forever()

    rig(tmp_path, monkeypatch, never)
    monkeypatch.setattr(asr, "DRAFT_ENGINE", "qwen-stream")
    monkeypatch.setattr(qwen_stream, "Session", FakeSession)
    monkeypatch.setattr(FakeSession, "ends_first", False)
    monkeypatch.setattr(device_pipeline, "DRAFT_STREAM_VAD_GATE", True)
    monkeypatch.setattr(device_pipeline, "LIVE_AUDIO_S", 9 * 3600)
    FakeSession.opened = []

    async def broadcast(msg):
        pass

    monkeypatch.setattr(ws, "broadcast", broadcast)

    sample_keepalive = quiet_noise(0.1, db_rms=-69.3, seed=42)
    rms_db, _, zero_ms, _ = audio.health(sample_keepalive)
    assert -71.0 <= rms_db <= -67.5 and zero_ms == 0, (rms_db, zero_ms)

    n_pieces = 960  # 8 hours * 120 keepalives/hour
    base_t = dt.datetime.now().replace(microsecond=0) - dt.timedelta(seconds=30 * n_pieces)
    fed_count = 0
    all_fed = anyio.Event()

    async def fake_stream(device, after=None, *, edge_s=None, spent=None):
        nonlocal fed_count
        if edge_s is None:
            await anyio.sleep_forever()
            return
        for k in range(n_pieces):
            t = base_t + dt.timedelta(seconds=30 * k)
            yield t, quiet_noise(0.1, db_rms=-69.3, seed=k)
            fed_count = k + 1
            if k % 16 == 0:
                await anyio.sleep(0)
        all_fed.set()
        await anyio.sleep_forever()

    monkeypatch.setattr(audio, "stream", fake_stream)
    _patch_fast_sleep(monkeypatch, stream_s=0.002)

    async def run():
        async with anyio.create_task_group() as tg:
            tg.start_soon(device_pipeline.pipeline, DEVICE)
            with anyio.fail_after(30):
                await all_fed.wait()
                # Let stream_loop observe the final keepalive piece several times.
                for _ in range(10):
                    await anyio.sleep(0.01)
            assert fed_count == n_pieces
            assert FakeSession.opened == [], f"expected 0 sessions, got {len(FakeSession.opened)}"
            calls = db.conn().execute("SELECT * FROM calls WHERE kind = 'draft'").fetchall()
            assert calls == [], calls
            s = st()
            assert s.drafting, "keepalive/watch online state must remain active"
            last_t = base_t + dt.timedelta(seconds=30 * (n_pieces - 1))
            assert s.edge_end == last_t + dt.timedelta(seconds=0.1)
            assert s.draft_to == last_t, (s.draft_to, last_t)
            assert db.kv(f"draft_to:{DEVICE}") == core.iso(last_t)
            status = monitor.device_status(DEVICE, s)
            assert status["draft_to"] == last_t.isoformat(timespec="seconds")
            tg.cancel_scope.cancel()

    anyio.run(run)


def test_long_continuous_silence_ring_buffer_rollover_keeps_bounded_preroll(monkeypatch):
    """Continuous silence past BUFFER_S (900 s) rolls audio_base without cursor lag or boundary errors,
    and subsequent speech sends only the bounded STREAM_PREROLL_S pre-roll plus speech."""
    monkeypatch.setattr(infer, "StreamVad", EnergyVad)
    dseg = segmenter.Segmenter()
    s = pipeline_state.PipelineState()
    t0 = dt.datetime(2027, 1, 3, 3, 0, 0)
    silent_to = 0

    # Push 1,000 s of continuous low-level silence (> BUFFER_S = 900 s).
    for sec in range(1000):
        dseg.push(t0 + dt.timedelta(seconds=sec), quiet_noise(1.0, db_rms=-69.3, seed=sec % 17))
        if s.draft_to is None:
            s.draft_to = t0
        base = max(dseg.audio_base, dseg.sample_at(s.draft_to))
        should_open, next_base, silent_to = device_pipeline.stream_gate(dseg, s, base, silent_to)
        assert not should_open
        assert next_base >= dseg.audio_base
        if next_base > base:
            s.draft_to = max(s.draft_to, dseg.time_at(next_base))

    assert dseg.audio_base == (1000 - segmenter.BUFFER_S) * SR > 0
    assert s.draft_to == t0 + dt.timedelta(seconds=1000 - device_pipeline.STREAM_PREROLL_S)

    # Real speech arrives at t = 1000 s: gate opens immediately with exactly STREAM_PREROLL_S pre-roll + speech.
    dseg.push(t0 + dt.timedelta(seconds=1000), tone(7, 1.0))
    base = max(dseg.audio_base, dseg.sample_at(s.draft_to))
    should_open, next_base, silent_to = device_pipeline.stream_gate(dseg, s, base, silent_to)
    assert should_open
    assert next_base == round((1000 - device_pipeline.STREAM_PREROLL_S) * SR)
    sent_s = (dseg.samples - next_base) / SR
    assert sent_s == device_pipeline.STREAM_PREROLL_S + 1.0


def test_quiet_whisper_and_short_word_onset_after_keepalives(tmp_path, monkeypatch):
    """After silent keepalives:
    (a1) quiet speech whose VAD prob (0.40) is between SQUEEZE_VAD (0.3) and strict VAD (0.5) opens immediately;
    (a2) a short 200 ms word after keepalives opens immediately with intact first word and exact final cursor."""

    class QuietProbVad(infer.StreamVad):
        """Returns 0.40 (> SQUEEZE_VAD 0.3, < strict VAD 0.5) on moderate-amplitude whisper frames."""

        def detect_chunk(self, x):
            if len(x) < 400:
                return []
            cs = np.empty(len(x) + 1, np.int64)
            cs[0] = 0
            np.cumsum(np.abs(x.astype(np.int32)), out=cs[1:])
            means = (cs[400::160] - cs[:len(x) - 399:160]) / 400.0
            probs = np.where(means > 200, 0.40, 0.0)
            return [self.postprocessor.process_one_frame(float(p)) for p in probs]

    # (a1) Unit proof: quiet speech below strict VAD 0.5 still triggers via loose VAD (SQUEEZE_VAD=0.3).
    monkeypatch.setattr(infer, "StreamVad", QuietProbVad)
    dseg = segmenter.Segmenter()
    s = pipeline_state.PipelineState()
    t0 = dt.datetime(2027, 1, 3, 4, 0, 0)
    silent_to = 0
    for k in range(3):
        dseg.push(t0 + dt.timedelta(seconds=30 * k), quiet_noise(0.1, db_rms=-69.3, seed=k))
        s.draft_to = s.draft_to or t0
        base = max(dseg.audio_base, dseg.sample_at(s.draft_to))
        should_open, next_base, silent_to = device_pipeline.stream_gate(dseg, s, base, silent_to)
        assert not should_open
        if next_base > base:
            s.draft_to = max(s.draft_to, dseg.time_at(next_base))

    # Quiet whisper (250 ms at prob=0.40) after 30 s gap: strict VAD stays SILENCE, loose VAD triggers!
    whisper = np.concatenate([quiet_noise(0.1, seed=10), tone(3, 0.25), quiet_noise(0.4, seed=11)])
    whisper_t = t0 + dt.timedelta(seconds=90)
    dseg.push(whisper_t, whisper)
    assert dseg.silent and dseg.pending is None and s.last_speech is None, "strict VAD stays silent on prob=0.40"
    base = max(dseg.audio_base, dseg.sample_at(s.draft_to))
    should_open, next_base, _ = device_pipeline.stream_gate(dseg, s, base, silent_to)
    assert should_open, "loose VAD must open stream on quiet whisper"
    # Pre-gap keepalive from 30 s earlier is skipped, while full whisper piece (including its 0.1 s leading pre-roll) is kept.
    assert dseg.time_at(next_base) == whisper_t
    sent = dseg.audio[next_base - dseg.audio_base:]
    assert np.array_equal(sent, whisper)

    # (a2) End-to-end pipeline test with real audio.save, stream_loop, and final_loop:
    # 2 silent keepalives (0 sessions) followed by a short 200 ms word (immediate open, intact first word, final_loop exact).
    rig(tmp_path, monkeypatch, hear)
    monkeypatch.setattr(asr, "DRAFT_ENGINE", "qwen-stream")
    monkeypatch.setattr(qwen_stream, "Session", FakeSession)
    monkeypatch.setattr(FakeSession, "ends_first", False)
    monkeypatch.setattr(device_pipeline, "DRAFT_STREAM_VAD_GATE", True)
    monkeypatch.setattr(device_pipeline, "STREAM_IDLE_S", 0.3)
    FakeSession.opened = []
    _patch_fast_sleep(monkeypatch, stream_s=0.02)

    async def broadcast(msg):
        pass

    monkeypatch.setattr(ws, "broadcast", broadcast)

    monkeypatch.setattr(audio, "DEHUM", False)

    now0 = dt.datetime.now().replace(microsecond=0) - dt.timedelta(seconds=65)
    t_ka0 = now0
    t_ka1 = now0 + dt.timedelta(seconds=30)
    t_word = now0 + dt.timedelta(seconds=60)
    word_pcm = np.concatenate([quiet_noise(0.15, seed=20), tone(8, 0.25), quiet_noise(0.6, seed=21)])

    async def run():
        async with anyio.create_task_group() as tg:
            tg.start_soon(device_pipeline.pipeline, DEVICE)
            await _upload_and_wait_edge(t_ka0, quiet_noise(0.1, seed=1))
            await _upload_and_wait_edge(t_ka1, quiet_noise(0.1, seed=2))
            assert FakeSession.opened == [], "silent keepalives must not open sessions"

            await _upload_and_wait_edge(t_word, word_pcm)
            db.put_kv(f"end_at:{DEVICE}", core.iso(t_word + dt.timedelta(seconds=1.0)))
            with anyio.fail_after(15):
                while len(db.drafts("", None, DEVICE)) < 1 or not (
                    st().done_to and st().done_to >= t_word + dt.timedelta(seconds=0.95)
                ):
                    await anyio.sleep(0.05)

            assert len(FakeSession.opened) == 1
            sent_pcm = np.frombuffer(bytes(FakeSession.opened[0].pcm), np.int16)
            assert np.array_equal(sent_pcm, word_pcm), "short word and its leading pre-roll sent intact"
            drafts = db.drafts("", None, DEVICE)
            assert [r["text"] for r in drafts] == ["8"], drafts
            assert abs((dt.datetime.fromisoformat(drafts[0]["start"]) - (t_word + dt.timedelta(seconds=0.15))).total_seconds()) < 0.05
            finals = db.sentences(core.iso(now0), core.iso(t_word + dt.timedelta(seconds=2)), source=DEVICE)
            assert [r["text"] for r in finals] == ["8"], finals
            assert st().done_to == t_word + dt.timedelta(seconds=1.0)
            tg.cancel_scope.cancel()

    anyio.run(run)


def test_mid_keepalive_and_tail_keepalive_onset_preserves_first_word(tmp_path, monkeypatch):
    """Onset starting inside a 100 ms keepalive piece:
    (b1) mid-keepalive (40 ms silence + 60 ms speech): opens immediately on the 100 ms piece (no drop by length);
    (b2) late-tail (85 ms silence + 15 ms speech, below VAD on the 100 ms piece alone): deferred, then opened on the
         contiguous next piece with the entire 100 ms keepalive (85 ms pre-roll + 15 ms initial onset) intact."""
    monkeypatch.setattr(infer, "StreamVad", EnergyVad)

    # (b1) Mid-keepalive onset (40 ms noise + 60 ms speech inside one 100 ms piece).
    dseg = segmenter.Segmenter()
    s = pipeline_state.PipelineState()
    t0 = dt.datetime(2027, 1, 3, 5, 0, 0)
    ka_mid = np.concatenate([quiet_noise(0.04, seed=1), tone(5, 0.06)])
    assert len(ka_mid) == 1600
    dseg.push(t0, ka_mid)
    s.draft_to = t0
    should_open, next_base, _ = device_pipeline.stream_gate(dseg, s, 0, 0)
    assert should_open, "60 ms onset inside a 100 ms keepalive must open immediately (never dropped by length)"
    assert next_base == 0
    assert np.array_equal(dseg.audio[next_base - dseg.audio_base:], ka_mid)

    # (b2) Late-tail keepalive onset (85 ms noise + 15 ms speech) -> contiguous continuation through full pipeline.
    rig(tmp_path, monkeypatch, hear)
    monkeypatch.setattr(asr, "DRAFT_ENGINE", "qwen-stream")
    monkeypatch.setattr(qwen_stream, "Session", FakeSession)
    monkeypatch.setattr(FakeSession, "ends_first", False)
    monkeypatch.setattr(device_pipeline, "DRAFT_STREAM_VAD_GATE", True)
    monkeypatch.setattr(device_pipeline, "STREAM_IDLE_S", 0.3)
    FakeSession.opened = []
    _patch_fast_sleep(monkeypatch, stream_s=0.02)

    async def broadcast(msg):
        pass

    monkeypatch.setattr(ws, "broadcast", broadcast)

    monkeypatch.setattr(audio, "DEHUM", False)

    now0 = dt.datetime.now().replace(microsecond=0) - dt.timedelta(seconds=35)
    t_prev_ka = now0
    t_onset_ka = now0 + dt.timedelta(seconds=30)
    t_cont = t_onset_ka + dt.timedelta(seconds=0.1)  # contiguous (0 ms gap)

    # Split one continuous tone so its very first 15 ms sits at the tail of the 100 ms keepalive.
    full_word = tone(9, 0.5)
    tail_samples = round(0.015 * SR)  # 240 samples = 15 ms
    ka_tail = np.concatenate([quiet_noise(0.085, seed=3), full_word[:tail_samples]])
    assert len(ka_tail) == 1600
    cont_pcm = np.concatenate([full_word[tail_samples:], quiet_noise(0.6, seed=4)])

    async def run():
        async with anyio.create_task_group() as tg:
            tg.start_soon(device_pipeline.pipeline, DEVICE)
            await _upload_and_wait_edge(t_prev_ka, quiet_noise(0.1, seed=2))
            assert FakeSession.opened == []

            await _upload_and_wait_edge(t_onset_ka, ka_tail)
            # 15 ms alone is still below VAD smoothed threshold, so stream_loop defers while keeping ka_tail in pre-roll.
            assert FakeSession.opened == []

            await _upload_and_wait_edge(t_cont, cont_pcm)
            db.put_kv(f"end_at:{DEVICE}", core.iso(t_cont + dt.timedelta(seconds=len(cont_pcm) / SR)))
            with anyio.fail_after(15):
                while len(db.drafts("", None, DEVICE)) < 1 or not (
                    st().done_to and st().done_to >= t_cont + dt.timedelta(seconds=len(cont_pcm) / SR - 0.05)
                ):
                    await anyio.sleep(0.05)

            assert len(FakeSession.opened) == 1
            sent_pcm = np.frombuffer(bytes(FakeSession.opened[0].pcm), np.int16)
            expected = np.concatenate([ka_tail, cont_pcm])
            assert np.array_equal(sent_pcm, expected), "entire 100 ms keepalive (85 ms pre-roll + 15 ms onset) must be sent intact"
            drafts = db.drafts("", None, DEVICE)
            assert [r["text"] for r in drafts] == ["9"], drafts
            # First sample of full_word is at +85 ms inside t_onset_ka.
            expected_start = t_onset_ka + dt.timedelta(seconds=0.085)
            assert abs((dt.datetime.fromisoformat(drafts[0]["start"]) - expected_start).total_seconds()) < 0.03
            finals = db.sentences(core.iso(now0), core.iso(t_cont + dt.timedelta(seconds=2)), source=DEVICE)
            assert [r["text"] for r in finals] == ["9"], finals
            tg.cancel_scope.cancel()

    anyio.run(run)


def test_continuous_speech_across_keepalive_interval_and_post_silence(tmp_path, monkeypatch):
    """Continuous speech spanning > 30 s keepalive interval streams without interruption; subsequent 30 s silent
    keepalives open 0 new sessions; draft_to and final_loop done_to stay exact."""
    rig(tmp_path, monkeypatch, hear)
    monkeypatch.setattr(asr, "DRAFT_ENGINE", "qwen-stream")
    monkeypatch.setattr(qwen_stream, "Session", FakeSession)
    monkeypatch.setattr(FakeSession, "ends_first", False)
    monkeypatch.setattr(device_pipeline, "DRAFT_STREAM_VAD_GATE", True)
    monkeypatch.setattr(device_pipeline, "STREAM_IDLE_S", 0.5)
    FakeSession.opened = []
    _patch_fast_sleep(monkeypatch, stream_s=0.02)

    async def broadcast(msg):
        pass

    monkeypatch.setattr(ws, "broadcast", broadcast)

    # 36 s of continuous speech (4 utterances spaced 9 s apart, crossing the 30 s keepalive interval)
    # followed by 2 silent 100 ms keepalives at +66 s and +96 s.
    t0 = dt.datetime.now().replace(microsecond=0) - dt.timedelta(seconds=100)
    speech_blocks = [
        np.concatenate([tone(10 + j, 2.0), quiet_noise(7.0, seed=30 + j)])
        for j in range(4)
    ]
    full_speech = np.concatenate(speech_blocks)  # 36 s total

    async def run():
        async with anyio.create_task_group() as tg:
            tg.start_soon(device_pipeline.pipeline, DEVICE)
            # Feed 36 s as 1 s pieces quickly enough to stay inside one active WS session.
            for k in range(36):
                await anyio.to_thread.run_sync(
                    save, t0 + dt.timedelta(seconds=k), wav(full_speech[k * SR:(k + 1) * SR])
                )
                await anyio.sleep(0.01)

            with anyio.fail_after(15):
                while len(db.drafts("", None, DEVICE)) < 4 or not FakeSession.opened or not FakeSession.opened[0].done:
                    await anyio.sleep(0.05)

            assert len(FakeSession.opened) == 1, "continuous speech across 30 s interval stays in one session"
            assert [r["text"] for r in db.drafts("", None, DEVICE)] == ["10", "11", "12", "13"]
            assert st().draft_to == t0 + dt.timedelta(seconds=36)

            # Now inject 2 post-speech silent 100 ms keepalives 30 s apart: must open 0 new sessions.
            t_ka1 = t0 + dt.timedelta(seconds=66)
            t_ka2 = t0 + dt.timedelta(seconds=96)
            await _upload_and_wait_edge(t_ka1, quiet_noise(0.1, seed=40))
            await _upload_and_wait_edge(t_ka2, quiet_noise(0.1, seed=41))
            assert len(FakeSession.opened) == 1, "post-speech silent keepalives must not open another session"

            db.put_kv(f"end_at:{DEVICE}", core.iso(t_ka2 + dt.timedelta(seconds=0.1)))
            with anyio.fail_after(15):
                while not (st().done_to and st().done_to >= t_ka2 + dt.timedelta(seconds=0.05)):
                    await anyio.sleep(0.05)

            finals = db.sentences(core.iso(t0), core.iso(t_ka2 + dt.timedelta(seconds=1)), source=DEVICE)
            assert [r["text"] for r in finals] == ["10", "11", "12", "13"], finals
            assert st().done_to == t_ka2 + dt.timedelta(seconds=0.1)
            tg.cancel_scope.cancel()

    anyio.run(run)


def test_rollback_switch_restores_immediate_connect(tmp_path, monkeypatch):
    """Setting DRAFT_STREAM_VAD_GATE=0 restores original immediate WebSocket open on isolated 100 ms keepalives."""
    async def never(x, partial=None):
        await anyio.sleep_forever()

    rig(tmp_path, monkeypatch, never)
    monkeypatch.setattr(asr, "DRAFT_ENGINE", "qwen-stream")
    monkeypatch.setattr(qwen_stream, "Session", FakeSession)
    monkeypatch.setattr(FakeSession, "ends_first", False)
    monkeypatch.setattr(device_pipeline, "DRAFT_STREAM_VAD_GATE", False)
    monkeypatch.setattr(device_pipeline, "STREAM_IDLE_S", 0.2)
    FakeSession.opened = []
    _patch_fast_sleep(monkeypatch, stream_s=0.02)

    async def broadcast(msg):
        pass

    monkeypatch.setattr(ws, "broadcast", broadcast)

    t0 = dt.datetime.now().replace(microsecond=0) - dt.timedelta(seconds=5)
    ka = quiet_noise(0.1, db_rms=-69.3, seed=99)

    async def run():
        async with anyio.create_task_group() as tg:
            tg.start_soon(device_pipeline.pipeline, DEVICE)
            await anyio.to_thread.run_sync(save, t0, wav(ka))
            with anyio.fail_after(10):
                while not (FakeSession.opened and FakeSession.opened[0].done):
                    await anyio.sleep(0.02)
            assert len(FakeSession.opened) == 1
            assert len(FakeSession.opened[0].pcm) == len(ka) * 2
            assert st().draft_to == t0 + dt.timedelta(seconds=0.1)
            tg.cancel_scope.cancel()

    anyio.run(run)


def test_pending_utterance_before_base_does_not_retrigger_on_keepalive(monkeypatch):
    """When a prior session already sent speech ending at b <= base while dseg.pending still waits MERGE_GAP_S,
    a subsequent silent 100 ms keepalive must not falsely re-open a session."""
    monkeypatch.setattr(infer, "StreamVad", EnergyVad)
    dseg = segmenter.Segmenter()
    s = pipeline_state.PipelineState()
    t0 = dt.datetime(2027, 1, 3, 6, 0, 0)
    # 1.0 s speech + 0.3 s silence (< MERGE_GAP_S=0.6 s): strict VAD is SILENCE, but dseg.pending is still set.
    first = np.concatenate([tone(4, 1.0), quiet_noise(0.3, seed=5)])
    dseg.push(t0, first)
    assert dseg.silent and dseg.pending is not None and dseg.pending[1] <= len(first)
    # Prior session finished all of `first`.
    s.draft_to = t0 + dt.timedelta(seconds=len(first) / SR)
    base = dseg.sample_at(s.draft_to)
    assert base == len(first)

    # 30 s later, a silent 100 ms keepalive arrives: pending ended before base, so gate must stay closed.
    dseg.push(t0 + dt.timedelta(seconds=31.3), quiet_noise(0.1, seed=6))
    should_open, next_base, silent_to = device_pipeline.stream_gate(dseg, s, base, 0)
    assert not should_open
    assert next_base == base
    assert silent_to == dseg.samples
