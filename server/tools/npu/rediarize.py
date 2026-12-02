"""Re-label the speakers of finished conversations from their audio, without re-running speech-to-text.

Why it exists: a rename in the app merges voices for good (routes_speakers.apply_rename deletes the source cluster's
voice row), so when a name has been learnt from a mixed group, the sentences it took cannot be split back from the
database alone. The audio is still there (recordings/chunks/<device>/<date>/<HH>.ogg, indexed by `pieces`), and so are
the sentences (text and times): this re-embeds each sentence on the voiceprint service, clusters them again with the
same diarist, and rewrites `sentences.speaker`, `conversations.participants` and the conversation's `voices` rows.

    python3 rediarize.py --dry-run --only-named        # what would change, nothing written
    python3 rediarize.py --write --only-named          # rewrite those conversations
    python3 rediarize.py --write --convs c2026...      # one conversation

Labels come from the owner bank only (no named people): a fresh 我 / S1 / S2, which a clean enrolment then names. A
sentence whose audio is missing (a gap between pieces) keeps its label and is counted as skipped.

Run it in the app's image (numpy, scipy, sklearn) with the data volume mounted:
    docker run --rm --network host -v /vol1/alldayrec/app/data:/data -v "$PWD":/w aldayrec:local-npu2 \
        python /w/rediarize.py --dry-run --only-named
"""
import argparse
import json
import os
import sqlite3
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from datetime import datetime, timedelta, timezone

import numpy as np

sys.path.insert(0, os.environ.get("APP_DIR", "/app/server"))
from alldayrec.diarist import Diarist  # noqa: E402

URL = os.environ.get("NPU_EMBED_URL", "http://192.168.124.9:8799/embed")
SR = 16000
TZ = timezone(timedelta(hours=8))
MIN_AGE_S = 600  # a conversation still being recorded is left alone


def ms(iso: str) -> int:
    return int(datetime.fromisoformat(iso).replace(tzinfo=TZ).timestamp() * 1000)


def unit(v):
    v = np.asarray(v, np.float64)
    return v / (np.linalg.norm(v) or 1)


def embed(pcm: bytes):
    """int16 PCM -> unit voiceprint, or None (the service is down: the sentence keeps its label)."""
    for attempt in range(3):
        try:
            req = urllib.request.Request(URL, data=pcm, method="POST",
                                         headers={"Content-Type": "application/octet-stream"})
            with urllib.request.urlopen(req, timeout=60) as r:
                body = r.read()
            if not body:  # too little speech for a frame
                return None
            return unit(np.frombuffer(body, "<f4"))
        except Exception as e:
            if attempt == 2:
                print(f"  voiceprint failed: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                return None
            time.sleep(0.5)


class Audio:
    """The hour files a conversation touches, decoded once, and a sentence's samples out of them."""

    def __init__(self, con, device: str, lo: int, hi: int, tmp: str, root: str):
        self.rows = [dict(zip(("start_ms", "seconds", "path"), r)) for r in con.execute(
            "select start_ms, seconds, path from pieces where device=? and start_ms < ? and start_ms + seconds*1000 > ?"
            " order by start_ms", (device, hi, lo))]
        self.raw, base = {}, 0
        for p in self.rows:
            if p["path"] not in self.raw:
                out = os.path.join(tmp, os.path.basename(p["path"]))
                if not os.path.exists(out) or os.path.getsize(out) == 0:
                    os.makedirs(tmp, exist_ok=True)
                    subprocess.run(["ffmpeg", "-v", "quiet", "-y", "-i", os.path.join(root, p["path"]),
                                    "-f", "s16le", "-ac", "1", "-ar", "16000", out], check=True)
                self.raw[p["path"]] = np.memmap(out, dtype=np.int16, mode="r")
            p["cum"] = base
            base += int(p["seconds"] * SR)

    def slice(self, a: int, b: int):
        starts = [p["start_ms"] for p in self.rows]
        k = int(np.searchsorted(starts, a, side="right")) - 1
        if k < 0:
            return None
        p = self.rows[k]
        if b - 1 >= p["start_ms"] + p["seconds"] * 1000:
            return None  # crosses into a gap or the next piece
        arr = self.raw[p["path"]]
        i = p["cum"] + int((a - p["start_ms"]) / 1000 * SR)
        j = p["cum"] + int((b - p["start_ms"]) / 1000 * SR)
        if j > len(arr) or j - i < SR // 10:
            return None
        return np.ascontiguousarray(arr[i:j], dtype=np.int16).tobytes()


def repair(con, conv: dict, owner: dict, write: bool, tmp: str, root: str) -> dict:
    rows = [dict(zip(("rowid", "start", "end", "speaker"), r)) for r in con.execute(
        "select rowid, start, end, speaker from sentences where start >= ? and start < ? order by start",
        (conv["start"], conv["end"]))]
    if not rows:
        return {"conv": conv["id"], "rows": 0, "skipped": 0, "changed": 0, "before": Counter(), "after": Counter()}
    audio = Audio(con, conv["device"], ms(conv["start"]), ms(conv["end"]), tmp, root)
    dia = Diarist(owner)
    out, skipped, emb = [], 0, {}
    for r in rows:
        a, b = ms(r["start"]), ms(r["end"])
        pcm = audio.slice(a, min(b, a + 15000))  # as transcript.voices: the first 15 s
        v = embed(pcm) if pcm else None
        if v is None:
            skipped += 1
            out.append((r["rowid"], r["speaker"], None, None))
            continue
        label, conf = dia.add(v, (b - a) / 1000)
        out.append((r["rowid"], r["speaker"], label, conf))
        emb.setdefault(label, []).append(v)
    changed = [(rowid, old, new) for rowid, old, new, _ in out if new is not None and new != old]
    res = {"conv": conv["id"], "rows": len(rows), "skipped": skipped, "changed": len(changed),
           "before": Counter(r["speaker"] for r in rows),
           "after": Counter(n for _, _, n, _ in out if n)}
    if write and changed:
        dur = {}
        for r in rows:
            dur[r["rowid"]] = (ms(r["end"]) - ms(r["start"])) / 1000
        labels = list(dict.fromkeys(n for _, _, n, _ in out if n))
        with con:
            con.executemany("update sentences set speaker = ?, speaker_confidence = ? where rowid = ?",
                            [(n, round(float(c), 3), rowid) for rowid, _, n, c in out if n])
            con.execute("update conversations set participants = ? where id = ?",
                        (json.dumps(labels, ensure_ascii=False), conv["id"]))
            # the conversation's voice rows are what it is grouped by now: delete and rebuild from this clustering
            con.execute("delete from voices where conv = ?", (conv["id"],))
            for label in labels:
                vs = emb.get(label) or []
                if not vs:
                    continue
                n = sum(1 for _, _, x, _ in out if x == label)
                seconds = sum(dur[rowid] for rowid, _, x, _ in out if x == label)
                mean = np.mean(vs, axis=0)
                con.execute("insert or replace into voices (conv, label, device, n, speech_s, k, e) values (?,?,?,?,?,?,?)",
                            (conv["id"], label, conv["device"], n, round(seconds, 1), 1,
                             np.asarray(mean, np.float32).tobytes()))
    return res


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--db", default=os.environ.get("APP_DB", "/data/main/live.db"))
    p.add_argument("--owner", default=os.environ.get("APP_OWNER", "/data/main/owner-redimnet2.npz"))
    p.add_argument("--recordings", default="/data/main/recordings")
    p.add_argument("--convs", default="", help="comma separated conversation ids; default: those with a name")
    p.add_argument("--only-named", action="store_true",
                   help="only conversations with a label that is not S<n>/S?/我 (a name may have been merged in)")
    p.add_argument("--labels", default="", help="only conversations having one of these labels (comma separated)")
    p.add_argument("--write", action="store_true", help="write the labels (default: report only)")
    p.add_argument("--dry-run", action="store_true", help="report only (the default; with --write, wins)")
    p.add_argument("--limit", type=int, default=0, help="stop after N conversations (0: all)")
    p.add_argument("--tmp", default="/tmp/rediarize")
    a = p.parse_args()
    owner = {k: np.asarray(v, np.float64).reshape(-1) for k, v in np.load(a.owner).items()}
    con = sqlite3.connect(a.db, timeout=60)
    con.row_factory = sqlite3.Row
    convs = [dict(r) for r in con.execute("select id, device, start, end from conversations order by start")]
    if a.convs:
        want = set(a.convs.split(","))
        convs = [c for c in convs if c["id"] in want]
    elif a.labels:
        want = [x.strip() for x in a.labels.split(",") if x.strip()]
        dirty = {r[0] for r in con.execute(
            f"select distinct conv from voices where label in ({','.join('?' * len(want))})", want)}
        convs = [c for c in convs if c["id"] in dirty]
    elif a.only_named:
        dirty = {r[0] for r in con.execute("select distinct conv from voices where label not like 'S%' and label != '我'")}
        convs = [c for c in convs if c["id"] in dirty]
    cutoff = (datetime.now(TZ) - timedelta(seconds=MIN_AGE_S)).isoformat()
    convs = [c for c in convs if c["end"] < cutoff]
    if a.limit:
        convs = convs[:a.limit]
    if not convs:
        print("nothing to do")
        return 0
    write = a.write and not a.dry_run
    print(f"{len(convs)} conversations, {'WRITING' if write else 'dry run'}", flush=True)
    tot = Counter()
    for i, c in enumerate(convs, 1):
        t = time.time()
        res = repair(con, c, owner, write, a.tmp, a.recordings)
        tot["rows"] += res["rows"]
        tot["changed"] += res["changed"]
        tot["skipped"] += res["skipped"]
        if res["rows"]:
            print(f"[{i}/{len(convs)}] {c['id']} {c['start'][:16]} rows={res['rows']} changed={res['changed']} "
                  f"skipped={res['skipped']} {time.time()-t:.0f}s  {dict(res['before'])} -> {dict(res['after'])}",
                  flush=True)
    print(f"total rows={tot['rows']} changed={tot['changed']} skipped={tot['skipped']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
