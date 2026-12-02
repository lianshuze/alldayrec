"""What OWNER_MIN is on the current voiceprint model's scale: every cluster's mean voiceprint against the owner bank,
per label, and how many of the owner's clusters a threshold would miss against how many strangers it would take in.

    python3 sweep_owner_min.py [--db live.db] [--bank owner-redimnet2.npz] [--since 2026-11-29T03:00]

Read-only. Run it on the host that has the database (the container's /data), with the venv of the voiceprint service
or any python with numpy. Rows written before the owner bank was enrolled are counted apart: they were compared with
another bank, so their labels say what that bank decided, not what this one would.
"""
import argparse
import sqlite3
import sys

import numpy as np


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--db", default="/vol1/alldayrec/app/data/main/live.db")
    p.add_argument("--bank", default="/vol1/alldayrec/app/data/main/owner-redimnet2.npz")
    p.add_argument("--since", default="", help="only conversations starting at or after this time (the bank's age)")
    p.add_argument("--thresholds", default="0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70")
    a = p.parse_args()

    bank = np.load(a.bank)
    owner = np.concatenate([bank[k].reshape(-1) for k in bank.files]).astype(np.float64)
    owner /= np.linalg.norm(owner)
    con = sqlite3.connect(f"file:{a.db}?mode=ro", uri=True)
    sql = ("select v.label, v.e, c.start from voices v join conversations c on c.id = v.conv "
           "where v.e is not null and length(v.e) = ?")
    args = (owner.size * 4,)
    if a.since:
        sql += " and c.start >= ?"
        args += (a.since,)
    rows = list(con.execute(sql, args))
    if not rows:
        print(f"no voiceprints in {a.db} for a {owner.size}-dim bank", file=sys.stderr)
        return 1

    by: dict[str, list[float]] = {}
    for label, blob, _ in rows:
        v = np.array(np.frombuffer(blob, np.float32), np.float64)
        v /= np.linalg.norm(v) or 1
        by.setdefault(label, []).append(float(v @ owner))
    print(f"{len(rows)} cluster voiceprints, {owner.size} dims, bank {a.bank}"
          + (f", conversations since {a.since}" if a.since else ""))
    print(f"{'label':10s} {'n':>4s} {'min':>6s} {'med':>6s} {'max':>6s}")
    for k in sorted(by, key=lambda k: -len(by[k])):
        v = np.array(by[k])
        print(f"{k:10s} {len(v):4d} {v.min():6.3f} {np.median(v):6.3f} {v.max():6.3f}")

    mine = np.array(by.get("我", []))
    others = np.array([x for k, v in by.items() if k != "我" for x in v])
    if not len(mine) or not len(others):
        print("need both 我 and others to sweep a threshold", file=sys.stderr)
        return 0
    print(f"\n{'threshold':>9s} {'miss 我 (below)':>16s} {'strangers (above)':>19s}")
    for t in (float(x) for x in a.thresholds.split(",")):
        print(f"{t:9.2f} {int((mine < t).sum()):10d}/{len(mine):<5d} {int((others >= t).sum()):12d}/{len(others):<6d}")
    print("\nmiss: 我's cluster compared as somebody else; strangers: another person's cluster taken for 我. "
          "Few 我 clusters mean the sweep barely constrains anything: let it run longer before moving the number.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
