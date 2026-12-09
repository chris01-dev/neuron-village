"""What villagers remember (section 8), in SQLite.

  events         one factual line per event: when, where, who was involved, how it went (valence) and how much it
                 mattered (importance). Written in neutral language, by the world (what a tool did) or by the
                 orchestrator (what happened in an interaction): what happened and how it went, never what the
                 villager is like.
  relationships  per other villager: affinity, familiarity, the last meeting and how it went.

Short-term memory is simply the last several events. For a turn, the top few long-term memories are retrieved by
recency, importance and relevance (who is here, where this is). Sleep writes one summary line for the day and prunes
what mattered least.

One database file holds the whole village; it is the save file for memories and relationships.
"""
import math
import sqlite3
import threading

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY, villager TEXT, minute INTEGER, place TEXT, who TEXT, text TEXT,
    valence REAL DEFAULT 0, importance REAL DEFAULT 0.3, kind TEXT DEFAULT 'event');
CREATE INDEX IF NOT EXISTS events_by ON events (villager, minute);
CREATE TABLE IF NOT EXISTS relationships (
    villager TEXT, other TEXT, affinity REAL DEFAULT 0, familiarity REAL DEFAULT 0,
    last_minute INTEGER, last_valence REAL DEFAULT 0, PRIMARY KEY (villager, other));
"""
HALF_LIFE = 12 * 60          # minutes after which a memory's recency has halved
KEEP_UNDER = 0.25            # at sleep, memories less important than this and older than a day are forgotten


class _Rows:
    """What a statement returned, read while the lock was held."""

    def __init__(self, rows, rowcount):
        self.rows, self.rowcount = rows, rowcount

    def fetchall(self):
        return self.rows

    def fetchone(self):
        return self.rows[0] if self.rows else None


class _Locked:
    """One connection for two threads (the simulation writes, the page reads): every statement runs, and its rows
    are fetched, under one lock. Without it a page request in the middle of a write failed with "bad parameter or
    other API misuse"."""

    def __init__(self, db, lock):
        self._db, self._lock = db, lock

    def execute(self, *a):
        with self._lock:
            cur = self._db.execute(*a)
            return _Rows(cur.fetchall() if cur.description else [], cur.rowcount)

    def __getattr__(self, name):
        attr = getattr(self._db, name)
        if not callable(attr):
            return attr

        def call(*a, **kw):
            with self._lock:
                return attr(*a, **kw)
        return call


class Memory:
    def __init__(self, path=":memory:"):
        self.lock = threading.RLock()
        raw = sqlite3.connect(path, check_same_thread=False)
        raw.executescript(SCHEMA)
        self.db = _Locked(raw, self.lock)

    def close(self):
        self.db.commit()
        self.db.close()

    def backup(self, path):
        """A consistent copy of the whole database (the village's save point for memories and relationships)."""
        with self.lock:
            self.db.commit()
            out = sqlite3.connect(path)
            self.db.backup(out)
            out.close()

    def restore(self, path):
        """Back to a copy made by backup()."""
        with self.lock:
            src = sqlite3.connect(path)
            src.backup(self.db._db)
            src.close()
            self.db.commit()

    # ---------- writing ----------
    def add(self, villager, minute, text, place="", who="", valence=0.0, importance=0.3, kind="event"):
        with self.lock:
            self.db.execute("INSERT INTO events (villager, minute, place, who, text, valence, importance, kind) VALUES (?,?,?,?,?,?,?,?)",
                            (villager, int(minute), place, who, text, float(valence), float(importance), kind))
            self.db.commit()

    def meet(self, villager, other, minute, valence, affinity_change=0.0):
        """Updates what `villager` holds toward `other` after an interaction: affinity moves by the given change (kept
        within -1..1), familiarity grows toward 1, the last meeting and how it went are recorded."""
        with self.lock:
            row = self.db.execute("SELECT affinity, familiarity FROM relationships WHERE villager=? AND other=?", (villager, other)).fetchone()
            aff, fam = row if row else (0.0, 0.0)
            aff = max(-1.0, min(1.0, aff + float(affinity_change)))
            fam = fam + (1.0 - fam) * 0.2
            self.db.execute("INSERT OR REPLACE INTO relationships VALUES (?,?,?,?,?,?)", (villager, other, aff, fam, int(minute), float(valence)))
            self.db.commit()
        return aff

    # ---------- reading ----------
    def recent(self, villager, n=8):
        """Short-term memory: the last n events, oldest first."""
        rows = self.db.execute("SELECT minute, text FROM events WHERE villager=? AND kind!='summary' ORDER BY minute DESC, id DESC LIMIT ?",
                               (villager, n)).fetchall()
        return rows[::-1]

    def retrieve(self, villager, minute, here=(), place="", n=4, skip_recent=8):
        """Long-term memory for a turn: the n events scoring highest on recency + importance + relevance (someone
        involved is here now; it happened at this place), not counting the ones short-term memory already shows."""
        rows = self.db.execute("SELECT id, minute, place, who, text, importance FROM events WHERE villager=? ORDER BY minute DESC, id DESC",
                               (villager,)).fetchall()[skip_recent:]
        here = {h.lower() for h in here}
        scored = []
        for _id, m, pl, who, text, imp in rows:
            recency = math.pow(0.5, max(0, minute - m) / HALF_LIFE)
            relevance = (1.0 if here & {w.strip().lower() for w in who.split(",") if w.strip()} else 0.0) + (0.4 if pl and pl == place else 0.0)
            scored.append((recency + imp + relevance, m, text))
        scored.sort(reverse=True)
        return [(m, text) for _, m, text in sorted(scored[:n], key=lambda x: x[1])]

    def relationship(self, villager, other):
        row = self.db.execute("SELECT affinity, familiarity, last_minute, last_valence FROM relationships WHERE villager=? AND other=?",
                              (villager, other)).fetchone()
        return dict(zip(("affinity", "familiarity", "last_minute", "last_valence"), row)) if row else None

    def shared(self, villager, other, n=4):
        """The last things `villager` remembers that involved `other`, oldest first."""
        rows = self.db.execute("SELECT minute, text FROM events WHERE villager=? AND who=? AND kind!='summary' ORDER BY minute DESC, id DESC LIMIT ?",
                               (villager, other, n)).fetchall()
        return rows[::-1]

    def relationships(self, villager):
        rows = self.db.execute("SELECT other, affinity, familiarity, last_minute, last_valence FROM relationships WHERE villager=?", (villager,)).fetchall()
        return {o: {"affinity": a, "familiarity": f, "last_minute": m, "last_valence": v} for o, a, f, m, v in rows}

    def of_day(self, villager, day):
        return self.db.execute("SELECT minute, text, valence FROM events WHERE villager=? AND minute>=? AND minute<? AND kind!='summary' ORDER BY minute",
                               (villager, (day - 1) * 1440, day * 1440)).fetchall()

    def count(self, villager):
        return self.db.execute("SELECT COUNT(*) FROM events WHERE villager=?", (villager,)).fetchone()[0]

    # ---------- sleep ----------
    def sleep(self, villager, minute, summary=None):
        """Night-time housekeeping: the day's summary line is stored and unimportant memories older than a day are
        forgotten. Returns how many were pruned."""
        if summary:
            self.add(villager, minute, summary, importance=0.7, kind="summary")
        with self.lock:
            cur = self.db.execute("DELETE FROM events WHERE villager=? AND kind='event' AND importance<? AND minute<?",
                                  (villager, KEEP_UNDER, minute - 1440))
            self.db.commit()
        return cur.rowcount

    def forget(self, villager):
        """A retired villager's memories leave the live tables (the archive keeps a copy; see genetics)."""
        with self.lock:
            rows = self.db.execute("SELECT minute, place, who, text, valence, importance, kind FROM events WHERE villager=? ORDER BY minute", (villager,)).fetchall()
            self.db.execute("DELETE FROM events WHERE villager=?", (villager,))
            self.db.execute("DELETE FROM relationships WHERE villager=?", (villager,))
            self.db.commit()
        return rows
