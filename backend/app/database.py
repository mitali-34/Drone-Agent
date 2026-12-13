"""SQLite storage: the frame-by-frame index and everything the agent remembers.

Tables are rebuilt by seed.py, EXCEPT the caches (perception_cache, embed_cache,
llm_cache) and operator_feedback, which survive re-seeding so paid OpenAI results
and operator corrections are never thrown away.
"""
import hashlib
import json
import re
import sqlite3
from pathlib import Path

import numpy as np

from . import config

PIPELINE_TABLES = """
DROP TABLE IF EXISTS videos; DROP TABLE IF EXISTS frames; DROP TABLE IF EXISTS telemetry;
DROP TABLE IF EXISTS detections; DROP TABLE IF EXISTS entities; DROP TABLE IF EXISTS events;
DROP TABLE IF EXISTS alerts; DROP TABLE IF EXISTS summaries; DROP TABLE IF EXISTS frames_fts;
DROP TABLE IF EXISTS embeddings; DROP TABLE IF EXISTS kv;

CREATE TABLE videos (video_id TEXT PRIMARY KEY, scenario_id TEXT, title TEXT, start TEXT, end TEXT,
                     n_frames INT, ops_day TEXT);
CREATE TABLE frames (frame_id TEXT PRIMARY KEY, video_id TEXT, ts TEXT, ops_day TEXT, source TEXT,
                     raw_text TEXT, image_path TEXT, caption TEXT, objects_json TEXT, location_hint TEXT,
                     zone TEXT, zone_method TEXT, is_keyframe INT, gate_reasons TEXT, inherited_from TEXT,
                     backend TEXT, drone_x REAL, drone_y REAL, footprint_x REAL, footprint_y REAL,
                     battery REAL, alt REAL, gps_ok INT, truth_json TEXT);
CREATE INDEX idx_frames_ts ON frames(ts);
CREATE TABLE telemetry (video_id TEXT, ts TEXT, lat REAL, lon REAL, x REAL, y REAL, alt REAL,
                        gimbal_pitch REAL, gimbal_yaw REAL, battery REAL, gps_ok INT);
CREATE TABLE detections (id INTEGER PRIMARY KEY, frame_id TEXT, video_id TEXT, ts TEXT, ops_day TEXT,
                         hour INT, type TEXT, category TEXT, colour TEXT, make TEXT, count INT,
                         activity TEXT, confidence REAL, zone TEXT, entity_id TEXT);
CREATE INDEX idx_det ON detections(category, zone, hour);
CREATE TABLE entities (entity_id TEXT, ops_day TEXT, type TEXT, category TEXT, label TEXT, colour TEXT,
                       make TEXT, first_seen TEXT, last_seen TEXT, visits INT, visits_json TEXT,
                       dwell_s REAL, zones_json TEXT, possible_same_json TEXT, rarity REAL,
                       prior_days_seen INT, n_frames INT, frame_ids_json TEXT);
CREATE TABLE events (id INTEGER PRIMARY KEY, ts TEXT, video_id TEXT, frame_id TEXT, entity_id TEXT,
                     event_type TEXT, zone TEXT, message TEXT);
CREATE TABLE alerts (alert_id TEXT PRIMARY KEY, ts TEXT, video_id TEXT, scenario_id TEXT, rule_id TEXT,
                     severity TEXT, entity_id TEXT, zone TEXT, message TEXT, recommended_action TEXT,
                     trace_json TEXT, operator_status TEXT DEFAULT 'OPEN');
CREATE TABLE summaries (level TEXT, key TEXT, start TEXT, end TEXT, text TEXT, backend TEXT);
CREATE VIRTUAL TABLE frames_fts USING fts5(frame_id UNINDEXED, caption, raw_text);
CREATE TABLE embeddings (frame_id TEXT, backend TEXT, vector BLOB);
CREATE TABLE kv (key TEXT PRIMARY KEY, value TEXT);
"""

CACHE_TABLES = """
CREATE TABLE IF NOT EXISTS perception_cache (hash TEXT PRIMARY KEY, json TEXT, model TEXT,
        prompt_version TEXT, tokens_in INT, tokens_out INT, latency_ms REAL);
CREATE TABLE IF NOT EXISTS embed_cache (hash TEXT PRIMARY KEY, model TEXT, vector BLOB, tokens INT);
CREATE TABLE IF NOT EXISTS llm_cache (hash TEXT PRIMARY KEY, kind TEXT, model TEXT, input TEXT, output TEXT,
        tokens_in INT, tokens_out INT, latency_ms REAL);
CREATE TABLE IF NOT EXISTS operator_feedback (alert_id TEXT PRIMARY KEY, rule_id TEXT, signature TEXT,
        zone TEXT, status TEXT, ts TEXT);
"""


def connect(path: Path | str | None = None) -> sqlite3.Connection:
    conn = sqlite3.connect(str(path or config.DB_PATH), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(CACHE_TABLES)
    return conn


def reset_pipeline_tables(conn):
    conn.executescript(PIPELINE_TABLES)


def kv_set(conn, key, value):
    conn.execute("INSERT OR REPLACE INTO kv VALUES (?, ?)", (key, json.dumps(value, default=str)))


def kv_get(conn, key, default=None):
    row = conn.execute("SELECT value FROM kv WHERE key = ?", (key,)).fetchone()
    return json.loads(row[0]) if row else default


class DbDict:
    """Lets a table behave like a dict, so Perceiver can use the DB as its cache."""

    def __init__(self, conn, table, key_col, cols):
        self.conn, self.table, self.key_col, self.cols = conn, table, key_col, cols

    def get(self, key):
        row = self.conn.execute(f"SELECT * FROM {self.table} WHERE {self.key_col} = ?", (key,)).fetchone()
        return dict(row) if row else None

    def __setitem__(self, key, value: dict):
        cols = [self.key_col] + self.cols
        vals = [key] + [value.get(c) for c in self.cols]
        self.conn.execute(f"INSERT OR REPLACE INTO {self.table} ({','.join(cols)}) "
                          f"VALUES ({','.join('?' * len(cols))})", vals)
        self.conn.commit()


def perception_cache(conn):
    return DbDict(conn, "perception_cache", "hash",
                  ["json", "model", "prompt_version", "tokens_in", "tokens_out", "latency_ms"])


# ------------------------------------------------------------------ writing a run
def store_run(conn, result, videos, scenario_of_video, baseline=None, ops_day=None):
    from .gate_and_zone import to_local
    for v in videos:
        end = max([f.ts for f in v.frames] + [t.ts for t in v.telemetry], default=v.start)
        conn.execute("INSERT OR REPLACE INTO videos VALUES (?,?,?,?,?,?,?)",
                     (v.video_id, v.scenario_id, v.title, v.start.isoformat(), end.isoformat(),
                      len(v.frames), ops_day))
        for t in v.telemetry:
            x, y = to_local(t.lat, t.lon) if t.lat is not None else (None, None)
            conn.execute("INSERT INTO telemetry VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                         (v.video_id, t.ts.isoformat(), t.lat, t.lon, x, y, t.alt, t.gimbal_pitch,
                          t.gimbal_yaw, t.battery, int(t.gps_ok)))
    for f in result.frames:
        cols = list(f.keys())
        conn.execute(f"INSERT OR REPLACE INTO frames ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                     [f[c] for c in cols])
        conn.execute("INSERT INTO frames_fts VALUES (?,?,?)", (f["frame_id"], f["caption"], f["raw_text"] or ""))
    for d in result.detections:
        cols = list(d.keys())
        conn.execute(f"INSERT INTO detections ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                     [d[c] for c in cols])
    for e in result.events:
        conn.execute("INSERT INTO events (ts, video_id, frame_id, entity_id, event_type, zone, message) "
                     "VALUES (?,?,?,?,?,?,?)", (e["ts"], e["video_id"], e["frame_id"], e["entity_id"],
                                                e["event_type"], e["zone"], e["message"]))
    if ops_day:                                    # entities + alerts only for the day we show
        for e in result.tracker.entities.values():
            first_zone = e.visits[0].zones[0] if e.visits and e.visits[0].zones else e.zone
            rarity = baseline.rarity(e.category, first_zone, e.first_seen.hour) if baseline else None
            days_seen = baseline.days_seen(e.category, first_zone, e.first_seen.hour) if baseline and first_zone else None
            visits = [{"start": v.start.isoformat(), "end": v.end.isoformat(),
                       "zones": [z for z in v.zones if z]} for v in e.visits]
            conn.execute("INSERT INTO entities VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (e.entity_id, ops_day, e.type, e.category, e.label, e.colour, e.make,
                          e.first_seen.isoformat(), e.last_seen.isoformat(), len(e.visits), json.dumps(visits),
                          sum((v.end - v.start).total_seconds() for v in e.visits),
                          json.dumps(sorted({z for v in e.visits for z in v.zones if z})),
                          json.dumps(e.possible_same), rarity, days_seen, len(e.frame_ids),
                          json.dumps(e.frame_ids)))
        for a in result.alerts:
            conn.execute("INSERT INTO alerts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                         (a.alert_id, a.ts.isoformat(), a.video_id, scenario_of_video.get(a.video_id),
                          a.rule_id, a.severity, a.entity_id, a.zone, a.message, a.recommended_action,
                          json.dumps(a.trace, default=str), a.operator_status))
    conn.commit()


# ------------------------------------------------------------------ embeddings
TOKEN_RE = re.compile(r"[a-z0-9]+")
SYNONYMS = {"truck": "vehicle", "pickup": "vehicle", "car": "vehicle", "van": "vehicle", "sedan": "vehicle",
            "f150": "vehicle", "person": "person", "people": "person", "man": "person", "woman": "person",
            "intruder": "person", "driver": "person", "guy": "person", "dog": "animal", "cat": "animal",
            "gate": "main_gate", "entrance": "main_gate"}


def local_embedding(text: str, dim: int = 256) -> np.ndarray:
    """Offline fallback embedding: hashed bag of words + synonyms + bigrams.
    Much weaker than a real embedding model, but deterministic and free."""
    v = np.zeros(dim, np.float32)
    toks = TOKEN_RE.findall((text or "").lower())
    feats = toks + [SYNONYMS[t] for t in toks if t in SYNONYMS] + [a + "_" + b for a, b in zip(toks, toks[1:])]
    for f in feats:
        h = int(hashlib.md5(f.encode()).hexdigest(), 16)
        v[h % dim] += 1.0 if (h >> 8) % 2 else -1.0
    n = np.linalg.norm(v)
    return v / n if n else v


def cosine_top_k(conn, query_vec: np.ndarray, backend: str, k: int = 8):
    rows = conn.execute("SELECT frame_id, vector FROM embeddings WHERE backend = ?", (backend,)).fetchall()
    if not rows:
        return []
    ids = [r[0] for r in rows]
    mat = np.stack([np.frombuffer(r[1], np.float32) for r in rows])
    sims = mat @ query_vec / (np.linalg.norm(mat, axis=1) * (np.linalg.norm(query_vec) or 1) + 1e-9)
    order = np.argsort(-sims)[:k]
    return [(ids[i], float(sims[i])) for i in order]


# ------------------------------------------------------------------ queries
def fts_query(text: str) -> str:
    toks = TOKEN_RE.findall(text.lower())
    stop = {"the", "a", "an", "of", "at", "in", "on", "show", "me", "all", "any", "was", "were", "is", "what",
            "when", "did", "there", "events", "event", "frames", "find"}
    toks = [t for t in toks if t not in stop]
    return " OR ".join(f'"{t}"*' for t in toks) if toks else ""


def query_frames(conn, start=None, end=None, obj=None, zone=None, text=None, video=None, keyframes_only=False,
                 ops_day=None, limit=200):
    q = "SELECT f.* FROM frames f WHERE 1=1"
    args = []
    if ops_day:
        q += " AND f.ops_day = ?"; args.append(ops_day)
    if start:
        q += " AND f.ts >= ?"; args.append(start)
    if end:
        q += " AND f.ts <= ?"; args.append(end)
    if zone:
        q += " AND f.zone = ?"; args.append(zone)
    if video:
        q += " AND f.video_id = ?"; args.append(video)
    if keyframes_only:
        q += " AND f.is_keyframe = 1"
    if obj:
        q += (" AND f.frame_id IN (SELECT frame_id FROM detections WHERE type = ? OR category = ? "
              "OR colour = ? OR lower(make) = lower(?))")
        args += [obj, obj, obj, obj]
    if text:
        fq = fts_query(text)
        if fq:
            q += " AND f.frame_id IN (SELECT frame_id FROM frames_fts WHERE frames_fts MATCH ?)"
            args.append(fq)
    q += " ORDER BY f.ts LIMIT ?"
    args.append(limit)
    return [dict(r) for r in conn.execute(q, args).fetchall()]
