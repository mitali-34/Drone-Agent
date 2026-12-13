"""Summaries (window -> hour -> video -> day) and the analyst Q&A agent.

Both have two paths:
  - LLM path (OpenAI): used live if a key is set, and cached in llm_cache so the
    deployed demo can show precomputed LLM answers without a key.
  - Deterministic path: templates + SQL. Always available, never guesses.
Every answer cites frame IDs and times, and says "not found" when the index is empty.
"""
import hashlib
import json
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta

import numpy as np

from . import config
from .config import zone_label
from .database import cosine_top_k, fts_query, local_embedding
from .perception import openai_post

OPS_DAY = "2026-12-12"
PRESET_QUESTIONS = [
    "What objects were in the video?",
    "When did the blue Ford F150 come in?",
    "Show all truck events",
    "Were there any people at the main gate after midnight?",
    "What happened at the warehouse around 1:30?",
    "Which alerts are critical and what should I do?",
    "Summarize the day in one sentence.",
    "Was anyone seen at the north fence?",
]


# ===================================================================== LLM helpers
def _hash(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest()


def llm_cached(conn, kind: str, key_input: str):
    row = conn.execute("SELECT output FROM llm_cache WHERE hash = ?",
                       (_hash(kind, config.CHAT_MODEL, key_input),)).fetchone()
    return row[0] if row else None


def llm_store(conn, kind, key_input, output, usage, latency_ms):
    conn.execute("INSERT OR REPLACE INTO llm_cache VALUES (?,?,?,?,?,?,?,?)",
                 (_hash(kind, config.CHAT_MODEL, key_input), kind, config.CHAT_MODEL, key_input[:4000], output,
                  usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), latency_ms))
    conn.commit()


def chat(messages, tools=None) -> tuple[dict, dict, float]:
    payload = {"model": config.CHAT_MODEL, "temperature": 0, "messages": messages}
    if tools:
        payload["tools"] = tools
    t0 = time.perf_counter()
    resp = openai_post("/chat/completions", payload)
    return resp["choices"][0]["message"], resp.get("usage", {}), (time.perf_counter() - t0) * 1000


#  time helpers
def hhmm(ts: str) -> str:
    return ts[11:16]


def cite(frame_id: str, ts: str) -> str:
    return f"[{frame_id} {hhmm(ts)}]"


def to_ops_dt(h: int, m: int = 0) -> datetime:
    """Clock time -> datetime inside the ops day (06:00 -> 06:00 next morning)."""
    base = datetime.fromisoformat(OPS_DAY)
    dt = base.replace(hour=h % 24, minute=m)
    return dt + timedelta(days=1) if h < 6 else dt


#  summaries
def build_summaries(conn, use_llm: bool):
    """window (5 min) -> hour -> video -> day. Deterministic text always; LLM text when cached/available."""
    conn.execute("DELETE FROM summaries")
    frames = [dict(r) for r in conn.execute(
        "SELECT * FROM frames WHERE ops_day = ? ORDER BY ts", (OPS_DAY,))]
    alerts = [dict(r) for r in conn.execute("SELECT * FROM alerts ORDER BY ts")]
    by_window = defaultdict(list)
    for f in frames:
        t = datetime.fromisoformat(f["ts"])
        w = t.replace(minute=t.minute - t.minute % 5, second=0)
        by_window[(f["video_id"], w)].append(f)
    windows = []
    for (vid, w), fs in sorted(by_window.items(), key=lambda x: x[0][1]):
        end = w + timedelta(minutes=5)
        caps = list(dict.fromkeys(f["caption"] for f in fs if f["caption"]))[:3]
        zones = sorted({zone_label(f["zone"]) for f in fs if f["zone"]})
        al = [a for a in alerts if a["video_id"] == vid and w.isoformat() <= a["ts"] < end.isoformat()]
        text = f"{w:%H:%M}-{end:%H:%M} ({', '.join(zones) or 'unknown zone'}): " + " ".join(
            c.rstrip(".") + "." for c in caps)
        if al:
            text += " Alerts: " + "; ".join(a["message"] for a in al) + "."
        windows.append((vid, w, end, text, fs))
        conn.execute("INSERT INTO summaries VALUES ('window', ?, ?, ?, ?, 'template')",
                     (f"{vid}@{w:%H:%M}", w.isoformat(), end.isoformat(), text))
    # hour level
    by_hour = defaultdict(list)
    for vid, w, end, text, fs in windows:
        by_hour[w.replace(minute=0)].append((text, fs))
    for h, items in sorted(by_hour.items()):
        fs = [f for _, f_list in items for f in f_list]
        det = conn.execute(f"SELECT entity_id FROM detections WHERE frame_id IN ({','.join('?' * len(fs))})",
                           [f["frame_id"] for f in fs]).fetchall()
        ents = {r[0] for r in det}
        labels = [r[0] for r in conn.execute(
            f"SELECT label FROM entities WHERE entity_id IN ({','.join('?' * len(ents))})", list(ents))] if ents else []
        al = [a for a in alerts if h.isoformat() <= a["ts"] < (h + timedelta(hours=1)).isoformat()]
        text = (f"{h:%H}:00-{(h + timedelta(hours=1)):%H}:00: {len(fs)} frames; seen: "
                f"{', '.join(labels) or 'nothing'}; {len(al)} alert(s)"
                + (": " + "; ".join(a["message"] for a in al) if al else "") + ".")
        conn.execute("INSERT INTO summaries VALUES ('hour', ?, ?, ?, ?, 'template')",
                     (f"{h:%H}", h.isoformat(), (h + timedelta(hours=1)).isoformat(), text))
    # video level + day level
    for v in conn.execute("SELECT * FROM videos WHERE ops_day = ? ORDER BY start", (OPS_DAY,)).fetchall():
        conn.execute("INSERT INTO summaries VALUES ('video', ?, ?, ?, ?, 'template')",
                     (v["video_id"], v["start"], v["end"], video_sentence(conn, v["video_id"])))
    day_text = day_sentence(conn)
    conn.execute("INSERT INTO summaries VALUES ('day', ?, ?, ?, ?, 'template')",
                 (OPS_DAY, f"{OPS_DAY}T06:00:00", "2026-12-13T06:00:00", day_text))
    # LLM version of the day + clip sentences (cached so the demo works without a key)
    hour_texts = "\n".join(r[0] for r in conn.execute("SELECT text FROM summaries WHERE level='hour' ORDER BY start"))
    clip_windows = "\n".join(text for vid, _w, _e, text, _fs in windows if vid == "V10")
    for key, kind, src in (("day", "summary_day", hour_texts), ("V10", "summary_clip", clip_windows)):
        text = llm_cached(conn, kind, src)
        if text is None and use_llm and config.openai_key() and src:
            msg, usage, ms = chat([
                {"role": "system", "content": "You summarise drone security logs. Write ONE sentence, under 40 "
                 "words, factual, mention the most important security events first. Use only the facts given."},
                {"role": "user", "content": src}])
            text = msg["content"].strip()
            llm_store(conn, kind, src, text, usage, ms)
        if text:
            level = "day_llm" if key == "day" else "video_llm"
            conn.execute("INSERT INTO summaries VALUES (?, ?, '', '', ?, 'openai')", (level, key, text))
    conn.commit()


PHRASES = {"standing": "stood there", "walking": "walked past", "carrying": "carried something",
           "forcing": "forced a door", "sniffing": "sniffed around", "parked": "was parked", "arriving": "arrived",
           "driving": "drove through", "climbing": "climbed", "stopped": "stopped", "entering": "came in",
           "leaving": "left", "loitering": "loitered", "lurking": "lurked", "heading": "drove in"}


def _activity_story(acts: list[str]) -> str:
    seq = [a for i, a in enumerate(acts) if a != "unknown" and (i == 0 or a != acts[i - 1])]
    if "driving" in seq and "parked" in seq[seq.index("driving"):]:
        return "drove in and parked"
    if "walking" in seq:
        return "walked past"
    return PHRASES.get(seq[0], f"was {seq[0]}") if seq else "was seen"


def _a(label: str) -> str:
    low = label[0].lower() + label[1:]
    if low[0].isdigit():
        return low
    return ("an " if low[0] in "aeiou" else "a ") + low


def video_sentence(conn, video_id: str) -> str:
    v = conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,)).fetchone()
    if not v or v["n_frames"] == 0:
        return f"{v['title'] if v else video_id}: no frames were recorded, so there is nothing to describe."
    dets = conn.execute("""SELECT d.entity_id, e.label, d.activity, d.zone FROM detections d
                           JOIN entities e ON e.entity_id = d.entity_id WHERE d.video_id = ? ORDER BY d.ts""",
                        (video_id,)).fetchall()
    dur = (datetime.fromisoformat(v["end"]) - datetime.fromisoformat(v["start"])).total_seconds()
    zones = Counter(r["zone"] for r in conn.execute("SELECT zone FROM frames WHERE video_id = ?", (video_id,)))
    zone = zone_label(zones.most_common(1)[0][0]) if zones else "site"
    if not dets:
        return f"In this {dur:.0f}-second video over the {zone}, nothing moved and no objects were detected."
    acts = defaultdict(list)
    labels = {}
    for r in dets:
        acts[r["entity_id"]].append(r["activity"])
        labels[r["entity_id"]] = r["label"]
    parts = []
    for e, a in acts.items():
        story = _activity_story(a)
        if labels[e][0].isdigit():                                  # "3 cars were parked"
            story = story.replace("was ", "were ")
        parts.append(f"{_a(labels[e])} {story}")
    return f"In this {dur:.0f}-second video over the {zone}, " + ", then ".join(parts) + "."


def day_sentence(conn) -> str:
    cats = Counter(r[0] for r in conn.execute("SELECT category FROM entities WHERE ops_day = ?", (OPS_DAY,)))
    n_vid = conn.execute("SELECT COUNT(*) FROM videos WHERE ops_day = ?", (OPS_DAY,)).fetchone()[0]
    rank = {"CRITICAL": 0, "HIGH": 1, "WARN": 2, "INFO": 3}
    alerts = sorted(conn.execute("SELECT rule_id, message, severity FROM alerts").fetchall(),
                    key=lambda a: rank[a["severity"]])
    top, seen_rules = [], set()
    for a in alerts:
        if a["rule_id"] not in seen_rules and len(top) < 3:
            seen_rules.add(a["rule_id"])
            top.append(a["message"][0].lower() + a["message"][1:])
    return (f"Across {n_vid} patrols the drone logged {cats.get('vehicle', 0)} vehicles, {cats.get('person', 0)} "
            f"people and {cats.get('animal', 0)} animal(s); the most serious events were " + "; ".join(top) + ".")


#  Q&A tools
def tool_query_by_time(conn, start: str, end: str, limit=12):
    h1, m1 = (int(x) for x in start.split(":"))
    h2, m2 = (int(x) for x in end.split(":"))
    a, b = to_ops_dt(h1, m1), to_ops_dt(h2, m2)
    rows = conn.execute("""SELECT frame_id, ts, zone, caption FROM frames WHERE ops_day = ? AND ts BETWEEN ? AND ?
                           AND is_keyframe = 1 ORDER BY ts LIMIT ?""",
                        (OPS_DAY, a.isoformat(), b.isoformat(), limit)).fetchall()
    return [dict(r) for r in rows]


def tool_query_by_object(conn, obj: str, zone: str = None, after: str = None):
    q = """SELECT d.entity_id, e.label, d.zone, MIN(d.ts) AS first_ts, MAX(d.ts) AS last_ts,
                  COUNT(*) AS n_frames, MIN(d.frame_id) AS first_frame
           FROM detections d JOIN entities e ON e.entity_id = d.entity_id
           WHERE d.ops_day = ? AND (d.type = ? OR d.category = ? OR d.colour = ? OR lower(d.make) = lower(?))"""
    args = [OPS_DAY, obj, obj, obj, obj]
    if zone:
        q += " AND d.zone = ?"; args.append(zone)
    if after:
        q += " AND d.ts >= ?"; args.append(after)
    q += " GROUP BY d.entity_id, d.zone ORDER BY first_ts"
    return [dict(r) for r in conn.execute(q, args).fetchall()]


def tool_get_entity_history(conn, entity_id: str):
    e = conn.execute("SELECT * FROM entities WHERE entity_id = ?", (entity_id,)).fetchone()
    if not e:
        return {}
    ev = conn.execute("SELECT ts, frame_id, message FROM events WHERE entity_id = ? ORDER BY ts", (entity_id,)).fetchall()
    return {"entity": {k: e[k] for k in ("entity_id", "label", "visits", "visits_json", "first_seen", "last_seen",
                                         "possible_same_json", "rarity")},
            "events": [dict(r) for r in ev]}


def tool_list_alerts(conn, severity: str = None, rule: str = None, zone: str = None):
    q, args = "SELECT alert_id, ts, rule_id, severity, zone, message, recommended_action, trace_json FROM alerts WHERE 1=1", []
    if severity:
        q += " AND severity = ?"; args.append(severity.upper())
    if rule:
        q += " AND rule_id = ?"; args.append(rule)
    if zone:
        q += " AND zone = ?"; args.append(zone)
    out = []
    for r in conn.execute(q + " ORDER BY ts", args).fetchall():
        d = dict(r)
        d["evidence_frame_ids"] = json.loads(d.pop("trace_json")).get("evidence_frame_ids", [])
        out.append(d)
    return out


def embed_query(conn, text: str):
    """OpenAI embedding when a key is set, else the local hashing embedding."""
    if config.openai_key() and conn.execute("SELECT 1 FROM embeddings WHERE backend='openai' LIMIT 1").fetchone():
        try:
            resp = openai_post("/embeddings", {"model": config.EMBED_MODEL, "input": text})
            return np.array(resp["data"][0]["embedding"], np.float32), "openai"
        except Exception as e:
            print(f"[qa] embedding failed, local fallback: {e}")
    return local_embedding(text), "local"


def tool_semantic_search(conn, query: str, k=6):
    vec, backend = embed_query(conn, query)
    hits = cosine_top_k(conn, vec, backend, k)
    fq = fts_query(query)
    fts = []
    if fq:
        fts = [r[0] for r in conn.execute("SELECT frame_id FROM frames_fts WHERE frames_fts MATCH ? LIMIT 6", (fq,))]
    ids = list(dict.fromkeys([h[0] for h in hits if h[1] > 0.25] + fts))[:k]
    if not ids:
        return {"backend": backend, "frames": []}
    rows = conn.execute(f"SELECT frame_id, ts, zone, caption FROM frames WHERE frame_id IN ({','.join('?' * len(ids))}) "
                        f"ORDER BY ts", ids).fetchall()
    return {"backend": backend, "frames": [dict(r) for r in rows]}


TOOLS = [
    {"type": "function", "function": {"name": "query_by_time", "description": "Keyframes between two clock times "
     "(HH:MM, 24h). The ops day runs 06:00 to 06:00, so 00:30 means after midnight.",
     "parameters": {"type": "object", "properties": {"start": {"type": "string"}, "end": {"type": "string"}},
                    "required": ["start", "end"]}}},
    {"type": "function", "function": {"name": "query_by_object", "description": "Detections of an object type "
     "(person, truck, car, van, vehicle, animal), colour or make, optionally in a zone "
     "(main_gate, driveway, garage, parking, dock, warehouse, yard, perimeter).",
     "parameters": {"type": "object", "properties": {"obj": {"type": "string"}, "zone": {"type": "string"}},
                    "required": ["obj"]}}},
    {"type": "function", "function": {"name": "get_entity_history", "description": "Visits and events of one entity id.",
     "parameters": {"type": "object", "properties": {"entity_id": {"type": "string"}}, "required": ["entity_id"]}}},
    {"type": "function", "function": {"name": "list_alerts", "description": "Alerts, optionally by severity "
     "(INFO, WARN, HIGH, CRITICAL), rule id or zone.",
     "parameters": {"type": "object", "properties": {"severity": {"type": "string"}, "rule": {"type": "string"},
                                                     "zone": {"type": "string"}}}}},
    {"type": "function", "function": {"name": "semantic_search", "description": "Search frame captions by meaning.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
]


def run_tool(conn, name, args):
    fn = {"query_by_time": tool_query_by_time, "query_by_object": tool_query_by_object,
          "get_entity_history": tool_get_entity_history, "list_alerts": tool_list_alerts,
          "semantic_search": tool_semantic_search}[name]
    return fn(conn, **args)


SYSTEM_QA = ("You are a security analyst assistant for a drone patrolling one property. Answer ONLY from tool "
             "results. Cite evidence as [frame_id HH:MM] for every claim. If the tools return nothing relevant, "
             "say 'Not found in the index.' Never guess. Keep answers under 120 words.")


def answer_llm(conn, question: str) -> dict:
    messages = [{"role": "system", "content": SYSTEM_QA}, {"role": "user", "content": question}]
    calls, usage_total, ms_total = [], Counter(), 0.0
    for _ in range(5):
        msg, usage, ms = chat(messages, TOOLS)
        if isinstance(usage, dict):
            usage_total.update({k: v for k, v in usage.items() if isinstance(v, (int, float))})
        ms_total += ms
        messages.append(msg)
        if not msg.get("tool_calls"):
            return {"answer": msg["content"], "tools": calls, "backend": "openai",
                    "usage": {"prompt_tokens": usage_total.get("prompt_tokens", 0),
                              "completion_tokens": usage_total.get("completion_tokens", 0)}, "latency_ms": ms_total}
        for tc in msg["tool_calls"]:
            args = json.loads(tc["function"]["arguments"] or "{}")
            result = run_tool(conn, tc["function"]["name"], args)
            calls.append({"tool": tc["function"]["name"], "args": args})
            messages.append({"role": "tool", "tool_call_id": tc["id"],
                             "content": json.dumps(result, default=str)[:6000]})
    return {"answer": "Not found in the index (tool budget exceeded).", "tools": calls, "backend": "openai"}


# ===================================================================== deterministic router
OBJ_WORDS = {"f150": "Ford", "ford": "Ford", "truck": "truck", "pickup": "truck", "trucks": "truck",
             "car": "car", "cars": "car", "sedan": "car", "van": "van", "vans": "van", "vehicle": "vehicle",
             "vehicles": "vehicle", "person": "person", "people": "person", "anyone": "person", "someone": "person",
             "intruder": "person", "man": "person", "dog": "animal", "animal": "animal", "animals": "animal"}


def _zone_in(q: str):
    for zid, aliases in config.site()["zone_aliases"].items():
        if any(re.search(r"\b" + re.escape(a) + r"\b", q) for a in aliases):
            return zid
    return None


def _time_range(q: str):
    m = re.search(r"between (\d{1,2})(?::(\d{2}))?\s*(am|pm)? and (\d{1,2})(?::(\d{2}))?\s*(am|pm)?", q)
    def conv(h, mm, ap):
        h = int(h); mm = int(mm or 0)
        if ap == "pm" and h < 12: h += 12
        if ap == "am" and h == 12: h = 0
        return h, mm
    if m:
        a, b = conv(*m.group(1, 2, 3)), conv(*m.group(4, 5, 6))
        return f"{a[0]:02d}:{a[1]:02d}", f"{b[0]:02d}:{b[1]:02d}"
    m = re.search(r"\b(?:at|around|about|near) (\d{1,2})(?::(\d{2}))?\s*(am|pm)?", q)
    if m:
        h, mm = conv(*m.groups())
        c = to_ops_dt(h, mm)
        a, b = c - timedelta(minutes=15), c + timedelta(minutes=15)
        return a.strftime("%H:%M"), b.strftime("%H:%M")
    if "after midnight" in q:
        return "00:00", "05:59"
    if "night" in q:
        return "21:00", "05:59"
    return None


def answer_fallback(conn, question: str) -> dict:
    q = question.lower().strip()
    zone = _zone_in(q)
    tr = _time_range(q)
    obj = next((v for k, v in OBJ_WORDS.items() if re.search(r"\b" + k + r"\b", q)), None)
    if obj is None and "blue" in q:
        obj = "blue"
    lines, tools = [], []

    if re.search(r"\b(summar|happened today|overview)", q) and not tr and not zone:
        row = conn.execute("SELECT text FROM summaries WHERE level='day'").fetchone()
        rank = {"CRITICAL": 0, "HIGH": 1, "WARN": 2, "INFO": 3}
        alerts = sorted(tool_list_alerts(conn), key=lambda a: rank[a["severity"]])[:3]
        cites = " ".join(cite(a["evidence_frame_ids"][-1], a["ts"]) for a in alerts if a["evidence_frame_ids"])
        return {"answer": f"{row[0] if row else 'No summary.'} {cites}", "tools": [{"tool": "summaries"}],
                "backend": "deterministic"}

    if re.search(r"\b(alert|alarm|threat|critical|suspicious|security|what should i do)", q):
        sev = next((s for s in ("critical", "high", "warn", "info") if s in q), None)
        res = tool_list_alerts(conn, severity=sev, zone=zone)
        tools.append({"tool": "list_alerts", "args": {"severity": sev, "zone": zone}})
        if not res:
            return {"answer": "Not found in the index: no matching alerts.", "tools": tools, "backend": "deterministic"}
        for a in res[:8]:
            ev = a["evidence_frame_ids"][-1] if a["evidence_frame_ids"] else a["alert_id"]
            lines.append(f"- {a['severity']}: {a['message']} {cite(ev, a['ts'])}. Action: {a['recommended_action']}")
        return {"answer": f"{len(res)} matching alert(s):\n" + "\n".join(lines), "tools": tools,
                "backend": "deterministic"}

    if re.search(r"what (objects|things)|what did (you|the drone) see|which objects", q):
        rows = conn.execute("""SELECT e.label, e.category, MIN(d.ts) ts, MIN(d.frame_id) fid FROM entities e
                               JOIN detections d ON d.entity_id = e.entity_id WHERE d.ops_day = ?
                               GROUP BY e.entity_id ORDER BY ts""", (OPS_DAY,)).fetchall()
        tools.append({"tool": "query_by_object", "args": {"obj": "*"}})
        if not rows:
            return {"answer": "Not found in the index: no objects detected.", "tools": tools, "backend": "deterministic"}
        c = Counter(r["category"] for r in rows)
        listing = "; ".join(f"{r['label']} {cite(r['fid'], r['ts'])}" for r in rows)
        return {"answer": f"{c.get('vehicle', 0)} vehicles, {c.get('person', 0)} people, {c.get('animal', 0)} "
                          f"animal(s): {listing}", "tools": tools, "backend": "deterministic"}

    if obj:
        after = to_ops_dt(*map(int, tr[0].split(":"))).isoformat() if tr else None
        res = tool_query_by_object(conn, obj, zone, after)
        if tr:
            end = to_ops_dt(*map(int, tr[1].split(":"))).isoformat()
            res = [r for r in res if r["first_ts"] <= end]
        tools.append({"tool": "query_by_object", "args": {"obj": obj, "zone": zone, "time": tr}})
        if not res:
            where = f" at the {zone_label(zone)}" if zone else ""
            when = f" between {tr[0]} and {tr[1]}" if tr else ""
            return {"answer": f"Not found in the index: no {obj} detections{where}{when}.", "tools": tools,
                    "backend": "deterministic"}
        for eid in list(dict.fromkeys(r["entity_id"] for r in res))[:8]:
            h = tool_get_entity_history(conn, eid)
            tools.append({"tool": "get_entity_history", "args": {"entity_id": eid}})
            visits = json.loads(h["entity"]["visits_json"])
            parts = []
            for i, v in enumerate(visits, 1):
                fr = conn.execute("SELECT frame_id, ts FROM detections WHERE entity_id = ? AND ts >= ? ORDER BY ts "
                                  "LIMIT 1", (eid, v["start"])).fetchone()
                route = " > ".join(dict.fromkeys(zone_label(z) for z in v["zones"]))
                parts.append(f"visit {i}: {hhmm(v['start'])}-{hhmm(v['end'])} ({route}) {cite(fr[0], fr[1])}")
            lines.append(f"- {h['entity']['label']} ({len(visits)} visit{'s' if len(visits) > 1 else ''}): "
                         + "; ".join(parts))
        return {"answer": "\n".join(lines), "tools": tools, "backend": "deterministic"}

    if tr:
        res = tool_query_by_time(conn, *tr)
        if zone:
            res = [r for r in res if r["zone"] == zone]
        tools.append({"tool": "query_by_time", "args": {"start": tr[0], "end": tr[1], "zone": zone}})
        if not res:
            return {"answer": f"Not found in the index: nothing between {tr[0]} and {tr[1]}.", "tools": tools,
                    "backend": "deterministic"}
        lines = [f"- {cite(r['frame_id'], r['ts'])} {zone_label(r['zone'])}: {r['caption']}" for r in res[:8]]
        al = [a for a in tool_list_alerts(conn, zone=zone)
              if to_ops_dt(*map(int, tr[0].split(":"))).isoformat() <= a["ts"] <= to_ops_dt(*map(int, tr[1].split(":"))).isoformat()]
        if al:
            lines.append("Alerts in this window: " + "; ".join(f"{a['severity']} {a['message']}" for a in al))
        return {"answer": "\n".join(lines), "tools": tools, "backend": "deterministic"}

    res = tool_semantic_search(conn, question)
    tools.append({"tool": "semantic_search", "args": {"query": question, "backend": res["backend"]}})
    if not res["frames"]:
        return {"answer": "Not found in the index.", "tools": tools, "backend": "deterministic"}
    lines = [f"- {cite(r['frame_id'], r['ts'])} {zone_label(r['zone'])}: {r['caption']}" for r in res["frames"]]
    return {"answer": "Closest matching frames:\n" + "\n".join(lines), "tools": tools, "backend": "deterministic"}


def answer(conn, question: str, allow_live=True) -> dict:
    """Cached LLM answer -> live LLM (if key) -> deterministic router."""
    cached = llm_cached(conn, "qa", question.strip().lower())
    if cached:
        out = json.loads(cached)
        out["backend"] = "openai-cached"
        return out
    if allow_live and config.openai_key():
        try:
            out = answer_llm(conn, question)
            llm_store(conn, "qa", question.strip().lower(), json.dumps(out), out.get("usage", {}),
                      out.get("latency_ms", 0))
            return out
        except Exception as e:
            print(f"[qa] LLM failed, deterministic fallback: {e}")
    return answer_fallback(conn, question)
