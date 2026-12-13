"""Web server: REST API + SSE replay + the dashboard page.

Built on Starlette (the toolkit FastAPI itself runs on). Every endpoint reads the
pre-seeded SQLite DB, so the demo works with no API key. Endpoints that could call
OpenAI live (chat, inject) are rate-limited per IP.
"""
import asyncio
import json
import time
from collections import defaultdict, deque
from datetime import datetime, timedelta

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from . import config
from .baseline import Baseline
from .database import connect, kv_get, perception_cache, query_frames
from .evaluate import OPS_START
from .perception import Perceiver
from .pipeline import run
from .qa_and_summary import OPS_DAY, PRESET_QUESTIONS, answer, tool_semantic_search
from .scenarios import VideoBuilder, all_scenarios, clip_video

RATE = {"chat": (12, 60), "inject": (12, 60)}          # max calls per window (s) per IP
_hits = defaultdict(deque)


def db():
    return connect()


def limited(request: Request, bucket: str) -> bool:
    n, window = RATE[bucket]
    key = (bucket, request.client.host if request.client else "?")
    q, now = _hits[key], time.time()
    while q and now - q[0] > window:
        q.popleft()
    if len(q) >= n:
        return True
    q.append(now)
    return False


def rows(cur):
    return [dict(r) for r in cur.fetchall()]


# ------------------------------------------------------------------ pages + overview
async def index(request):
    return FileResponse(config.FRONTEND_DIR / "index.html")


async def favicon(request):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32"><rect width="32" height="32" rx="6" '
           'fill="#0b1118"/><rect x="12" y="12" width="8" height="8" fill="#22d3ee"/></svg>')
    return Response(svg, media_type="image/svg+xml")


async def healthz(request):
    return JSONResponse({"ok": True})


def overview(request):
    c = db()
    s = {r["level"] + ":" + r["key"]: r["text"] for r in c.execute("SELECT * FROM summaries WHERE level != 'window'")}
    sev = {r[0]: r[1] for r in c.execute("SELECT severity, COUNT(*) FROM alerts GROUP BY severity")}
    cats = {r[0]: r[1] for r in c.execute("SELECT category, COUNT(*) FROM entities GROUP BY category")}
    return JSONResponse({
        "site": kv_get(c, "site"), "models": kv_get(c, "models"), "ops_day": OPS_DAY,
        "day_summary": s.get(f"day:{OPS_DAY}"), "day_summary_llm": s.get("day_llm:day"),
        "clip_summary": s.get("video:V10"), "clip_summary_llm": s.get("video_llm:V10"),
        "alerts_by_severity": sev, "entities_by_category": cats,
        "n_frames": c.execute("SELECT COUNT(*) FROM frames WHERE ops_day=?", (OPS_DAY,)).fetchone()[0],
        "gate_stats": kv_get(c, "gate_stats"), "perception_stats": kv_get(c, "perception_stats"),
        "videos": rows(c.execute("SELECT * FROM videos WHERE ops_day=? ORDER BY start", (OPS_DAY,))),
        "scenarios": kv_get(c, "scenarios"), "seeded_at": kv_get(c, "seeded_at"),
        "openai_embeddings": kv_get(c, "openai_embeddings"), "live_llm": bool(config.openai_key()),
        "presets": PRESET_QUESTIONS})


# ------------------------------------------------------------------ index queries
def frames(request):
    p = request.query_params
    out = query_frames(db(), start=p.get("start"), end=p.get("end"), obj=p.get("obj") or None,
                       zone=p.get("zone") or None, text=p.get("q") or None, video=p.get("video") or None,
                       keyframes_only=p.get("keyframes") == "1", ops_day=OPS_DAY, limit=int(p.get("limit", 400)))
    return JSONResponse(out)


def frame_detail(request):
    c, fid = db(), request.path_params["fid"]
    f = c.execute("SELECT * FROM frames WHERE frame_id = ?", (fid,)).fetchone()
    if not f:
        return JSONResponse({"error": "not found"}, 404)
    dets = rows(c.execute("SELECT * FROM detections WHERE frame_id = ?", (fid,)))
    al = [dict(a) for a in c.execute("SELECT * FROM alerts") if fid in json.loads(a["trace_json"])["evidence_frame_ids"]]
    return JSONResponse({"frame": dict(f), "detections": dets, "alerts": al})


def frame_image(request):
    p = config.FRAMES_DIR / f"{request.path_params['fid']}.jpg"
    return FileResponse(p) if p.exists() else Response(status_code=404)


def alerts(request):
    p, c = request.query_params, db()
    q, args = "SELECT * FROM alerts WHERE 1=1", []
    for col in ("severity", "rule_id", "zone", "operator_status"):
        if p.get(col):
            q += f" AND {col} = ?"; args.append(p[col])
    out = rows(c.execute(q + " ORDER BY ts", args))
    for a in out:
        a["trace"] = json.loads(a.pop("trace_json"))
    return JSONResponse(out)


async def set_alert_status(request):
    body = await request.json()
    status = body.get("status")
    if status not in ("OPEN", "CONFIRMED", "FALSE_POSITIVE"):
        return JSONResponse({"error": "bad status"}, 400)
    c, aid = db(), request.path_params["aid"]
    a = c.execute("SELECT * FROM alerts WHERE alert_id = ?", (aid,)).fetchone()
    if not a:
        return JSONResponse({"error": "not found"}, 404)
    e = c.execute("SELECT type, colour, make FROM entities WHERE entity_id = ?", (a["entity_id"],)).fetchone()
    sig = f"{e['type']}|{e['colour']}|{e['make']}" if e else None
    c.execute("UPDATE alerts SET operator_status = ? WHERE alert_id = ?", (status, aid))
    c.execute("INSERT OR REPLACE INTO operator_feedback VALUES (?,?,?,?,?,?)",
              (aid, a["rule_id"], sig, a["zone"], status, datetime.now().isoformat(timespec="seconds")))
    c.commit()
    return JSONResponse({"ok": True, "alert_id": aid, "status": status,
                         "memory": "Saved to site memory. A matching future alert will be downgraded to INFO."
                         if status == "FALSE_POSITIVE" else "Saved."})


def events(request):
    return JSONResponse(rows(db().execute("SELECT * FROM events WHERE ts >= ? ORDER BY ts", (OPS_START,))))


def entities(request):
    out = rows(db().execute("SELECT * FROM entities ORDER BY first_seen"))
    for e in out:
        for k, new in (("visits_json", "visit_list"), ("zones_json", "zones"),
                       ("possible_same_json", "possible_same"), ("frame_ids_json", "frame_ids")):
            e[new] = json.loads(e.pop(k))
    return JSONResponse(out)


def telemetry(request):
    return JSONResponse(rows(db().execute(
        "SELECT t.* FROM telemetry t JOIN videos v ON v.video_id = t.video_id WHERE v.ops_day = ? ORDER BY t.ts",
        (OPS_DAY,))))


def summaries(request):
    return JSONResponse(rows(db().execute("SELECT * FROM summaries ORDER BY level, start")))


def search(request):
    q = request.query_params.get("q", "")
    return JSONResponse(tool_semantic_search(db(), q, k=10) if q else {"frames": []})


async def chat(request):
    body = await request.json()
    q = (body.get("question") or "").strip()[:300]
    if not q:
        return JSONResponse({"error": "empty question"}, 400)
    live = not limited(request, "chat")
    out = await asyncio.to_thread(answer, db(), q, live)
    if not live:
        out["note"] = "Rate limit reached: answered with the deterministic engine."
    return JSONResponse(out)


def kv_endpoint(key):
    def handler(request):
        return JSONResponse(kv_get(db(), key))
    return handler


# ------------------------------------------------------------------ SSE replay
async def replay(request):
    speed = max(1.0, min(float(request.query_params.get("speed", 600)), 5000.0))
    c = db()
    items = [("frame", r["ts"], r) for r in rows(c.execute(
        "SELECT frame_id, ts, video_id, zone, caption, is_keyframe, backend, drone_x, drone_y, footprint_x, "
        "footprint_y, battery FROM frames WHERE ops_day = ? ORDER BY ts", (OPS_DAY,)))]
    for a in rows(c.execute("SELECT alert_id, ts, rule_id, severity, zone, message FROM alerts")):
        items.append(("alert", a["ts"], a))
    for e in rows(c.execute("SELECT ts, message, event_type FROM events WHERE ts >= ?", (OPS_START,))):
        items.append(("event", e["ts"], e))
    items.sort(key=lambda x: (x[1], x[0] != "frame"))

    async def stream():
        prev = None
        for kind, ts, data in items:
            if await request.is_disconnected():
                return
            t = datetime.fromisoformat(ts)
            if prev is not None:
                gap = (t - prev).total_seconds()
                await asyncio.sleep(min(gap / speed, 0.6) if gap < 600 else 0.25)   # skip long idle gaps
            prev = t
            yield f"event: {kind}\ndata: {json.dumps(data)}\n\n"
        yield "event: done\ndata: {}\n\n"
    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


# ------------------------------------------------------------------ custom frame injector
_DAY_VIDEOS = []


def day_videos():
    if not _DAY_VIDEOS:
        _DAY_VIDEOS.extend([v for s in all_scenarios() for v in s.videos] + [clip_video()])
    return _DAY_VIDEOS


async def inject(request):
    """Run a custom scripted frame through the real pipeline, on top of today's memory."""
    if limited(request, "inject"):
        return JSONResponse({"error": "Rate limit: try again in a minute."}, 429)
    body = await request.json()
    text = (body.get("text") or "").strip()[:300]
    zone = body.get("zone") or "main_gate"
    hhmm = body.get("time") or "12:00"
    seconds = max(10, min(int(body.get("seconds", 60)), 600))
    if not text or zone not in config.site()["zones"]:
        return JSONResponse({"error": "need text and a valid zone"}, 400)

    def work():
        c = db()
        h, m = (int(x) for x in hhmm.split(":"))
        start = datetime.fromisoformat(OPS_DAY).replace(hour=h, minute=m)
        if h < 6:
            start += timedelta(days=1)
        vids = day_videos()
        perceiver = Perceiver(cache=perception_cache(c), allow_live=False)
        feedback = {(r["rule_id"], r["signature"], r["zone"]) for r in
                    c.execute("SELECT * FROM operator_feedback WHERE status='FALSE_POSITIVE'")}
        day = run(vids, perceiver, baseline=Baseline(c, OPS_START), feedback=feedback)   # rebuild memory
        n_before = len(day.alerts)
        day.engine.alerts = []
        vb = VideoBuilder("INJ", "INJECT", "Injected frame", start).hold(seconds, text, [], zone)
        live = Perceiver(cache=perception_cache(c), allow_live=True)
        res = run([vb.build()], live, tracker=day.tracker, engine=day.engine)
        new_alerts = res.alerts
        frame0 = res.frames[0] if res.frames else {}
        return {"perception": json.loads(frame0.get("objects_json", "{}")), "caption": frame0.get("caption"),
                "backend": frame0.get("backend"), "zone": frame0.get("zone"),
                "events": res.events, "alerts": [a.model_dump(mode="json") for a in new_alerts],
                "memory_note": f"Ran on top of today's memory ({n_before} earlier alerts, "
                               f"{len(day.tracker.entities)} known entities). Not saved to the database."}
    return JSONResponse(await asyncio.to_thread(work))


routes = [
    Route("/", index), Route("/healthz", healthz), Route("/favicon.ico", favicon),
    Route("/api/overview", overview), Route("/api/frames", frames),
    Route("/api/frame/{fid}", frame_detail), Route("/api/frame_image/{fid}", frame_image),
    Route("/api/alerts", alerts), Route("/api/alerts/{aid}/status", set_alert_status, methods=["POST"]),
    Route("/api/events", events), Route("/api/entities", entities), Route("/api/telemetry", telemetry),
    Route("/api/summaries", summaries), Route("/api/search", search),
    Route("/api/chat", chat, methods=["POST"]), Route("/api/inject", inject, methods=["POST"]),
    Route("/api/replay", replay),
    Route("/api/evaluation", kv_endpoint("evaluation")), Route("/api/benchmark", kv_endpoint("benchmark")),
    Route("/api/tests", kv_endpoint("tests")), Route("/api/presets", kv_endpoint("preset_answers")),
    Mount("/static", StaticFiles(directory=config.FRONTEND_DIR), name="static"),
]
app = Starlette(routes=routes)
