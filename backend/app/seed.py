"""Build backend/data/precomputed.db from scratch.

    python -m app.seed              # offline: parser/OpenCV fallbacks + whatever is cached
    python -m app.seed --llm        # also call OpenAI for anything not cached (needs a key)

Steps: prior days -> baseline -> operations day -> summaries -> embeddings ->
preset answers -> evaluation + experiments + red-team -> benchmark -> test results.
"""
import json
import sys
import time

import numpy as np

from . import config
from .baseline import Baseline
from .benchmark import run_benchmark
from .database import (connect, kv_set, local_embedding, perception_cache, reset_pipeline_tables, store_run)
from .evaluate import OPS_START, run_all
from .perception import Perceiver, openai_post
from .pipeline import run
from .qa_and_summary import OPS_DAY, PRESET_QUESTIONS, answer, build_summaries
from .scenarios import all_scenarios, clip_video, prior_day_videos


def log(msg):
    print(f"[seed] {msg}", flush=True)


def load_feedback(conn) -> set:
    return {(r["rule_id"], r["signature"], r["zone"]) for r in
            conn.execute("SELECT * FROM operator_feedback WHERE status = 'FALSE_POSITIVE'")}


def build_embeddings(conn, use_llm):
    rows = conn.execute("SELECT frame_id, caption FROM frames WHERE ops_day = ?", (OPS_DAY,)).fetchall()
    for r in rows:
        conn.execute("INSERT INTO embeddings VALUES (?, 'local', ?)",
                     (r["frame_id"], local_embedding(r["caption"]).tobytes()))
    # OpenAI embeddings: one per unique caption, cached forever in embed_cache
    import hashlib
    have_any = False
    for r in rows:
        h = hashlib.sha256(f"{config.EMBED_MODEL}|{r['caption']}".encode()).hexdigest()
        c = conn.execute("SELECT vector FROM embed_cache WHERE hash = ?", (h,)).fetchone()
        if c is None and use_llm and config.openai_key():
            resp = openai_post("/embeddings", {"model": config.EMBED_MODEL, "input": r["caption"]})
            vec = np.array(resp["data"][0]["embedding"], np.float32)
            conn.execute("INSERT OR REPLACE INTO embed_cache VALUES (?,?,?,?)",
                         (h, config.EMBED_MODEL, vec.tobytes(), resp.get("usage", {}).get("total_tokens", 0)))
            c = (vec.tobytes(),)
        if c is not None:
            have_any = True
            conn.execute("INSERT INTO embeddings VALUES (?, 'openai', ?)", (r["frame_id"], c[0]))
    conn.commit()
    return have_any


def seed(use_llm=False, db_path=None):
    t0 = time.perf_counter()
    conn = connect(db_path)
    reset_pipeline_tables(conn)
    cache = perception_cache(conn)

    log("prior days (baseline history)")
    prior = prior_day_videos()
    r = run(prior, Perceiver(cache=cache, allow_live=use_llm), id_prefix="H-")
    store_run(conn, r, prior, {})
    baseline = Baseline(conn, OPS_START)

    log("operations day: 9 scenarios + video clip")
    scs = all_scenarios()
    clip = clip_video()
    vids = [v for s in scs for v in s.videos] + [clip]
    scen_of = {v.video_id: v.scenario_id for v in vids}
    perceiver = Perceiver(cache=cache, allow_live=use_llm)
    res = run(vids, perceiver, baseline=baseline, feedback=load_feedback(conn))
    store_run(conn, res, vids, scen_of, baseline, OPS_DAY)
    for row in conn.execute("SELECT alert_id, status FROM operator_feedback").fetchall():
        conn.execute("UPDATE alerts SET operator_status = ? WHERE alert_id = ?", (row["status"], row["alert_id"]))
    lat = sorted(perceiver.latencies_ms)
    kv_set(conn, "gate_stats", res.gate_stats)
    kv_set(conn, "perception_stats", {"calls": perceiver.calls, "tokens_in": perceiver.tokens_in,
                                      "tokens_out": perceiver.tokens_out, "model": config.VISION_MODEL,
                                      "prompt_version": config.PROMPT_VERSION,
                                      "latency_p50_ms": lat[len(lat) // 2] if lat else None})
    kv_set(conn, "scenarios", [{"id": s.scenario_id, "title": s.title, "description": s.description,
                                "videos": [v.video_id for v in s.videos],
                                "expected": [e.model_dump(mode="json") for e in s.expected]} for s in scs])
    kv_set(conn, "site", config.site())
    kv_set(conn, "models", {"vision": config.VISION_MODEL, "vision_large": config.VISION_MODEL_LARGE,
                            "chat": config.CHAT_MODEL, "embed": config.EMBED_MODEL})

    log("embeddings + summaries")
    kv_set(conn, "openai_embeddings", build_embeddings(conn, use_llm))
    build_summaries(conn, use_llm)

    log("preset questions")
    kv_set(conn, "preset_answers", {q: answer(conn, q, allow_live=use_llm) for q in PRESET_QUESTIONS})

    log("evaluation, experiments, red-team")
    kv_set(conn, "evaluation", run_all(conn))

    log("benchmark")
    kv_set(conn, "benchmark", run_benchmark(conn))

    tests = config.DATA_DIR / "test_results.json"
    kv_set(conn, "tests", json.loads(tests.read_text()) if tests.exists() else None)
    kv_set(conn, "seeded_at", time.strftime("%Y-%m-%d %H:%M:%S"))
    conn.commit()
    log(f"done in {time.perf_counter() - t0:.1f}s -> {db_path or config.DB_PATH}")
    return conn


if __name__ == "__main__":
    seed(use_llm="--llm" in sys.argv)
