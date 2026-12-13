"""Scale benchmark: N simulated sites processed concurrently through an async queue.

What is MEASURED here (on whatever machine runs it):
  - pipeline throughput (frames/s) and per-site wall time for N = 1, 5, 20 sites
  - keyframe ratio (how many frames actually need a vision call)
What comes from REAL OpenAI usage (only after `make precompute`):
  - tokens per keyframe and vision latency, read from the perception cache
Cost per video-hour = keyframes per video-hour x measured tokens x prices you
put in .env (PRICE_IN_PER_1M, PRICE_OUT_PER_1M). No price set -> no cost shown.
"""
import asyncio
import os
import statistics
import time

from .perception import Perceiver
from .pipeline import run
from .scenarios import all_scenarios


def _site_videos(site_no: int):
    vids = []
    for sc in all_scenarios():
        for v in sc.videos:
            v2 = v.model_copy(deep=True)
            v2.video_id = f"S{site_no}-{v.video_id}"
            vids.append(v2)
    return vids


async def _worker(queue, results):
    while True:
        site_no, vids = await queue.get()
        t0 = time.perf_counter()
        res = await asyncio.to_thread(run, vids, Perceiver(force_fallback=True))
        results.append({"site": site_no, "seconds": time.perf_counter() - t0, "frames": res.gate_stats["total"],
                        "keyframes": res.gate_stats["keyframes"], "alerts": len(res.alerts)})
        queue.task_done()


async def _run_sites(n_sites, n_workers=4):
    queue, results = asyncio.Queue(), []
    for i in range(n_sites):
        queue.put_nowait((i, _site_videos(i)))
    workers = [asyncio.create_task(_worker(queue, results)) for _ in range(n_workers)]
    t0 = time.perf_counter()
    await queue.join()
    wall = time.perf_counter() - t0
    for w in workers:
        w.cancel()
    return wall, results


def video_seconds() -> float:
    total = 0.0
    for sc in all_scenarios():
        for v in sc.videos:
            if v.frames:
                total += (v.frames[-1].ts - v.frames[0].ts).total_seconds() + 10
    return total


def run_benchmark(conn=None, sizes=(1, 5, 20)) -> dict:
    rows = []
    for n in sizes:
        wall, res = asyncio.run(_run_sites(n))
        frames = sum(r["frames"] for r in res)
        keys = sum(r["keyframes"] for r in res)
        rows.append({"sites": n, "wall_s": round(wall, 2), "frames": frames, "keyframes": keys,
                     "frames_per_s": round(frames / wall, 1),
                     "p50_site_s": round(statistics.median(r["seconds"] for r in res), 3)})
    vid_h = video_seconds() / 3600
    keyframes_per_video_hour = rows[0]["keyframes"] / vid_h if vid_h else 0
    out = {"rows": rows, "video_hours_per_site": round(vid_h, 3),
           "keyframes_per_video_hour": round(keyframes_per_video_hour, 1),
           "frames_per_video_hour": round(rows[0]["frames"] / vid_h, 1) if vid_h else 0,
           "machine_note": "Measured with the offline perception fallback (no network), 4 async workers."}
    if conn is not None:
        r = conn.execute("""SELECT COUNT(*), AVG(tokens_in), AVG(tokens_out), AVG(latency_ms) FROM perception_cache
                            WHERE tokens_in > 0""").fetchone()
        if r[0]:
            tin, tout, lat = r[1], r[2], r[3]
            out["llm"] = {"cached_calls": r[0], "avg_tokens_in": round(tin, 1), "avg_tokens_out": round(tout, 1),
                          "avg_latency_ms": round(lat, 1),
                          "tokens_per_video_hour": round(keyframes_per_video_hour * (tin + tout))}
            pin, pout = os.getenv("PRICE_IN_PER_1M"), os.getenv("PRICE_OUT_PER_1M")
            if pin and pout:
                cost = keyframes_per_video_hour * (tin * float(pin) + tout * float(pout)) / 1e6
                out["llm"]["usd_per_video_hour"] = round(cost, 4)
            else:
                out["llm"]["usd_per_video_hour"] = "set PRICE_IN_PER_1M / PRICE_OUT_PER_1M in .env"
        else:
            out["llm"] = {"status": "pending: run `make precompute` to measure real token usage and latency"}
    return out


if __name__ == "__main__":
    import json
    print(json.dumps(run_benchmark(), indent=2))
