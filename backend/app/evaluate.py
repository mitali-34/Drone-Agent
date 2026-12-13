"""Evaluation: precision/recall on alerts, perception accuracy, experiments, red-team.

An expected alert is matched by an actual alert with the same rule, same zone
(if the expectation names one) and a timestamp inside [after, before].
Unmatched actual alerts are false positives.

Experiments (all on the same 9 scenarios, prior-day baseline):
  (a) stateful vs stateless tracker      (b) zone grounding on vs off
  (c) keyframe gate on vs off            (d) prompt v1 vs v2   (e) small vs large model
(d) and (e) need OpenAI results in the perception cache (make precompute). Until
then they show as "pending" with the cache coverage, never made-up numbers.
"""
import json
import time
from collections import Counter

from . import config
from .baseline import Baseline
from .database import perception_cache
from .perception import Perceiver
from .pipeline import run
from .redteam import redteam_cases
from .scenarios import all_scenarios, clip_video
from .schemas import category

OPS_START = "2026-12-12T06:00:00"


def match(alerts, expected, must_not=()):
    used, tp, fn = set(), [], []
    for ex in expected:
        hit = next((a for a in alerts if a.alert_id not in used and a.rule_id == ex.rule_id
                    and (ex.zone is None or a.zone == ex.zone) and ex.after <= a.ts <= ex.before), None)
        if hit:
            used.add(hit.alert_id)
            tp.append(hit)
        else:
            fn.append(ex)
    fp = [a for a in alerts if a.alert_id not in used]
    bad = [a for a in alerts if a.rule_id in must_not]
    return tp, fp, fn, bad


def run_scenarios(conn, scenarios, perceiver_factory, **switches):
    """Run each scenario on its own (fresh memory) and score it."""
    baseline = Baseline(conn, OPS_START)
    rows, tot = [], Counter()
    for sc in scenarios:
        res = run(sc.videos, perceiver_factory(), baseline=baseline, **switches)
        tp, fp, fn, bad = match(res.alerts, sc.expected, sc.must_not)
        tot.update(tp=len(tp), fp=len(fp), fn=len(fn))
        rows.append({"scenario": sc.scenario_id, "title": sc.title, "description": sc.description,
                     "expected": [f"{e.rule_id}@{e.zone or '-'}" for e in sc.expected],
                     "fired": [f"{a.rule_id}@{a.zone or '-'} {a.ts:%H:%M:%S}" for a in res.alerts],
                     "missed": [f"{e.rule_id}@{e.zone or '-'} ({e.after:%H:%M:%S}-{e.before:%H:%M:%S})" for e in fn],
                     "false_positives": [f"{a.rule_id}@{a.zone or '-'} {a.ts:%H:%M:%S}: {a.message}" for a in fp],
                     "must_not_violations": [a.rule_id for a in bad],
                     "pass": not fn and not fp, "gate": res.gate_stats, "calls": dict(res.perceiver.calls)})
    p = tot["tp"] / (tot["tp"] + tot["fp"]) if tot["tp"] + tot["fp"] else 1.0
    r = tot["tp"] / (tot["tp"] + tot["fn"]) if tot["tp"] + tot["fn"] else 1.0
    return {"precision": round(p, 3), "recall": round(r, 3), "tp": tot["tp"], "fp": tot["fp"], "fn": tot["fn"],
            "passed": sum(x["pass"] for x in rows), "total": len(rows), "rows": rows}


# ------------------------------------------------------------------ perception accuracy
def perception_accuracy(frames, perceiver) -> dict:
    """Compare perception output with ground truth on unique frames."""
    seen, stats = set(), Counter()
    for f in frames:
        key = f.text if f.source == "scripted" else f.image_path
        if key in seen or (f.source == "clip" and not f.truth and not f.text):
            continue
        seen.add(key)
        pred, _ = perceiver.perceive(f)
        truth = {category(o.type): o for o in f.truth}
        got = {category(o.type): o for o in pred.objects}
        stats["frames"] += 1
        stats["truth_objects"] += len(truth)
        stats["pred_objects"] += len(got)
        for cat, t in truth.items():
            g = got.get(cat)
            if not g:
                continue
            stats["matched"] += 1
            if t.colour != "unknown":
                stats["colour_total"] += 1
                stats["colour_ok"] += int(g.colour == t.colour)
            if t.make != "unknown":
                stats["make_total"] += 1
                stats["make_ok"] += int(g.make.lower() == t.make.lower())
            stats["count_ok"] += int(g.count == t.count)
        stats["hallucinated"] += len(set(got) - set(truth))
    div = lambda a, b: round(stats[a] / stats[b], 3) if stats[b] else None
    return {"frames": stats["frames"], "object_recall": div("matched", "truth_objects"),
            "object_precision": div("matched", "pred_objects"), "colour_acc": div("colour_ok", "colour_total"),
            "make_acc": div("make_ok", "make_total"), "count_acc": div("count_ok", "matched"),
            "hallucinated_objects": stats["hallucinated"], "backends": dict(perceiver.calls)}


def _llm_row(conn, frames, model, prompt_version):
    p = Perceiver(cache=perception_cache(conn), model=model, prompt_version=prompt_version, allow_live=False)
    acc = perception_accuracy(frames, p)
    hits = acc["backends"].get("openai-cached", 0)
    total = acc["frames"]
    tokens = p.tokens_in + p.tokens_out
    lat = sorted(p.latencies_ms)
    row = {"model": model, "prompt": prompt_version, "coverage": f"{hits}/{total}"}
    if hits < total:
        row["status"] = "pending: run `make precompute` with OPENAI_API_KEY"
        return row
    row.update(acc)
    row.update({"status": "measured", "tokens_per_frame": round(tokens / total, 1),
                "latency_p50_ms": lat[len(lat) // 2] if lat else None})
    return row


# ------------------------------------------------------------------ everything
def run_all(conn) -> dict:
    t0 = time.perf_counter()
    scs = all_scenarios()
    fallback = lambda: Perceiver(force_fallback=True)
    cached = lambda: Perceiver(cache=perception_cache(conn), allow_live=False)

    main = run_scenarios(conn, scs, cached)
    experiments = {
        "a_memory": [
            {"variant": "stateful (site memory)", **_short(main)},
            {"variant": "stateless (no memory)", **_short(run_scenarios(conn, scs, cached, stateless=True))}],
        "b_zone_grounding": [
            {"variant": "zones from telemetry footprint", **_short(main)},
            {"variant": "zones from frame text only", **_short(run_scenarios(conn, scs, cached, zone_grounding=False))}],
        "c_gate": [],
    }
    for enabled in (True, False):
        r = run_scenarios(conn, scs, cached, gate_enabled=enabled)
        frames = sum(x["gate"]["total"] for x in r["rows"])
        keys = sum(x["gate"]["keyframes"] for x in r["rows"])
        experiments["c_gate"].append({"variant": "gate on" if enabled else "gate off", **_short(r),
                                      "frames": frames, "perception_calls": keys,
                                      "calls_saved_pct": round(100 * (1 - keys / frames), 1) if frames else 0})

    # perception accuracy on the scripted frames + clip
    frames = [f for sc in scs for v in sc.videos for f in v.frames] + clip_video().frames
    experiments["d_e_perception"] = [
        {"model": "keyword parser + OpenCV blobs (offline fallback)", "prompt": "-", "status": "measured",
         **perception_accuracy(frames, Perceiver(force_fallback=True))},
        _llm_row(conn, frames, config.VISION_MODEL, "v1"),
        _llm_row(conn, frames, config.VISION_MODEL, "v2"),
        _llm_row(conn, frames, config.VISION_MODEL_LARGE, "v1"),
    ]

    # red-team: current code vs the frozen "before fixes" snapshot
    rt = run_scenarios(conn, redteam_cases(), fallback)
    before_path = config.DATA_DIR / "redteam_before.json"
    before = json.loads(before_path.read_text()) if before_path.exists() else None
    (config.DATA_DIR / "redteam_after.json").write_text(json.dumps(rt, indent=2, default=str))

    failures = [{"kind": "scenario", **{k: x[k] for k in ("scenario", "title", "missed", "false_positives")}}
                for x in main["rows"] if not x["pass"]]
    failures += [{"kind": "redteam", **{k: x[k] for k in ("scenario", "title", "description", "missed",
                                                          "false_positives")},
                  "analysis": REDTEAM_NOTES.get(x["scenario"], "")} for x in rt["rows"] if not x["pass"]]
    (config.DATA_DIR / "failures.json").write_text(json.dumps(failures, indent=2))
    return {"main": main, "experiments": experiments, "redteam": {"before": before, "after": rt},
            "failures": failures, "known_limits": KNOWN_LIMITS, "seconds": round(time.perf_counter() - t0, 2)}


def _short(r):
    return {k: r[k] for k in ("precision", "recall", "tp", "fp", "fn", "passed", "total")}


# Honest notes for red-team cases that still fail after fixes (filled in after the runs).
REDTEAM_NOTES: dict = {}

KNOWN_LIMITS = [
    "Scenarios and rules were written in the same AI session, so the 9 core scenarios partly test the agent "
    "against its own assumptions. The red-team set exists to break that loop.",
    "The offline parser reads English templates; it is a fallback, not a vision model. Real video quality "
    "depends on the OpenAI vision model (experiments d and e).",
    "People are only re-identified within 2 minutes (no face or plate recognition), so a person who leaves "
    "and comes back counts as a new person.",
    "Zone mapping assumes flat ground and an accurate gimbal; hills, buildings and lens distortion are ignored.",
]
