"""The pipeline: run videos through gate -> perception -> tracker -> rules.

Telemetry samples and frames are merged in time order:
  telemetry sample -> telemetry rules (battery, altitude, geofence, GPS, gaps)
  frame            -> zone resolver -> keyframe gate -> perception (or inherit)
                      -> entity tracker -> vision rules
Switches exist for the experiments: gate on/off, stateless tracker, zone grounding on/off.
"""
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Optional

from .entity_tracker import EntityTracker
from .gate_and_zone import KeyframeGate, ZoneResolver, ZoneResult, drone_position
from .perception import Perceiver
from .rules_engine import RulesEngine
from .schemas import Perception, Video, category

MAX_TELEMETRY_AGE_S = 6


def ops_day_of(ts) -> str:
    """Operations day runs 06:00 -> 06:00, so 00:01 belongs to the previous date."""
    return (ts - timedelta(hours=6)).strftime("%Y-%m-%d")


@dataclass
class RunResult:
    frames: list = field(default_factory=list)        # dict rows
    detections: list = field(default_factory=list)
    events: list = field(default_factory=list)
    alerts: list = field(default_factory=list)        # Alert objects
    tracker: Optional[EntityTracker] = None
    gate_stats: dict = field(default_factory=dict)
    perceiver: Optional[Perceiver] = None
    engine: Optional[RulesEngine] = None


def run(videos: list[Video], perceiver: Perceiver, baseline=None, feedback=None, gate_enabled=True,
        stateless=False, zone_grounding=True, tracker=None, engine=None, id_prefix="") -> RunResult:
    tracker = tracker or EntityTracker(stateless=stateless, id_prefix=id_prefix)
    engine = engine or RulesEngine(baseline=baseline, feedback=feedback)
    gate = KeyframeGate(enabled=gate_enabled)
    res = RunResult(tracker=tracker, perceiver=perceiver, engine=engine)

    for video in sorted(videos, key=lambda v: v.start):
        resolver = ZoneResolver()
        items = [(t.ts, 0, t) for t in video.telemetry] + [(f.ts, 1, f) for f in video.frames]
        items.sort(key=lambda x: (x[0], x[1]))
        prev_tel = None
        last_perception: Optional[Perception] = None
        last_key_id = None
        pending_evidence = []
        for ts, kind, item in items:
            if kind == 0:                                           # ---- telemetry sample
                new = engine.on_telemetry(item, prev_tel, video.video_id)
                res.alerts += new
                pending_evidence += new                  # cite the next frame as evidence
                prev_tel = item
                continue
            frame = item                                            # ---- video frame
            tel = prev_tel if prev_tel and (ts - prev_tel.ts).total_seconds() <= MAX_TELEMETRY_AGE_S else None
            if tel is None and prev_tel is not None:
                res.alerts += engine.check_gap(ts, prev_tel.ts, video.video_id)
            zr = resolver.resolve(tel) if zone_grounding else ZoneResult(None, "vision_only")
            reasons = gate.check(frame, zr.zone, tel)
            if reasons or last_perception is None:
                perception, backend = perceiver.perceive(frame)
                last_perception, last_key_id, inherited = perception, frame.frame_id, None
            else:
                perception, backend, inherited = last_perception, "inherited", last_key_id
            zone, method = zr.zone, zr.method
            if not zone_grounding:
                hint = perception.location_hint
                zone = hint if hint and hint != "unknown" else None
            seen = []
            for obj in perception.objects:
                entity, events = tracker.update(ts, obj, zone, frame.frame_id)
                seen.append((entity, obj))
                res.detections.append({
                    "frame_id": frame.frame_id, "video_id": video.video_id, "ts": ts.isoformat(),
                    "ops_day": ops_day_of(ts), "hour": ts.hour, "type": obj.type, "category": category(obj.type),
                    "colour": obj.colour, "make": obj.make, "count": obj.count, "activity": obj.activity,
                    "confidence": obj.confidence, "zone": zone, "entity_id": entity.entity_id})
                for etype, msg in events:
                    res.events.append({"ts": ts.isoformat(), "video_id": video.video_id,
                                       "frame_id": frame.frame_id, "entity_id": entity.entity_id,
                                       "event_type": etype, "zone": zone, "message": msg})
            res.alerts += engine.on_frame(ts, video.video_id, frame.frame_id, zone, method, perception, seen)
            for a in pending_evidence:
                a.trace["evidence_frame_ids"] = a.trace["evidence_frame_ids"] or [frame.frame_id]
            pending_evidence = []
            pos = drone_position(tel) if tel else None
            res.frames.append({
                "frame_id": frame.frame_id, "video_id": video.video_id, "ts": ts.isoformat(),
                "ops_day": ops_day_of(ts), "source": frame.source, "raw_text": frame.text,
                "image_path": frame.image_path, "caption": perception.caption,
                "objects_json": perception.model_dump_json(include={"objects"}),
                "location_hint": perception.location_hint, "zone": zone, "zone_method": method,
                "is_keyframe": int(bool(reasons)), "gate_reasons": ",".join(reasons),
                "inherited_from": inherited, "backend": backend,
                "drone_x": pos[0] if pos else None, "drone_y": pos[1] if pos else None,
                "footprint_x": zr.point[0] if zr.point else None, "footprint_y": zr.point[1] if zr.point else None,
                "battery": tel.battery if tel else None, "alt": tel.alt if tel else None,
                "gps_ok": int(tel.gps_ok) if tel else None,
                "truth_json": "[" + ",".join(o.model_dump_json() for o in frame.truth) + "]"})
    res.gate_stats = gate.stats.as_dict()
    return res
