"""Rules engine: decides which alerts fire. Thresholds live in config/rules.yaml.

Every alert carries a trace (rule, facts evaluated, thresholds, evidence frames,
why) so an operator can see exactly why it fired. Duplicates are stopped by a
cooldown per (rule, entity, zone). Operator "false positive" marks are remembered:
a matching alert later is downgraded to INFO and says so.
"""
from collections import defaultdict
from datetime import datetime, time
from typing import Optional

from .config import rules as rules_cfg, site, zone_label
from .entity_tracker import adjacent
from .gate_and_zone import inside_geofence
from .schemas import Alert, Telemetry


def parse_hhmm(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def in_window(t: time, start: str, end: str) -> bool:
    """True if t is inside [start, end). Handles windows that wrap past midnight."""
    a, b = parse_hhmm(start), parse_hhmm(end)
    return a <= t < b if a <= b else (t >= a or t < b)


def is_after_hours(ts: datetime) -> bool:
    w = site()["after_hours"]
    return in_window(ts.time(), w["start"], w["end"])


def is_business_hours(ts: datetime) -> bool:
    w = site()["business_hours"]
    return in_window(ts.time(), w["start"], w["end"])


class RulesEngine:
    def __init__(self, baseline=None, feedback: Optional[set] = None):
        self.cfg = rules_cfg()
        self.baseline = baseline
        self.feedback = feedback or set()            # {(rule_id, signature, zone)} marked FALSE_POSITIVE
        self.last_fired: dict = {}
        self.fired_for_entity = defaultdict(set)
        self.alerts: list[Alert] = []
        self.battery_now: Optional[float] = None
        self.zone_last_alert: dict = {}               # zone -> time of the last alert there
        self._n = 0

    # ------------------------------------------------------------ helpers
    def _emit(self, rule_id, ts, video_id, message, facts, evidence, entity=None, zone=None,
              severity=None, extra_action="", dedup_key=None) -> Optional[Alert]:
        cfg = self.cfg[rule_id]
        key = dedup_key or (rule_id, entity.entity_id if entity else "drone", zone)
        last = self.last_fired.get(key)
        if last is not None and abs((ts - last).total_seconds()) < cfg.get("cooldown_s", 600):
            return None                                       # duplicate inside cooldown
        self.last_fired[key] = ts
        severity = severity or cfg["severity"]
        note = None
        if entity and (rule_id, entity.signature(), zone) in self.feedback:
            severity, note = "INFO", "An operator marked a matching alert as a false positive earlier."
        self._n += 1
        thresholds = {k: v for k, v in cfg.items() if k not in ("action", "why", "applies_to")}
        alert = Alert(
            alert_id=f"A{self._n:04d}", ts=ts, video_id=video_id, rule_id=rule_id, severity=severity,
            entity_id=entity.entity_id if entity else None, zone=zone, message=message,
            recommended_action=(cfg["action"] + (" " + extra_action if extra_action else "")).strip(),
            trace={"rule": rule_id, "facts": facts, "thresholds": thresholds,
                   "evidence_frame_ids": evidence, "why": cfg["why"], "operator_memory": note,
                   "decided_by": "rules engine (deterministic), not the LLM"})
        self.alerts.append(alert)
        if zone:
            self.zone_last_alert[zone] = ts
        if entity:
            self.fired_for_entity[entity.entity_id].add(rule_id)
        return alert

    # ------------------------------------------------------------ telemetry rules
    def on_telemetry(self, t: Telemetry, prev: Optional[Telemetry], video_id: str):
        c, out = self.cfg, []
        self.battery_now = t.battery
        facts = {"battery_pct": t.battery, "alt_m": t.alt, "gps_ok": t.gps_ok, "ts": t.ts.isoformat()}
        if t.battery < c["battery_critical"]["threshold_pct"]:
            out.append(self._emit("battery_critical", t.ts, video_id,
                                  f"Drone battery critical: {t.battery:.1f}% at {t.ts:%H:%M}", facts, []))
        elif t.battery < c["battery_low"]["threshold_pct"]:
            out.append(self._emit("battery_low", t.ts, video_id,
                                  f"Drone battery low: {t.battery:.1f}% at {t.ts:%H:%M}", facts, []))
        if t.alt > site()["max_altitude_m"]:
            out.append(self._emit("altitude_breach", t.ts, video_id,
                                  f"Drone at {t.alt:.0f} m, above the {site()['max_altitude_m']} m ceiling, "
                                  f"{t.ts:%H:%M}", {**facts, "max_altitude_m": site()["max_altitude_m"]}, []))
        if inside_geofence(t) is False:
            out.append(self._emit("geofence_exit", t.ts, video_id,
                                  f"Drone left the geofence at {t.ts:%H:%M}", facts, []))
        if not t.gps_ok or t.lat is None:
            out.append(self._emit("gps_degraded", t.ts, video_id,
                                  f"GPS fix lost at {t.ts:%H:%M}; zones estimated from last fix", facts, []))
        if prev is not None:
            out.extend(self.check_gap(t.ts, prev.ts, video_id))
        return [a for a in out if a]

    def check_gap(self, now: datetime, last_tel_ts: Optional[datetime], video_id: str):
        if last_tel_ts is None:
            return []
        gap = (now - last_tel_ts).total_seconds()
        if gap > self.cfg["telemetry_gap"]["max_gap_s"]:
            a = self._emit("telemetry_gap", now, video_id,
                           f"No telemetry for {gap:.0f} s (since {last_tel_ts:%H:%M:%S})",
                           {"gap_s": gap, "last_telemetry": last_tel_ts.isoformat()}, [],
                           dedup_key=("telemetry_gap", video_id, last_tel_ts.isoformat()))
            return [a] if a else []
        return []

    # ------------------------------------------------------------ vision rules
    def on_frame(self, ts, video_id, frame_id, zone, zone_method, perception, seen):
        """seen = list of (entity, detected_object) updated by this frame."""
        c, out = self.cfg, []
        zones = site()["zones"]
        after_hours = is_after_hours(ts)

        # telemetry vs vision conflict: frame names a place the camera isn't pointing at
        hint = perception.location_hint
        if (hint in zones and zone_method == "footprint" and zone in zones and hint != zone
                and not adjacent(hint, zone)):
            out.append(self._emit(
                "telemetry_vision_conflict", ts, video_id,
                f"Frame says {zone_label(hint)} but camera footprint is over {zone_label(zone)}, {ts:%H:%M}",
                {"vision_location": hint, "telemetry_zone": zone, "zone_method": zone_method,
                 "caption": perception.caption}, [frame_id], zone=zone))

        for e, obj in seen:
            evidence = e.frame_ids[-5:]
            base = {"entity": e.entity_id, "label": e.label, "zone": zone, "time": ts.strftime("%H:%M:%S"),
                    "after_hours": after_hours}
            if e.category in c["restricted_zone"]["applies_to"] and zones.get(zone, {}).get("restricted"):
                sev = c["restricted_zone"]["severity_business_hours"] if is_business_hours(ts) else None
                extra = ""
                if self.battery_now is not None and self.battery_now < c["battery_low"]["threshold_pct"]:
                    extra = (f"Drone battery is {self.battery_now:.0f}%: hand over tracking to a guard "
                             f"before the drone returns to dock.")
                out.append(self._emit("restricted_zone", ts, video_id,
                                      f"{e.label} in restricted zone {zone_label(zone)}, {ts:%H:%M}",
                                      {**base, "restricted": True, "battery_pct": self.battery_now},
                                      evidence, e, zone, sev, extra))
            if e.category == "person" and after_hours:
                out.append(self._emit("after_hours_person", ts, video_id,
                                      f"{e.label} at {zone_label(zone)} after hours, {ts:%H:%M}",
                                      {**base, "after_hours_window": site()["after_hours"]}, evidence, e, zone))
            lc = c["loitering"]
            dwell = e.dwell_in_zone_s(ts)
            if (e.category == "person" and dwell >= lc["min_dwell_s"]
                    and not (self.fired_for_entity[e.entity_id] & set(lc["suppressed_by"]))):
                sev = lc["severity_after_hours"] if after_hours else lc["severity"]
                out.append(self._emit("loitering", ts, video_id,
                                      f"Person loitering at {zone_label(zone)}, {ts:%H:%M} "
                                      f"(here {int(dwell // 60)}m{int(dwell % 60):02d}s)",
                                      {**base, "dwell_s": dwell, "zone_since": e.zone_since.isoformat()},
                                      evidence, e, zone, sev))
            rv = c["repeat_vehicle"]
            if e.category == "vehicle" and len(e.visits) >= rv["min_visits"]:
                times = ", ".join(v.start.strftime("%H:%M") for v in e.visits)
                out.append(self._emit("repeat_vehicle", ts, video_id,
                                      f"{e.label} entered {len(e.visits)} times today ({times})",
                                      {**base, "visits": len(e.visits), "visit_starts": times},
                                      evidence, e, zone, dedup_key=("repeat_vehicle", e.entity_id, len(e.visits))))
        # Baseline check runs last, and only for entities (and scenes) nothing else has flagged,
        # so one incident produces one alert stream instead of a pile of near-duplicates.
        uc = c["unusual_for_time"]
        last = self.zone_last_alert.get(zone)
        scene_flagged = last is not None and abs((ts - last).total_seconds()) <= 300
        for e, obj in seen:
            evidence = e.frame_ids[-5:]
            base = {"entity": e.entity_id, "label": e.label, "zone": zone, "time": ts.strftime("%H:%M:%S"),
                    "after_hours": after_hours}
            if (self.baseline and e.category in uc["applies_to"] and zone in zones and not scene_flagged
                    and not (uc["only_if_no_other_alert"] and self.fired_for_entity[e.entity_id])):
                rarity = self.baseline.rarity(e.category, zone, ts.hour)
                if rarity >= uc["min_rarity"]:
                    seen_days = self.baseline.days_seen(e.category, zone, ts.hour)
                    out.append(self._emit("unusual_for_time", ts, video_id,
                                          f"{e.label} at {zone_label(zone)} at {ts:%H:%M}: seen at this hour on "
                                          f"{seen_days} of {self.baseline.days} prior days",
                                          {**base, "rarity": rarity, "prior_days": self.baseline.days,
                                           "days_seen": seen_days}, evidence, e, zone))
        return [a for a in out if a]
