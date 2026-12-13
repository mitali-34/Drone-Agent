"""Site-level memory for one operations day.

Every detection is matched to an "entity" (a specific person, vehicle or animal).
Vehicles: a different known colour or make is never a match. Seen within the
last 60 s in the same/neighbouring zone = the same vehicle (continuous track).
Otherwise (re-identification after a gap) a score from 0 to 1:
    type 0.15 (0.08 if one side is the generic "vehicle")
    colour 0.30 (0.10 if either is unknown)
    make 0.25 (0.10 if either is unknown)
    zone continuity 0.15 (same or neighbouring zone, or a zone it visited today)
    time 0.15 (seen within the last 60 s)
>= 0.80 -> same entity.  0.50-0.80 -> new entity with a "possibly same" link.
People without a face/plate can't be re-identified hours later, so a person only
matches someone seen within the last 2 minutes.

Visits: if an entity reappears after more than ABSENCE_S seconds it is a new visit.
Dwell: time since the entity arrived in its current zone. Skipped frames also
update dwell because they still carry the inherited detections.
"""
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from .config import site, zone_label
from .schemas import DetectedObject, category

SAME_THRESHOLD = 0.80
POSSIBLE_THRESHOLD = 0.50
ABSENCE_S = 300
PERSON_WINDOW_S = 120


@dataclass
class Visit:
    start: datetime
    end: datetime
    zones: list = field(default_factory=list)


@dataclass
class Entity:
    entity_id: str
    type: str
    category: str
    colour: str
    make: str
    count: int
    first_seen: datetime
    last_seen: datetime
    zone: Optional[str]
    zone_since: datetime
    visits: list = field(default_factory=list)
    possible_same: list = field(default_factory=list)   # [(entity_id, score)]
    frame_ids: list = field(default_factory=list)
    activity: str = "unknown"

    @property
    def label(self) -> str:
        parts = []
        if self.count > 1:
            parts.append(str(self.count))
        if self.colour != "unknown":
            parts.append(self.colour)
        if self.make != "unknown":
            parts.append(self.make)
        noun = {"truck": "F150" if self.make == "Ford" else "truck"}.get(self.type, self.type)
        if self.type == "person":
            who = "Person" if self.count == 1 else f"{self.count} people"
            return f"{who} in {self.colour}" if self.colour != "unknown" else who
        if self.count > 1:
            noun += "s" if not noun.endswith("s") else ""
        text = " ".join(parts + [noun])
        return text[0].upper() + text[1:]

    def dwell_in_zone_s(self, now: datetime) -> float:
        return max((now - self.zone_since).total_seconds(), 0.0)

    def visit_dwell_s(self) -> float:
        v = self.visits[-1]
        return max((v.end - v.start).total_seconds(), 0.0)

    def signature(self) -> str:
        return f"{self.type}|{self.colour}|{self.make}"


def adjacent(a: Optional[str], b: Optional[str]) -> bool:
    if not a or not b:
        return False
    return a == b or b in site()["adjacency"].get(a, [])


def match_score(e: Entity, obj: DetectedObject, zone: Optional[str], ts: datetime) -> float:
    if e.category != category(obj.type):
        return 0.0
    gap = (ts - e.last_seen).total_seconds()
    if e.category in ("person", "animal"):
        if abs(gap) > PERSON_WINDOW_S:
            return 0.0
        if "unknown" not in (e.colour, obj.colour) and e.colour != obj.colour:
            return 0.0
        return 0.9 if adjacent(e.zone, zone) or zone is None else 0.6
    conflict = (("unknown" not in (e.colour, obj.colour) and e.colour != obj.colour)
                or ("unknown" not in (e.make, obj.make) and e.make != obj.make))
    if conflict:
        return 0.0                                  # different colour or make = different vehicle
    if abs(gap) <= 60 and (adjacent(e.zone, zone) or zone is None):
        return 0.95                                 # continuous track: same thing, still in view
    score = 0.0
    if e.type == obj.type:
        score += 0.15
    elif "vehicle" in (e.type, obj.type):
        score += 0.08
    score += 0.10 if "unknown" in (e.colour, obj.colour) else 0.30
    score += 0.10 if "unknown" in (e.make, obj.make) else 0.25
    visited = any(zone in v.zones for v in e.visits)
    if adjacent(e.zone, zone) or zone is None or visited:
        score += 0.15
    if abs(gap) <= 60:
        score += 0.15
    return round(score, 2)


class EntityTracker:
    def __init__(self, stateless=False, id_prefix=""):
        self.entities: dict[str, Entity] = {}
        self.id_prefix = id_prefix          # "H-" for history days so IDs never clash
        self.stateless = stateless          # experiment (a): forget everything every frame
        self._n = 0

    def _new_id(self, cat: str) -> str:
        self._n += 1
        return f"{self.id_prefix}{cat[0].upper()}{self._n:03d}"

    def update(self, ts: datetime, obj: DetectedObject, zone: Optional[str], frame_id: str):
        """Returns (entity, events) where events are log lines like
        'Blue Ford F150 spotted at garage, 12:00'."""
        if self.stateless:
            self.entities = {}
        cat = category(obj.type)
        best, best_score, maybes = None, 0.0, []
        for e in self.entities.values():
            s = match_score(e, obj, zone, ts)
            if s >= SAME_THRESHOLD and s > best_score:
                best, best_score = e, s
            elif s >= POSSIBLE_THRESHOLD:
                maybes.append((e.entity_id, s))
        events = []
        if best is None:
            e = Entity(entity_id=self._new_id(cat), type=obj.type, category=cat, colour=obj.colour,
                       make=obj.make, count=obj.count, first_seen=ts, last_seen=ts, zone=zone,
                       zone_since=ts, visits=[Visit(ts, ts, [zone])], possible_same=maybes,
                       activity=obj.activity)
            self.entities[e.entity_id] = e
            events.append(("spotted", f"{e.label} spotted at {zone_label(zone)}, {ts:%H:%M}"))
            if maybes:
                events.append(("possibly_same", f"{e.label} may be the same as "
                               + ", ".join(f"{i} ({s:.2f})" for i, s in maybes)))
        else:
            e = best
            gap = (ts - e.last_seen).total_seconds()
            # fill in attributes we learn later (e.g. make becomes visible)
            if e.colour == "unknown" and obj.colour != "unknown":
                e.colour = obj.colour
            if e.make == "unknown" and obj.make != "unknown":
                e.make = obj.make
            if e.type == "vehicle" and obj.type != "vehicle":
                e.type = obj.type
            e.count = max(e.count, obj.count)
            e.activity = obj.activity
            if gap > ABSENCE_S:
                e.visits.append(Visit(ts, ts, [zone]))
                e.zone, e.zone_since = zone, ts
                events.append(("re_entered", f"{e.label} back at {zone_label(zone)}, {ts:%H:%M} "
                                             f"(visit {len(e.visits)} today)"))
            elif zone != e.zone and zone is not None:
                e.zone, e.zone_since = zone, ts
                e.visits[-1].zones.append(zone)
                events.append(("moved", f"{e.label} spotted at {zone_label(zone)}, {ts:%H:%M}"))
            if ts > e.last_seen:                       # late frames never shrink dwell
                e.last_seen = ts
                e.visits[-1].end = ts
        e.frame_ids.append(frame_id)
        return e, events
