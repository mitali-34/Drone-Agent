"""Two jobs:
1. Zone resolver: where on the property is the camera looking?
2. Keyframe gate: is this frame different enough to spend an AI call on?

ZONE ASSUMPTION (documented in DECISIONS.md): the ground is flat. The camera
looks at a point `alt / tan(|pitch|)` metres in front of the drone, along the
gimbal yaw. Pitch is clamped to at most -5 degrees so a camera pointing at the
horizon (or up) never projects to infinity. If GPS is missing we keep the last
known zone and mark it as a guess.
"""
import difflib
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

import numpy as np

from .config import site
from .schemas import Telemetry

M_PER_DEG_LAT = 111_320.0
MAX_LOOK_DISTANCE_M = 150.0


# ---------------------------------------------------------------- geometry
def to_local(lat: float, lon: float) -> tuple[float, float]:
    """GPS -> metres east/north of the site origin (fine for a few hundred metres)."""
    o = site()["origin"]
    y = (lat - o["lat"]) * M_PER_DEG_LAT
    x = (lon - o["lon"]) * M_PER_DEG_LAT * math.cos(math.radians(o["lat"]))
    return x, y


def to_gps(x: float, y: float) -> tuple[float, float]:
    o = site()["origin"]
    lat = o["lat"] + y / M_PER_DEG_LAT
    lon = o["lon"] + x / (M_PER_DEG_LAT * math.cos(math.radians(o["lat"])))
    return lat, lon


def point_in_polygon(x: float, y: float, poly: list) -> bool:
    """Ray casting: count how many edges a ray to the right crosses."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < x_cross:
                inside = not inside
    return inside


def camera_footprint(t: Telemetry) -> Optional[tuple[float, float]]:
    """Ground point at the centre of the camera view, or None without GPS."""
    if not t.gps_ok or t.lat is None or t.lon is None:
        return None
    x, y = to_local(t.lat, t.lon)
    pitch = min(t.gimbal_pitch, -5.0)                  # clamp: never at/above horizon
    distance = max(t.alt, 0.0) / math.tan(math.radians(abs(pitch)))
    distance = min(distance, MAX_LOOK_DISTANCE_M)
    yaw = math.radians(t.gimbal_yaw)                   # clockwise from north
    return x + distance * math.sin(yaw), y + distance * math.cos(yaw)


def zone_at(x: float, y: float) -> Optional[str]:
    for zone_id, z in site()["zones"].items():
        if point_in_polygon(x, y, z["polygon"]):
            return zone_id
    return None


def drone_position(t: Telemetry) -> Optional[tuple[float, float]]:
    if not t.gps_ok or t.lat is None or t.lon is None:
        return None
    return to_local(t.lat, t.lon)


def inside_geofence(t: Telemetry) -> Optional[bool]:
    pos = drone_position(t)
    if pos is None:
        return None
    return point_in_polygon(pos[0], pos[1], site()["geofence"])


@dataclass
class ZoneResult:
    zone: Optional[str]
    method: str          # "footprint", "last_known", "no_telemetry", "vision_only"
    point: Optional[tuple[float, float]] = None


class ZoneResolver:
    def __init__(self):
        self.last_zone: Optional[str] = None

    def resolve(self, t: Optional[Telemetry]) -> ZoneResult:
        if t is None:
            return ZoneResult(self.last_zone, "no_telemetry")
        point = camera_footprint(t)
        if point is None:
            return ZoneResult(self.last_zone, "last_known")
        zone = zone_at(*point) or "outside"
        self.last_zone = zone
        return ZoneResult(zone, "footprint", point)


# ---------------------------------------------------------------- keyframe gate
@dataclass
class GateStats:
    total: int = 0
    keyframes: int = 0
    skipped: int = 0
    reasons: dict = field(default_factory=dict)

    def as_dict(self):
        pct = round(100 * self.skipped / self.total, 1) if self.total else 0.0
        return {"total": self.total, "keyframes": self.keyframes,
                "skipped": self.skipped, "skipped_pct": pct, "reasons": self.reasons}


def image_signature(path: str) -> np.ndarray:
    """A tiny 64x36 colour thumbnail; comparing thumbnails is cheap."""
    import cv2
    img = cv2.imread(path)
    return cv2.resize(img, (64, 36), interpolation=cv2.INTER_AREA).astype(np.float32)


def changed_fraction(a: np.ndarray, b: np.ndarray, pixel_delta: float = 25.0) -> float:
    """Share of thumbnail pixels whose colour changed by more than pixel_delta.
    The top 4 rows are ignored: that is where on-screen overlays (clock, telemetry text) live,
    and a ticking clock would otherwise make every frame look 'new'."""
    return float(np.mean(np.abs(a[4:] - b[4:]).max(axis=2) > pixel_delta))


class KeyframeGate:
    """A frame becomes a keyframe if ANY of these is true:
    - content changed (text differs, or pixels differ) from the last keyframe
    - the camera moved to another zone
    - a telemetry event happened (GPS lost/back, battery crossed 20% or 10%, gap ended)
    - heartbeat: too long since the last keyframe
    Skipped frames are still stored and inherit the last keyframe's description.
    """

    def __init__(self, enabled=True, text_threshold=0.85, pixel_threshold=0.003,
                 heartbeat_s=60):
        self.enabled = enabled
        self.text_threshold = text_threshold
        self.pixel_threshold = pixel_threshold
        self.heartbeat_s = heartbeat_s
        self.stats = GateStats()
        self.last_text = None
        self.last_sig = None
        self.last_zone = None
        self.last_ts: Optional[datetime] = None
        self.last_tel: Optional[Telemetry] = None

    def _telemetry_event(self, t: Optional[Telemetry]) -> bool:
        prev, self.last_tel = self.last_tel, t
        if prev is None and t is None:
            return False
        if prev is None or t is None:          # a telemetry gap started or ended
            return self.last_ts is not None
        if prev.gps_ok != t.gps_ok:
            return True
        for limit in (20, 10):
            if prev.battery >= limit > t.battery:
                return True
        return False

    def check(self, frame, zone: Optional[str], t: Optional[Telemetry]) -> list[str]:
        """Returns the reasons this frame is a keyframe (empty list = skip it)."""
        self.stats.total += 1
        reasons = []
        tel_event = self._telemetry_event(t)
        if not self.enabled:
            reasons.append("gate_off")
        elif self.last_ts is None:
            reasons.append("first_frame")
        else:
            if frame.source == "scripted":
                ratio = difflib.SequenceMatcher(None, self.last_text or "", frame.text or "").ratio()
                if ratio < self.text_threshold:
                    reasons.append("content_change")
            else:
                sig = image_signature(frame.image_path)
                if self.last_sig is None or changed_fraction(sig, self.last_sig) > self.pixel_threshold:
                    reasons.append("pixel_change")
            if zone != self.last_zone:
                reasons.append("zone_change")
            if tel_event:
                reasons.append("telemetry_event")
            if (frame.ts - self.last_ts).total_seconds() >= self.heartbeat_s:
                reasons.append("heartbeat")

        if reasons:
            self.stats.keyframes += 1
            for r in reasons:
                self.stats.reasons[r] = self.stats.reasons.get(r, 0) + 1
            self.last_text = frame.text
            if frame.source == "clip":
                self.last_sig = image_signature(frame.image_path)
            self.last_zone = zone
            self.last_ts = frame.ts
        else:
            self.stats.skipped += 1
        return reasons
