"""Data shapes used everywhere. Pydantic checks every field for us."""
from datetime import datetime
from typing import Literal, Optional

from pydantic import BaseModel, Field

ObjectType = Literal["person", "car", "truck", "van", "vehicle", "motorcycle",
                     "bicycle", "animal", "unknown"]
Severity = Literal["INFO", "WARN", "HIGH", "CRITICAL"]
SEVERITY_RANK = {"INFO": 0, "WARN": 1, "HIGH": 2, "CRITICAL": 3}

VEHICLE_TYPES = {"car", "truck", "van", "vehicle", "motorcycle"}


def category(obj_type: str) -> str:
    """Group object types into the categories the rules care about."""
    if obj_type == "person":
        return "person"
    if obj_type in VEHICLE_TYPES:
        return "vehicle"
    if obj_type == "animal":
        return "animal"
    return "other"


class Telemetry(BaseModel):
    ts: datetime
    lat: Optional[float]           # None when GPS drops out
    lon: Optional[float]
    alt: float                     # metres above ground
    gimbal_pitch: float            # degrees, -90 = straight down, 0 = horizon
    gimbal_yaw: float              # degrees clockwise from north
    battery: float                 # percent
    gps_ok: bool


# --- What perception returns for one frame (this is the Structured Outputs schema) ---
class DetectedObject(BaseModel):
    type: ObjectType
    colour: str = Field(description="main colour, or 'unknown'")
    make: str = Field(description="vehicle make such as Ford, or 'unknown'")
    count: int = Field(description="how many of this object")
    activity: str = Field(description="what it is doing, e.g. standing, driving, parked")
    confidence: float = Field(description="0 to 1")


class Perception(BaseModel):
    objects: list[DetectedObject]
    caption: str = Field(description="one plain sentence describing the frame")
    location_hint: str = Field(description="place named or visible in the frame "
                                           "(gate, garage, ...) or 'unknown'")


class Frame(BaseModel):
    frame_id: str
    video_id: str
    ts: datetime
    source: Literal["scripted", "clip"]
    text: Optional[str] = None          # scripted frames: the text description
    image_path: Optional[str] = None    # clip frames: path to the JPEG
    truth: list[DetectedObject] = []    # ground truth objects (for scoring perception)


class Video(BaseModel):
    video_id: str
    scenario_id: str
    title: str
    start: datetime
    frames: list[Frame]
    telemetry: list[Telemetry]


class ExpectedAlert(BaseModel):
    rule_id: str
    zone: Optional[str] = None
    after: datetime          # alert must fire inside [after, before]
    before: datetime


class Scenario(BaseModel):
    scenario_id: str
    title: str
    description: str
    videos: list[Video]
    expected: list[ExpectedAlert]
    must_not: list[str] = []      # rules that must NOT fire (used by red-team cases)


class Alert(BaseModel):
    alert_id: str
    ts: datetime
    video_id: str
    rule_id: str
    severity: Severity
    entity_id: Optional[str]
    zone: Optional[str]
    message: str
    recommended_action: str
    trace: dict              # rule, facts evaluated, evidence frames, why
    operator_status: Literal["OPEN", "CONFIRMED", "FALSE_POSITIVE"] = "OPEN"
