"""Scenario generator: scripted frames + telemetry + the alerts we EXPECT.

Every scenario is one or more "videos" (patrol flights). A scripted frame is a
text description like the assignment's "Frame 1: blue truck at gate", plus the
ground-truth objects so we can score perception later.

The operations day runs from 2026-12-12 06:00 to 2026-12-13 06:00 (site-local),
so the midnight loiterer crosses 23:59 -> 00:00 inside one day.
Three earlier "normal" days (Dec 9-11) feed the baseline.
"""
import math
from datetime import datetime, timedelta

from .config import CLIP_PATH, FRAMES_DIR, SYNTHETIC_CLIP_PATH, site
from .gate_and_zone import to_gps
from .schemas import DetectedObject, ExpectedAlert, Frame, Scenario, Telemetry, Video

OPS_DAY = datetime(2026, 12, 12)
PRIOR_DAYS = [datetime(2026, 12, 9), datetime(2026, 12, 10), datetime(2026, 12, 11)]


def T(day: datetime, hhmmss: str, next_day=False) -> datetime:
    h, m, s = (int(x) for x in hhmmss.split(":"))
    d = day + timedelta(days=1) if next_day else day
    return d.replace(hour=h, minute=m, second=s)


def O(type_, colour="unknown", make="unknown", count=1, activity="unknown") -> DetectedObject:
    return DetectedObject(type=type_, colour=colour, make=make, count=count,
                          activity=activity, confidence=1.0)


def zone_center(zone_id: str) -> tuple[float, float]:
    poly = site()["zones"][zone_id]["polygon"]
    return sum(p[0] for p in poly) / len(poly), sum(p[1] for p in poly) / len(poly)


def aim_at(zone_id: str, ts: datetime, battery: float, alt=40.0, pitch=-45.0) -> Telemetry:
    """Telemetry for a drone hovering so its camera footprint lands on the zone centre."""
    cx, cy = zone_center(zone_id)
    distance = alt / math.tan(math.radians(abs(pitch)))
    lat, lon = to_gps(cx, cy - distance)          # stand south of the target, look north
    return Telemetry(ts=ts, lat=lat, lon=lon, alt=alt, gimbal_pitch=pitch, gimbal_yaw=0.0,
                     battery=round(battery, 1), gps_ok=True)


class VideoBuilder:
    """Build a patrol video segment by segment: hold(seconds, text, truth, zone)."""

    def __init__(self, video_id, scenario_id, title, start, battery=95.0, drain=0.01,
                 cadence=10, tel_every=5):
        self.video_id, self.scenario_id, self.title = video_id, scenario_id, title
        self.start, self.t = start, start
        self.battery0, self.drain = battery, drain
        self.cadence, self.tel_every = cadence, tel_every
        self.frames: list[Frame] = []
        self.segments = []     # (start, end, zone)

    def hold(self, seconds, text, truth, zone):
        seg_start = self.t
        for _ in range(int(seconds // self.cadence)):
            n = len(self.frames) + 1
            self.frames.append(Frame(frame_id=f"{self.video_id}-F{n:03d}", video_id=self.video_id,
                                     ts=self.t, source="scripted", text=text, truth=truth))
            self.t += timedelta(seconds=self.cadence)
        self.segments.append((seg_start, self.t, zone))
        return self

    def battery_at(self, ts):
        return self.battery0 - self.drain * (ts - self.start).total_seconds()

    def build(self, override=None) -> Video:
        """override(ts, telemetry) may edit a sample or return None to drop it (a gap)."""
        tel = []
        ts = self.start
        while ts < self.t:
            zone = next(z for s, e, z in self.segments if s <= ts < e)
            sample = aim_at(zone, ts, self.battery_at(ts))
            if override:
                sample = override(ts, sample)
            if sample is not None:
                tel.append(sample)
            ts += timedelta(seconds=self.tel_every)
        return Video(video_id=self.video_id, scenario_id=self.scenario_id, title=self.title,
                     start=self.start, frames=self.frames, telemetry=tel)


def EA(rule, zone, after, before):
    return ExpectedAlert(rule_id=rule, zone=zone, after=after, before=before)


# the 9 scenarios
def s1_midnight_loiterer() -> Scenario:
    d = OPS_DAY
    v = (VideoBuilder("V01", "S1", "Night patrol: main gate", T(d, "23:58:00"), battery=88)
         .hold(60, "Main gate area, empty driveway, no people visible.", [], "main_gate")
         .hold(360, "A person in a black hoodie standing at the main gate, looking around.",
               [O("person", "black", activity="standing")], "main_gate")
         .hold(60, "Main gate area, nobody visible.", [], "main_gate")).build()
    return Scenario(scenario_id="S1", title="Midnight loiterer",
                    description="A person stands at the main gate from 23:59 to 00:05, crossing midnight.",
                    videos=[v], expected=[
                        EA("after_hours_person", "main_gate", T(d, "23:59:00"), T(d, "23:59:30")),
                        EA("loitering", "main_gate", T(d, "00:00:50", True), T(d, "00:01:30", True))])


def s2_f150_twice() -> Scenario:
    d = OPS_DAY
    f150 = lambda act: O("truck", "blue", "Ford", activity=act)
    v1 = (VideoBuilder("V02a", "S2", "Midday patrol: gate to garage", T(d, "11:59:00"))
          .hold(30, "Blue Ford F150 pickup entering through the main gate.", [f150("driving")], "main_gate")
          .hold(30, "Blue Ford F150 driving along the driveway.", [f150("driving")], "driveway")
          .hold(120, "Blue Ford F150 parked outside the garage, driver walking to the garage door.",
                [f150("parked"), O("person", activity="walking")], "garage")
          .hold(30, "Blue Ford F150 driving out through the main gate.", [f150("driving")], "main_gate")
          ).build()
    v2 = (VideoBuilder("V02b", "S2", "Afternoon patrol: gate to garage", T(d, "15:29:00"))
          .hold(30, "Blue Ford F150 pickup arriving at the main gate again.", [f150("driving")], "main_gate")
          .hold(30, "Blue Ford F150 on the driveway heading to the garage.", [f150("driving")], "driveway")
          .hold(60, "Blue Ford F150 parked at the garage.", [f150("parked")], "garage")).build()
    return Scenario(scenario_id="S2", title="Blue F150 enters twice",
                    description="The same blue Ford F150 visits at 11:59 and again at 15:29.",
                    videos=[v1, v2], expected=[
                        EA("repeat_vehicle", "main_gate", T(d, "15:29:00"), T(d, "15:30:00"))])


def s3_delivery_van() -> Scenario:
    d = OPS_DAY
    v = (VideoBuilder("V03", "S3", "Morning patrol: main gate", T(d, "10:14:00"))
         .hold(90, "White delivery van stopped at the main gate, driver carrying a parcel.",
               [O("van", "white", activity="parked"), O("person", activity="carrying parcel")], "main_gate")
         .hold(30, "White delivery van leaving the main gate.", [O("van", "white", activity="driving")],
               "main_gate")).build()
    return Scenario(scenario_id="S3", title="Daytime delivery van (no alert)",
                    description="A normal delivery during business hours. Nothing should fire.",
                    videos=[v], expected=[])


def s4_stray_animal() -> Scenario:
    d = OPS_DAY
    v = (VideoBuilder("V04", "S4", "Night patrol: yard", T(d, "02:09:00", True), battery=90)
         .hold(240, "A stray dog sniffing around the yard.", [O("animal", "brown", activity="sniffing")],
               "yard")).build()
    return Scenario(scenario_id="S4", title="Stray animal at night (no alert)",
                    description="A dog wanders the yard at 02:09. Animals should not raise security alerts.",
                    videos=[v], expected=[])


def s5_intruder_low_battery() -> Scenario:
    d = OPS_DAY
    vb = (VideoBuilder("V05", "S5", "Night patrol: warehouse", T(d, "01:29:00", True),
                       battery=24, drain=16 / 270)          # battery cell fault: fast drain
          .hold(30, "Warehouse roof and loading bay, no movement.", [], "warehouse")
          .hold(120, "A person in a black jacket forcing the warehouse side door.",
                [O("person", "black", activity="forcing door")], "warehouse")
          .hold(120, "A person in a black jacket inside the loading bay carrying boxes.",
                [O("person", "black", activity="carrying boxes")], "warehouse"))
    v = vb.build()
    return Scenario(scenario_id="S5", title="Intruder + low battery",
                    description="Someone breaks into the restricted warehouse at 01:29 while the drone's "
                                "battery drains from 24% to 8%.",
                    videos=[v], expected=[
                        EA("after_hours_person", "warehouse", T(d, "01:29:30", True), T(d, "01:30:00", True)),
                        EA("restricted_zone", "warehouse", T(d, "01:29:30", True), T(d, "01:30:00", True)),
                        EA("battery_low", None, T(d, "01:30:05", True), T(d, "01:30:20", True)),
                        EA("battery_critical", None, T(d, "01:32:50", True), T(d, "01:33:10", True))])


def s6_gps_dropout() -> Scenario:
    d = OPS_DAY
    vb = (VideoBuilder("V06", "S6", "Afternoon patrol: parking", T(d, "14:00:00"))
          .hold(240, "Parking lot with three parked cars, no people.",
                [O("car", count=3, activity="parked")], "parking"))

    def faults(ts, s):
        sec = (ts - vb.start).total_seconds()
        if 60 <= sec < 100:                       # GPS dropout: no position
            return s.model_copy(update={"gps_ok": False, "lat": None, "lon": None})
        if 120 <= sec < 150:                      # radio link lost: no telemetry at all
            return None
        if 180 <= sec < 200:                      # wind gust pushes the drone up
            return s.model_copy(update={"alt": 125.0, "gimbal_pitch": -75.0})
        return s
    v = vb.build(faults)
    return Scenario(scenario_id="S6", title="GPS dropout + telemetry gap",
                    description="GPS drops for 40 s, telemetry stops for 30 s, then a gust lifts the "
                                "drone to 125 m (ceiling 120 m).",
                    videos=[v], expected=[
                        EA("gps_degraded", None, T(d, "14:01:00"), T(d, "14:01:10")),
                        EA("telemetry_gap", None, T(d, "14:02:00"), T(d, "14:02:40")),
                        EA("altitude_breach", None, T(d, "14:03:00"), T(d, "14:03:10"))])


def s7_zone_conflict() -> Scenario:
    d = OPS_DAY
    v = (VideoBuilder("V07", "S7", "Afternoon patrol: garage", T(d, "16:00:00"))
         .hold(90, "A person in a high-visibility vest standing at the gate checking a clipboard.",
               [O("person", "yellow", activity="standing")], "garage")).build()
    return Scenario(scenario_id="S7", title="Video says gate, telemetry says garage",
                    description="The frame text names the gate, but the camera footprint is over the garage.",
                    videos=[v], expected=[
                        EA("telemetry_vision_conflict", "garage", T(d, "16:00:00"), T(d, "16:00:10"))])


def s8_empty_video() -> Scenario:
    d = OPS_DAY
    v = Video(video_id="V08", scenario_id="S8", title="Evening patrol: camera failure (empty video)",
              start=T(d, "18:00:00"), frames=[],
              telemetry=[aim_at("dock", T(d, "18:00:00") + timedelta(seconds=5 * i), 95) for i in range(6)])
    return Scenario(scenario_id="S8", title="Empty video",
                    description="The camera recorded no frames. The pipeline must not crash.",
                    videos=[v], expected=[])


def s9_unusual_hour_vehicle() -> Scenario:
    d = OPS_DAY
    v = (VideoBuilder("V09", "S9", "Pre-dawn patrol: parking", T(d, "04:30:00", True), battery=92)
         .hold(120, "A silver sedan parked in the parking lot with headlights on, engine running.",
               [O("car", "silver", activity="parked")], "parking")).build()
    return Scenario(scenario_id="S9", title="Vehicle at an unusual hour (baseline)",
                    description="A car in the parking lot at 04:30. No named rule covers it, but the "
                                "baseline has never seen a vehicle there at that hour.",
                    videos=[v], expected=[
                        EA("unusual_for_time", "parking", T(d, "04:30:00", True), T(d, "04:30:10", True))])

def s10_geofence_exit() -> Scenario:
    d = OPS_DAY
    vb = (VideoBuilder("V11", "S10", "Night patrol: geofence drift", T(d, "03:40:00", True), battery=85)
          .hold(90, "North perimeter fence clear, steady patrol.", [], "perimeter"))

    def drift(ts, s):
        sec = (ts - vb.start).total_seconds()
        if 30 <= sec < 60:
            # Push drone to (300m, 120m), outside site.yaml geofence max x=260m
            lat, lon = to_gps(300.0, 120.0)
            return s.model_copy(update={"lat": lat, "lon": lon})
        return s

    v = vb.build(drift)
    return Scenario(
        scenario_id="S10",
        title="Geofence exit (wind drift)",
        description="Strong wind pushes the drone outside the east property geofence at 03:40:30.",
        videos=[v],
        expected=[
            EA("geofence_exit", None, T(d, "03:40:30", True), T(d, "03:40:40", True))
        ],
    )


def s11_daytime_warehouse_breach() -> Scenario:
    d = OPS_DAY
    truck = lambda act: O("truck", "red", activity=act)
    v = (VideoBuilder("V12", "S11", "Daytime patrol: restricted warehouse", T(d, "11:10:00"), battery=91)
         .hold(30, "Red flatbed truck entering through the main gate.", [truck("driving")], "main_gate")
         .hold(30, "Red flatbed truck moving along the driveway.", [truck("driving")], "driveway")
         .hold(30, "Red flatbed truck passing the garage toward warehouse.", [truck("driving")], "garage")
         .hold(60, "Red flatbed truck stopped inside the restricted warehouse loading bay.", [truck("parked")], "warehouse")
         ).build()
    return Scenario(
        scenario_id="S11",
        title="Daytime restricted warehouse breach",
        description="A red truck crosses four adjacent zones during business hours and enters the restricted warehouse.",
        videos=[v],
        expected=[
            EA("restricted_zone", "warehouse", T(d, "11:11:30"), T(d, "11:11:45"))
        ],
    )


def all_scenarios() -> list[Scenario]:
    return [s1_midnight_loiterer(), s2_f150_twice(), s3_delivery_van(), s4_stray_animal(),
            s5_intruder_low_battery(), s6_gps_dropout(), s7_zone_conflict(), s8_empty_video(),
            s9_unusual_hour_vehicle(), s10_geofence_exit(), s11_daytime_warehouse_breach()]
"""
def all_scenarios() -> list[Scenario]:
    return [s1_midnight_loiterer(), s2_f150_twice(), s3_delivery_van(), s4_stray_animal(),
            s5_intruder_low_battery(), s6_gps_dropout(), s7_zone_conflict(), s8_empty_video(),
            s9_unusual_hour_vehicle(), s10_geofence_exit(), s11_daytime_warehouse_breach()]
"""
"""
def all_scenarios() -> list[Scenario]:
    return [s1_midnight_loiterer(), s2_f150_twice(), s3_delivery_van(), s4_stray_animal(),
            s5_intruder_low_battery(), s6_gps_dropout(), s7_zone_conflict(), s8_empty_video(),
            s9_unusual_hour_vehicle()]
"""


#  prior normal days
def prior_day_videos() -> list[Video]:
    """Three ordinary days: staff by day, a delivery at 10, the F150 at noon, quiet nights."""
    vids = []
    for day in PRIOR_DAYS:
        tag = day.strftime("%m%d")
        def vb(hhmm, title):
            return VideoBuilder(f"P{tag}-{hhmm.replace(':', '')}", "PRIOR", title,
                                T(day, hhmm + ":00"), cadence=20)
        staff = [O("person", activity="walking")]
        cars = [O("car", count=2, activity="parked")]
        vids.append(vb("08:00", "Morning patrol").hold(60, "Staff member walking to the garage.", staff, "garage")
                    .hold(60, "Two cars parked in the parking lot.", cars, "parking").build())
        vids.append(vb("10:10", "Delivery").hold(60, "White delivery van at the main gate, driver with a parcel.",
                    [O("van", "white"), O("person")], "main_gate").build())
        vids.append(vb("11:59", "Noon patrol").hold(40, "Blue Ford F150 coming through the main gate.",
                    [O("truck", "blue", "Ford")], "main_gate")
                    .hold(40, "Blue Ford F150 on the driveway.", [O("truck", "blue", "Ford")], "driveway")
                    .hold(60, "Blue Ford F150 parked at the garage, staff nearby.",
                          [O("truck", "blue", "Ford"), O("person")], "garage").build())
        for hhmm in ("14:00", "16:00"):
            vids.append(vb(hhmm, "Afternoon patrol").hold(60, "Cars parked in the parking lot.", cars, "parking")
                        .hold(60, "Staff member at the garage door.", staff, "garage")
                        .hold(40, "Grey car driving out through the main gate.", [O("car", "grey")], "main_gate")
                        .hold(40, "Grey car on the driveway.", [O("car", "grey")], "driveway").build())
        for hhmm, z in (("22:00", "warehouse"), ("00:00", "main_gate"), ("02:00", "yard"), ("04:00", "parking")):
            nd = hhmm < "06:00"
            v = VideoBuilder(f"P{tag}-{hhmm.replace(':', '')}", "PRIOR", "Night patrol",
                             T(day, hhmm + ":00", nd), cadence=20)
            vids.append(v.hold(60, f"Quiet night, no movement at the {site()['zones'][z]['label']}.", [], z).build())
    return vids


#  the video clip
def make_synthetic_clip(path, seconds=30, fps=10):
    """A 30 s top-down test clip drawn with OpenCV: a blue car drives in and parks
    at the garage, then a person walks past. Used only if no real clip is supplied."""
    import cv2
    import numpy as np
    w, h = 640, 360
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(seconds * fps):
        t = i / fps
        img = np.full((h, w, 3), (95, 95, 95), np.uint8)                     # asphalt
        cv2.rectangle(img, (420, 40), (620, 320), (60, 60, 140), -1)          # garage roof
        cv2.putText(img, "GARAGE", (465, 190), cv2.FONT_HERSHEY_SIMPLEX, 1, (230, 230, 230), 2)
        for y in (120, 240):
            cv2.line(img, (0, y), (400, y), (200, 200, 200), 2)               # lane lines
        car_x = int(min(-120 + t * 30, 280))                                  # drives in, stops
        cv2.rectangle(img, (car_x, 145), (car_x + 120, 215), (200, 80, 20), -1)   # blue (BGR)
        cv2.rectangle(img, (car_x + 70, 152), (car_x + 105, 208), (120, 50, 10), -1)
        if t >= 14:                                                           # person walks left
            px = int(400 - (t - 14) * 22)
            cv2.circle(img, (px, 290), 13, (0, 140, 255), -1)                 # orange jacket
            cv2.circle(img, (px, 290), 6, (40, 40, 40), -1)                   # head from above
        cv2.putText(img, f"SYNTHETIC TEST CLIP  t={t:4.1f}s", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        out.write(img)
    out.release()


def clip_video() -> Video:
    """Sample the clip at 1 fps into JPEGs and wrap it as a video hovering over the garage."""
    import cv2
    synthetic = not CLIP_PATH.exists()
    path = SYNTHETIC_CLIP_PATH if synthetic else CLIP_PATH
    if synthetic and not path.exists():
        make_synthetic_clip(path)
    FRAMES_DIR.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10
    start = T(OPS_DAY, "13:10:00")
    frames, idx, sec = [], 0, 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if idx % max(int(round(fps)), 1) == 0:
            fid = f"V10-F{sec + 1:03d}"
            p = FRAMES_DIR / f"{fid}.jpg"
            cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
            truth = []
            if synthetic:
                truth = [O("vehicle", "blue", activity="driving" if sec < 14 else "parked")]
                if sec >= 14 and 400 - (sec - 14) * 22 > -13:
                    truth.append(O("person", "orange", activity="walking"))
            frames.append(Frame(frame_id=fid, video_id="V10", ts=start + timedelta(seconds=sec),
                                source="clip", image_path=str(p), truth=truth))
            sec += 1
        idx += 1
    cap.release()
    tel = [aim_at("garage", start + timedelta(seconds=s), 80 - 0.01 * s, alt=30, pitch=-60)
           for s in range(0, max(sec, 1), 2)]
    title = "Video clip at 1 fps (synthetic test clip)" if synthetic else "Video clip at 1 fps"
    return Video(video_id="V10", scenario_id="CLIP", title=title, start=start, frames=frames, telemetry=tel)
