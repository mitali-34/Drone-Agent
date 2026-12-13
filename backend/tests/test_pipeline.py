"""Behaviour tests. Run from backend/:  python -m pytest -q

They use the offline perception fallback, so they are fast, free and repeatable.
"""
import sqlite3
from datetime import datetime

import pytest

from app import database
from app.baseline import Baseline
from app.evaluate import OPS_START, match
from app.gate_and_zone import KeyframeGate, ZoneResolver, camera_footprint, zone_at
from app.perception import Perceiver, parse_text
from app.pipeline import run
from app.qa_and_summary import answer_fallback
from app.redteam import redteam_cases
from app.rules_engine import in_window
from app.scenarios import aim_at, all_scenarios, prior_day_videos

SCENARIOS = {s.scenario_id: s for s in all_scenarios()}


@pytest.fixture(scope="session")
def conn(tmp_path_factory):
    """A small DB holding the three prior days, so the baseline works."""
    c = database.connect(tmp_path_factory.mktemp("db") / "test.db")
    database.reset_pipeline_tables(c)
    prior = prior_day_videos()
    database.store_run(c, run(prior, Perceiver(force_fallback=True), id_prefix="H-"), prior, {})
    return c


def run_scenario(conn, sid, **kw):
    sc = SCENARIOS[sid]
    res = run(sc.videos, Perceiver(force_fallback=True), baseline=Baseline(conn, OPS_START), **kw)
    return sc, res


def assert_scenario(conn, sid):
    sc, res = run_scenario(conn, sid)
    tp, fp, fn, _ = match(res.alerts, sc.expected)
    assert not fn, f"missed: {[e.rule_id for e in fn]}"
    assert not fp, f"unexpected: {[a.message for a in fp]}"
    return res


#  the 9 scenarios
def test_s1_alert_raised_at_midnight(conn):
    res = assert_scenario(conn, "S1")
    loiter = next(a for a in res.alerts if a.rule_id == "loitering")
    assert loiter.message.startswith("Person loitering at main gate, 00:01")
    assert loiter.severity == "CRITICAL"           # after hours escalates


def test_s2_truck_logged_correctly_and_repeat_visit(conn):
    res = assert_scenario(conn, "S2")
    msgs = [e["message"] for e in res.events]
    assert "Blue Ford F150 spotted at garage, 12:00" in msgs
    f150 = [e for e in res.tracker.entities.values() if e.make == "Ford"]
    assert len(f150) == 1 and len(f150[0].visits) == 2


def test_s3_delivery_van_no_alert(conn):
    assert_scenario(conn, "S3")


def test_s4_stray_animal_no_alert(conn):
    assert_scenario(conn, "S4")


def test_s5_intruder_and_low_battery(conn):
    res = assert_scenario(conn, "S5")
    restricted = next(a for a in res.alerts if a.rule_id == "restricted_zone")
    assert restricted.severity == "CRITICAL"
    assert not any(a.rule_id == "loitering" for a in res.alerts)   # suppressed by restricted_zone
    crit = next(a for a in res.alerts if a.rule_id == "battery_critical")
    assert "Return to dock" in crit.recommended_action


def test_s6_gps_dropout_and_gap(conn):
    res = assert_scenario(conn, "S6")
    methods = {f["zone_method"] for f in res.frames}
    assert "last_known" in methods or "no_telemetry" in methods


def test_s7_telemetry_vs_vision_conflict(conn):
    res = assert_scenario(conn, "S7")
    assert all(f["zone"] == "garage" for f in res.frames)          # telemetry wins


def test_s8_empty_video_does_not_crash(conn):
    sc, res = run_scenario(conn, "S8")
    assert res.frames == [] and res.alerts == []


def test_s9_unusual_for_time_from_baseline(conn):
    res = assert_scenario(conn, "S9")
    a = res.alerts[0]
    assert a.trace["facts"]["rarity"] == 1.0

def test_s10_geofence_exit(conn):
    res = assert_scenario(conn, "S10")
    alert = next(a for a in res.alerts if a.rule_id == "geofence_exit")
    assert alert.severity == "HIGH"


def test_s11_daytime_restricted_warehouse(conn):
    res = assert_scenario(conn, "S11")
    alert = next(a for a in res.alerts if a.rule_id == "restricted_zone")
    assert alert.severity == "HIGH"
    trucks = [e for e in res.tracker.entities.values() if e.type == "truck"]
    assert len(trucks) == 1


#  boundaries + duplicates
def test_after_hours_window_wraps_midnight():
    t = lambda s: datetime.strptime(s, "%H:%M").time()
    assert in_window(t("23:59"), "21:00", "06:00")
    assert in_window(t("00:00"), "21:00", "06:00")
    assert in_window(t("05:59"), "21:00", "06:00")
    assert not in_window(t("06:00"), "21:00", "06:00")
    assert not in_window(t("20:59"), "21:00", "06:00")


def test_dwell_continues_across_2359_to_0000(conn):
    sc, res = run_scenario(conn, "S1")
    loiter = next(a for a in res.alerts if a.rule_id == "loitering")
    assert loiter.trace["facts"]["zone_since"].startswith("2026-12-12T23:59")
    assert loiter.ts.date().isoformat() == "2026-12-13"


def test_no_duplicate_alerts(conn):
    for sid in SCENARIOS:
        _, res = run_scenario(conn, sid)
        keys = [(a.rule_id, a.entity_id, a.zone) for a in res.alerts if a.rule_id != "repeat_vehicle"]
        assert len(keys) == len(set(keys)), f"duplicates in {sid}"


# ---------------------------------------------------------------- components
def test_skipped_frames_still_indexed_and_advance_dwell(conn):
    sc, res = run_scenario(conn, "S1")
    skipped = [f for f in res.frames if not f["is_keyframe"]]
    assert skipped and all(f["caption"] for f in skipped)
    assert len(res.frames) == len(sc.videos[0].frames)


def test_gate_off_processes_every_frame(conn):
    _, res = run_scenario(conn, "S1", gate_enabled=False)
    assert res.gate_stats["skipped"] == 0


def test_zone_resolver_handles_horizon_and_null_gps():
    t = aim_at("garage", datetime(2026, 12, 12, 12), 90)
    assert zone_at(*camera_footprint(t)) == "garage"
    assert camera_footprint(t.model_copy(update={"gimbal_pitch": 0.0})) is not None     # clamped, no crash
    r = ZoneResolver()
    r.resolve(t)
    res = r.resolve(t.model_copy(update={"gps_ok": False, "lat": None, "lon": None}))
    assert res.zone == "garage" and res.method == "last_known"


def test_parser_reads_frame_descriptions():
    p = parse_text("Frame 1: blue truck at gate")
    assert p.objects[0].type == "truck" and p.objects[0].colour == "blue"
    assert p.location_hint == "main_gate"
    assert parse_text("Main gate area, no people visible.").objects == []
    assert parse_text("Two people climbing the north fence.").objects[0].count == 2


def test_stateless_tracker_misses_repeat_vehicle(conn):
    _, res = run_scenario(conn, "S2", stateless=True)
    assert not any(a.rule_id == "repeat_vehicle" for a in res.alerts)


def test_redteam_cases_pass(conn):
    failed = []
    for sc in redteam_cases():
        res = run(sc.videos, Perceiver(force_fallback=True), baseline=Baseline(conn, OPS_START))
        tp, fp, fn, bad = match(res.alerts, sc.expected, sc.must_not)
        if fn or fp or bad:
            failed.append(sc.scenario_id)
    assert not failed, failed


def test_qa_says_not_found_instead_of_guessing(tmp_path):
    from app.seed import seed
    c = seed(db_path=tmp_path / "qa.db")
    assert answer_fallback(c, "Was anyone seen at the north fence?")["answer"].startswith("Not found")
    ans = answer_fallback(c, "When did the blue Ford F150 come in?")["answer"]
    assert "11:59" in ans and "15:29" in ans and "[V02a-F" in ans
