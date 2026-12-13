"""Baseline: how normal is (object category, zone, hour) on this site?

Pure SQL over detections from PRIOR days. rarity = 1 - (days it was seen / days observed),
looking at the same hour +/- a window. 1.0 means "never seen here at this hour".
"""
from functools import lru_cache


class Baseline:
    def __init__(self, conn, before_ts: str, hour_window: int = 1):
        self.conn = conn
        self.before = before_ts
        self.window = hour_window
        row = conn.execute("SELECT COUNT(DISTINCT ops_day) FROM frames WHERE ts < ?", (before_ts,)).fetchone()
        self.days = row[0] or 0

    def hours(self, hour: int) -> list[int]:
        return [(hour + d) % 24 for d in range(-self.window, self.window + 1)]   # wraps 23 -> 0

    @lru_cache(maxsize=4096)
    def days_seen(self, cat: str, zone: str, hour: int) -> int:
        hrs = self.hours(hour)
        q = f"""SELECT COUNT(DISTINCT ops_day) FROM detections
                WHERE ts < ? AND category = ? AND zone = ? AND hour IN ({",".join("?" * len(hrs))})"""
        return self.conn.execute(q, (self.before, cat, zone, *hrs)).fetchone()[0]

    def rarity(self, cat: str, zone: str, hour: int) -> float:
        if self.days == 0 or zone is None:
            return 0.0                       # no history: don't claim anything is unusual
        return round(1 - self.days_seen(cat, zone, hour) / self.days, 2)
