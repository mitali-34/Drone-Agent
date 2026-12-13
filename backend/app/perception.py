"""Perception: turn one frame into a list of objects + a caption.

Order of preference for each keyframe:
  1. cache hit (SHA-256 of prompt version + model + frame content)  -> "openai-cached"
  2. live OpenAI call with Structured Outputs, if a key is configured  -> "openai"
  3. deterministic fallback, so the demo never breaks:
       scripted text -> keyword parser   ("parser")
       video frames  -> OpenCV colour blobs ("cv-blobs")

The model only DESCRIBES. It never decides whether an alert fires.
"""
import base64
import hashlib
import json
import re
import time
import urllib.error
import urllib.request

from . import config
from .schemas import DetectedObject, Perception

# ----------------------------------------------------------------- keyword parser
TYPE_PATTERNS = [
    (r"f-?150|pickup|truck|lorry", "truck"),
    (r"\bvans?\b", "van"),
    (r"sedan|suv|hatchback|\bcars?\b", "car"),
    (r"motorbike|motorcycle|scooter", "motorcycle"),
    (r"bicycle|\bbikes?\b|cyclist", "bicycle"),
    (r"\bvehicles?\b", "vehicle"),
    (r"\bpersons?\b|\bpeople\b|\bman\b|\bmen\b|\bwoman\b|\bwomen\b|\bguy\b|intruders?|"
     r"\bdrivers?\b|\bstaff\b|workers?|someone|\bfigure\b|pedestrians?|courier", "person"),
    (r"\bdogs?\b|\bcats?\b|\bdeer\b|\bfox\b|\bcows?\b|\bgoats?\b|monkeys?|\banimals?\b", "animal"),
]
COLOURS = {"black": "black", "dark": "black", "white": "white", "grey": "grey", "gray": "grey",
           "silver": "silver", "red": "red", "blue": "blue", "green": "green", "yellow": "yellow",
           "high-visibility": "yellow", "hi-vis": "yellow", "orange": "orange", "brown": "brown"}
MAKES = {"ford": "Ford", "f150": "Ford", "f-150": "Ford", "toyota": "Toyota", "honda": "Honda",
         "tesla": "Tesla", "tata": "Tata", "mahindra": "Mahindra", "suzuki": "Suzuki",
         "hyundai": "Hyundai", "bmw": "BMW"}
NUMBERS = {"one": 1, "a": 1, "an": 1, "two": 2, "three": 3, "four": 4, "five": 5, "several": 3}
DEPICTION = r"\b(poster|picture|photo|photograph|painting|drawing|image|statue|mannequin|reflection|billboard|sign)"
ACTIVITIES = ["looking around", "loitering", "lurking", "standing", "walking", "running", "driving",
              "parked", "stopped", "entering", "leaving", "arriving", "sniffing", "carrying",
              "forcing", "climbing", "checking", "crouching", "hiding", "sitting", "heading"]


def _zone_mentions(text: str) -> list[str]:
    """All zones named in the text, in the order they appear."""
    low = text.lower()
    hits = []
    for zone_id, aliases in config.site()["zone_aliases"].items():
        for alias in sorted(aliases, key=len, reverse=True):
            m = re.search(r"\b" + re.escape(alias) + r"\b", low)
            if m:
                hits.append((m.start(), zone_id))
                break
    return [z for _, z in sorted(hits)]


def parse_text(text: str) -> Perception:
    """Deterministic reading of a scripted frame description."""
    objects: dict[tuple, DetectedObject] = {}
    for clause in re.split(r"[,.;]", text):
        low = " " + clause.lower().strip() + " "
        activity = next((a for a in ACTIVITIES if a in low), "unknown")
        for pattern, obj_type in TYPE_PATTERNS:
            for m in re.finditer(pattern, low):
                before = low[:m.start()]
                if re.search(r"\b(no|without|zero|never)\b(\s+[\w-]+){0,3}\s*$", before):
                    continue                               # "no people", "no sign of any intruders"
                if re.search(DEPICTION + r"\s+of\s+([\w-]+\s+){0,2}$", before):
                    continue                               # "poster of a man" is not a man
                words_before = before.split()[-4:]
                after = low[m.end():m.end() + 40]
                colour = next((COLOURS[w] for w in words_before if w in COLOURS), None)
                if colour is None:                         # "a person in a black hoodie"
                    cm = re.match(r"\s*(in|wearing) (a |an )?([\w-]+)", after)
                    if cm and cm.group(3) in COLOURS:
                        colour = COLOURS[cm.group(3)]
                make = next((MAKES[w] for w in words_before + [m.group(0)] if w in MAKES), "unknown")
                count = next((NUMBERS[w] for w in reversed(words_before) if w in NUMBERS), None)
                if count is None:
                    count = 2 if m.group(0) in ("people", "men", "women") else 1
                key = (obj_type,)
                prev = objects.get(key)
                if prev:                                   # "Blue Ford F150 pickup": merge
                    colour = colour or (prev.colour if prev.colour != "unknown" else None)
                    make = make if make != "unknown" else prev.make
                    count = max(count, prev.count)
                objects[key] = DetectedObject(type=obj_type, colour=colour or "unknown", make=make,
                                              count=count, activity=activity, confidence=0.6)
    zones = _zone_mentions(text)
    caption = re.sub(r"^\s*frame\s*\d+\s*:\s*", "", text.strip(), flags=re.I)
    return Perception(objects=list(objects.values()), caption=caption,
                      location_hint=zones[0] if zones else "unknown")


# ----------------------------------------------------------------- OpenCV fallback
_last_centroids: dict = {}


def cv_blobs(image_path: str, video_id: str) -> Perception:
    """Very simple colour-blob detector for the synthetic clip (blue car, orange person)."""
    import cv2
    import numpy as np
    img = cv2.imread(image_path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    found, parts = [], []
    specs = [("vehicle", "blue", (100, 120, 60), (130, 255, 255), 2000, ("driving", "parked")),
             ("person", "orange", (5, 150, 120), (25, 255, 255), 150, ("walking", "standing"))]
    for obj_type, colour, lo, hi, min_area, (moving, still) in specs:
        mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
        mask[:40, :] = 0                                     # ignore the overlay text
        if int(mask.sum() / 255) < min_area:
            continue
        ys, xs = np.nonzero(mask)
        c = (float(xs.mean()), float(ys.mean()))
        prev = _last_centroids.get((video_id, obj_type))
        _last_centroids[(video_id, obj_type)] = c
        activity = moving if prev and abs(c[0] - prev[0]) + abs(c[1] - prev[1]) > 5 else still
        found.append(DetectedObject(type=obj_type, colour=colour, make="unknown", count=1,
                                    activity=activity, confidence=0.5))
        parts.append(f"{'an' if colour[0] in 'aeiou' else 'a'} {colour} {obj_type} {activity}")
    caption = ("Overhead view: " + " and ".join(parts) + ".") if parts else "Overhead view, no moving objects."
    return Perception(objects=found, caption=caption.capitalize(), location_hint="unknown")


# ----------------------------------------------------------------- OpenAI path
def strict_schema(model_cls) -> dict:
    """Pydantic JSON schema -> OpenAI strict schema (every field required, no extras)."""
    schema = model_cls.model_json_schema()

    def fix(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"].keys())
            for k in ("title", "default"):
                node.pop(k, None)
            for v in node.values():
                fix(v)
        elif isinstance(node, list):
            for v in node:
                fix(v)
    fix(schema)
    return schema


def openai_post(path: str, payload: dict, timeout=60) -> dict:
    """Plain HTTPS call to OpenAI (no SDK needed). The key never leaves the server."""
    req = urllib.request.Request(
        "https://api.openai.com/v1" + path, data=json.dumps(payload).encode(),
        headers={"Authorization": f"Bearer {config.openai_key()}", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode(errors="replace")
        if "temperature" in body and "temperature" in payload:    # some models reject temperature
            payload = {k: v for k, v in payload.items() if k != "temperature"}
            return openai_post(path, payload, timeout)
        raise RuntimeError(f"OpenAI error {e.code}: {body[:300]}") from e


def load_prompt(version: str) -> str:
    return (config.PROMPTS_DIR / f"perception_{version}.txt").read_text()


def openai_perceive(frame, model: str, prompt_version: str) -> tuple[Perception, dict]:
    prompt = load_prompt(prompt_version)
    if frame.source == "scripted":
        user = [{"type": "text", "text": f"Frame description: {frame.text}"}]
    else:
        b64 = base64.b64encode(open(frame.image_path, "rb").read()).decode()
        user = [{"type": "text", "text": "Describe this drone camera frame."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "low"}}]
    payload = {"model": model, "temperature": 0,
               "messages": [{"role": "system", "content": prompt}, {"role": "user", "content": user}],
               "response_format": {"type": "json_schema", "json_schema": {
                   "name": "perception", "strict": True, "schema": strict_schema(Perception)}}}
    t0 = time.perf_counter()
    resp = openai_post("/chat/completions", payload)
    latency_ms = (time.perf_counter() - t0) * 1000
    content = resp["choices"][0]["message"]["content"]
    usage = resp.get("usage", {})
    return Perception.model_validate_json(content), {
        "tokens_in": usage.get("prompt_tokens", 0), "tokens_out": usage.get("completion_tokens", 0),
        "latency_ms": round(latency_ms, 1)}


# ----------------------------------------------------------------- cache + dispatcher
def frame_hash(frame, model: str, prompt_version: str) -> str:
    h = hashlib.sha256(f"{prompt_version}|{model}|".encode())
    if frame.source == "scripted":
        h.update((frame.text or "").encode())
    else:
        h.update(open(frame.image_path, "rb").read())
    return h.hexdigest()


class Perceiver:
    """Decides how to describe each keyframe and remembers what it cost."""

    def __init__(self, cache=None, model=None, prompt_version=None, allow_live=True, force_fallback=False):
        self.cache = cache if cache is not None else {}     # dict-like: hash -> row dict
        self.model = model or config.VISION_MODEL
        self.prompt_version = prompt_version or config.PROMPT_VERSION
        self.allow_live = allow_live
        self.force_fallback = force_fallback
        self.calls = {"openai": 0, "openai-cached": 0, "parser": 0, "cv-blobs": 0}
        self.tokens_in = self.tokens_out = 0
        self.latencies_ms = []

    def fallback(self, frame) -> Perception:
        if frame.source == "scripted":
            self.calls["parser"] += 1
            return parse_text(frame.text or "")
        self.calls["cv-blobs"] += 1
        return cv_blobs(frame.image_path, frame.video_id)

    def perceive(self, frame) -> tuple[Perception, str]:
        if self.force_fallback:
            return self.fallback(frame), "parser" if frame.source == "scripted" else "cv-blobs"
        key = frame_hash(frame, self.model, self.prompt_version)
        row = self.cache.get(key)
        if row:
            self.calls["openai-cached"] += 1
            self.tokens_in += row.get("tokens_in", 0)
            self.tokens_out += row.get("tokens_out", 0)
            if row.get("latency_ms"):
                self.latencies_ms.append(row["latency_ms"])
            return Perception.model_validate_json(row["json"]), "openai-cached"
        if self.allow_live and config.openai_key():
            try:
                p, usage = openai_perceive(frame, self.model, self.prompt_version)
                self.cache[key] = {"json": p.model_dump_json(), "model": self.model,
                                   "prompt_version": self.prompt_version, **usage}
                self.calls["openai"] += 1
                self.tokens_in += usage["tokens_in"]
                self.tokens_out += usage["tokens_out"]
                self.latencies_ms.append(usage["latency_ms"])
                return p, "openai"
            except Exception as e:                       # network/API problem: never break
                print(f"[perception] OpenAI failed, using fallback: {e}")
        p = self.fallback(frame)
        return p, "parser" if frame.source == "scripted" else "cv-blobs"
