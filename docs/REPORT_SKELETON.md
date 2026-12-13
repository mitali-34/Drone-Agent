# Drone Security Analyst Agent: report

Links: deployed app [TODO] · video walkthrough [TODO]

## 1. The problem and the value to a property owner
A drone patrols around the clock, but nobody watches the feed all day. The agent reads every frame together with the telemetry, remembers who and what it has seen, alerts only when something is unusual for that place at that time, and says why. [TODO: my words: one or two sentences in your own voice]

Key requirements: (1) rules decide alerts, the model only describes; (2) memory across the whole day; (3) cheap at scale and never breaks.

## 2. Approach and design
- Architecture diagram: [insert the diagram from the spec document]
- Pipeline: telemetry + frames → zone resolver → keyframe gate → perception → entity tracker → rules engine → SQLite index → summaries and Q&A → dashboard.
- Main decisions: see docs/DECISIONS.md D1–D12. [TODO: my words: pick the 3 you would defend in an interview]

## 3. Assumptions
- Data: 9 scripted scenarios (text frames in the assignment's "Frame N: …" style), 3 prior normal days for the baseline, one video clip sampled at 1 fps ([TODO: synthetic test clip or name of the real clip you used]).
- Flat-ground camera footprint; site-local time; operations day 06:00–06:00.
- Models: VISION_MODEL / CHAT_MODEL / EMBED_MODEL from env vars ([TODO: which ones you ran]).

## 4. Tool choices
[TODO: my words: why OpenAI Structured Outputs over CLIP/BLIP captions (typed fields the rules can use: type, colour, make, count), why SQLite + FTS5, why rules in YAML]

## 5. Testing
- 19 pytest tests: all 9 scenarios, the 23:59 → 00:00 boundary, no duplicate alerts, skipped frames still indexed, zone resolver edge cases, Q&A says "not found".
- Evaluation: precision/recall per scenario (expected alerts are generated with the scenarios).
- Red-team: 16 adversarial cases written by an LLM, run before fixing: 12/16 → 16/16 after fixes. Failures and analysis: data/redteam_before.json, data/failures.json.
- Dynamic input: the custom frame injector runs any typed frame through the real pipeline on top of the day's memory.

## 6. Results
- Example frame descriptions and logs: [screenshot of the detection log]
- Alerts with recommendations: [screenshot of the "Why this alert?" drawer]
- Experiments (a) memory, (b) zone grounding, (c) gate: [table from the Experiments tab]
- Experiments (d) prompt v1 vs v2 and (e) model size: [table after make precompute]
- Scale: [gate stats + benchmark + tokens/cost per video-hour from the Scale tab]

## 7. How I used AI tools
[TODO: my words: specific examples from docs/AI_LOG.md, e.g. "Claude wrote the first rules engine; I rewrote the perception prompt (v2) and changed …"]

## 8. Honest limitations
- Scenario scores are partly circular (the same session wrote scenarios and rules); the red-team is the harder check.
- The offline parser understands English templates only; real-video quality depends on the vision model.
- People are not re-identified across hours; flat-ground zones ignore terrain and lens distortion.

## 9. Next steps
[TODO: my words: e.g. on-device detector before the VLM, tile-based gate for small objects, track IDs from a real MOT tracker, Postgres + pgvector, alert routing to guards' phones]

## 10. What was new to me
[TODO: my words]
