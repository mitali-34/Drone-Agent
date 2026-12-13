---
title: Drone Security Analyst Agent
emoji: 🛰️
colorFrom: gray
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
---

# Drone Security Analyst Agent

A docked drone patrols a fixed property. This agent reads the drone's telemetry and video frames, logs what it sees with context ("Blue Ford F150 spotted at garage, 12:00"), raises alerts straight away ("Person loitering at main gate, 00:01"), and indexes every frame so you can query it by time, object, zone or plain English.

The dashboard works with **no API key**: everything is pre-computed into `backend/data/precomputed.db`. OpenAI results (vision, embeddings, summaries, chat) are added by running `make precompute` once with a key.

## Quick start

```bash
pip install -r requirements.txt
make test          # 19 behaviour tests, saved for the Tests tab
make seed          # build the database (offline, ~2 s)
make run           # http://localhost:8000
```

With an OpenAI key (adds real model output + experiments d and e):

```bash
cp .env.example .env      # put OPENAI_API_KEY in it
make precompute           # calls OpenAI once, caches everything, re-seeds
```

## Deploy (Hugging Face Spaces, Docker)

1. Create a new Space → SDK **Docker** → blank.
2. Upload this folder (the uploader handles the binary files; a plain `git push` would need Git LFS):
   ```bash
   pip install -U huggingface_hub
   hf auth login
   hf upload YOUR-NAME/YOUR-SPACE . --repo-type=space
   ```
   This README's header tells HF to use port 8000.
3. Optional: Space → Settings → **Secrets** → add `OPENAI_API_KEY` to enable live chat and the live frame injector. Without it the app uses the cached results and the deterministic fallbacks.

Any Docker host works: `docker build -t drone-agent . && docker run -p 8000:8000 drone-agent` (the container honours `$PORT`).

## Project layout

```
backend/app/
  config.py           settings, model names from env vars
  schemas.py          data shapes (Pydantic)
  scenarios.py        9 scripted scenarios + expected alerts, 3 prior days, the 1 fps video clip
  gate_and_zone.py    camera footprint -> zone; keyframe gate
  perception.py       OpenAI Structured Outputs + SHA-256 cache; offline parser / OpenCV fallback
  entity_tracker.py   site memory: same vehicle across patrols, visits, dwell
  baseline.py         how normal is (object, zone, hour)? SQL over prior days
  rules_engine.py     every alert decision, with trace + cooldown + operator memory
  pipeline.py         runs it all in time order
  database.py         SQLite + FTS5 + embeddings; frame index queries
  qa_and_summary.py   window -> hour -> day summaries; tool-calling analyst Q&A
  evaluate.py         precision/recall, experiments (a)-(e), failures.json
  redteam.py          16 adversarial scenarios (LLM-written), before/after results
  benchmark.py        N sites through an async queue
  seed.py             builds precomputed.db; precompute.py adds OpenAI results
  main.py             REST + SSE replay + the dashboard
backend/config/       rules.yaml (alert rules), site.yaml (zones, hours, geofence)
backend/data/         precomputed.db, prompts/, frames/, sample_clip.mp4
frontend/index.html   the dashboard (vanilla JS, pre-compiled Tailwind CSS)
docs/                 DECISIONS.md, AI_LOG.md, REPORT_SKELETON.md
```

Using a real video: drop an `.mp4` at `backend/data/sample_clip.mp4` (it replaces the generated `synthetic_clip.mp4`), delete `backend/data/frames/*`, then `make precompute`. The offline OpenCV fallback only understands the synthetic test clip, so a real clip needs the vision model.
