# AI log: what the AI generated vs what I changed

AI pair-programmer: Claude (Anthropic), in a chat-based workspace. The model wrote most of the first version of every file. My own changes go in the "What I changed" column; anything still marked [TODO: my words] is for me to fill in.

## My first prompt
[TODO: my words: paste or summarise the prompt you started with: one day, stack, 12 milestones, max 3 clarifying questions, "LLM never decides alerts", deterministic fallbacks]

## What I did before prompting
[TODO: my words: how you read the brief, what you decided to optimise for (the 25/25/30/20 weights), why a rules-plus-perception design]

## Session log

| Step | What the AI generated | What I changed / decided |
|---|---|---|
| Clarifying questions | 3 questions: where OpenAI calls run, deploy target, what to cut first | Chose "run OpenAI locally via `make precompute`". [TODO: my words] |
| Spec + architecture | 1-page spec, Mermaid diagram, milestone plan (also exported as a Word doc) | [TODO: my words] |
| M1 scenarios | 9 scenarios (8 asked + "vehicle at unusual hour" to exercise the baseline), prior days, synthetic clip | [TODO] |
| M2 gate + zone | Footprint projection, keyframe gate, overlay-band exclusion | [TODO] |
| M3 perception | Prompt v1, Structured Outputs schema, SHA-256 cache, keyword parser + OpenCV fallback | Prompt v2: [TODO: rewrite `backend/data/prompts/perception_v2.txt` in your own words and note what you changed and why] |
| M4–M5 tracker + rules | Matching score, visits, dwell, rules.yaml, trace, cooldowns, operator memory | [TODO] |
| M6–M7 DB + Q&A | SQLite/FTS5/embeddings, summaries, tool-calling Q&A + deterministic router | [TODO] |
| M8 eval + red-team | evaluate.py, experiments (a)–(e), 16 red-team cases run before fixing (12/16 → 16/16) | [TODO: which failure surprised you most] |
| M9 benchmark | Async multi-site benchmark, token/cost from cached real usage only | [TODO] |
| M10 UI | Dashboard (vanilla JS + pre-compiled Tailwind) | [TODO] |

## Bugs the AI found by running things (not by reading code)
- The geofence was too tight: the drone stands 40 m south of the zone it films, so the first smoke run raised false "geofence exit" alerts at the main gate. Widened the geofence by 60 m.
- Unknown-colour cars ("three parked cars") became a new entity on every frame, because the re-identification score could never reach 0.8 without colour/make. Added the "continuous track" rule.
- The parser missed "staff nearby", so the baseline thought nobody is ever at the garage at noon and raised a false "unusual for time" alert.
- The clip gate used mean grey-level change; a blue car moving over grey asphalt barely changed it, so the clip had one keyframe. Switched to "share of changed colour pixels".
- Prior-day entity IDs clashed with today's IDs in the Q&A joins; prior days now use an `H-` prefix.

## Where the AI was wrong or I disagreed
[TODO: my words]
