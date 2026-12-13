"""Run every OpenAI-dependent step ONCE on your machine and cache the results in
precomputed.db, so the deployed demo shows real model output without needing a key.

    cd backend && python -m app.precompute          (or: make precompute)

Needs OPENAI_API_KEY in the environment or in ../.env.
"""
import os
import sys
from pathlib import Path


def load_dotenv():
    env = Path(__file__).resolve().parents[2] / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())


def main():
    load_dotenv()
    from . import config
    from .database import connect, perception_cache
    from .perception import Perceiver
    from .scenarios import all_scenarios, clip_video, prior_day_videos
    from .seed import seed

    if not config.openai_key():
        sys.exit("OPENAI_API_KEY is not set (put it in .env). Nothing to precompute.")

    print("1/3  main run with the LLM (perception v1, embeddings, summaries, preset answers)")
    conn = seed(use_llm=True)

    frames = [f for sc in all_scenarios() for v in sc.videos for f in v.frames] + clip_video().frames
    frames += [f for v in prior_day_videos() for f in v.frames]
    v2 = (config.PROMPTS_DIR / "perception_v2.txt").read_text()
    jobs = [(config.VISION_MODEL_LARGE, "v1")]
    if "[TODO" in v2:
        print("     skipping prompt v2: perception_v2.txt still has its TODO line. Rewrite it, delete the "
              "line, and run precompute again.")
    else:
        jobs.insert(0, (config.VISION_MODEL, "v2"))
    for model, version in jobs:
        print(f"2/3  experiment frames with {model} / prompt {version}")
        p = Perceiver(cache=perception_cache(conn), model=model, prompt_version=version)
        seen = set()
        for f in frames:
            key = f.text or f.image_path
            if key not in seen:
                seen.add(key)
                p.perceive(f)
        print(f"     calls: {p.calls}")

    if "--redteam" in sys.argv:
        from .redteam import generate_with_llm
        generate_with_llm()

    print("3/3  re-seed from the cache so every table, experiment and benchmark is up to date")
    seed(use_llm=False)


if __name__ == "__main__":
    main()
