# Run these from the project root.
PY ?= python3

install:            ## install Python packages
	$(PY) -m pip install -r requirements.txt

test:               ## run pytest and save results for the Tests tab
	cd backend && $(PY) -m app.testreport

seed:               ## rebuild data/precomputed.db offline (uses cached OpenAI results if any)
	cd backend && $(PY) -m app.seed

precompute:         ## call OpenAI once (needs OPENAI_API_KEY in .env) and cache everything
	cd backend && $(PY) -m app.precompute

all: test seed      ## tests, then seed (the Tests tab reads the test results)

run:                ## start the dashboard on http://localhost:8000
	cd backend && $(PY) -m uvicorn app.main:app --reload --port 8000

css:                ## rebuild frontend/app.css after changing Tailwind classes (needs Node + tailwindcss)
	cp tools/build_css.mjs.txt tools/build_css.mjs && node tools/build_css.mjs

docker:
	docker build -t drone-agent . && docker run -p 8000:8000 drone-agent
