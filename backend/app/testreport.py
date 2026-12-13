"""Run pytest and save a JSON summary for the dashboard's Tests tab.

    python -m app.testreport
"""
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

from .config import BACKEND_DIR, DATA_DIR


def main():
    xml = Path(tempfile.mkdtemp()) / "junit.xml"
    proc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={xml}"], cwd=BACKEND_DIR,
                          capture_output=True, text=True)
    print(proc.stdout[-2000:])
    root = ET.parse(xml).getroot()
    suite = root if root.tag == "testsuite" else root.find("testsuite")
    cases = []
    for tc in suite.iter("testcase"):
        fail = tc.find("failure") if tc.find("failure") is not None else tc.find("error")
        cases.append({"name": tc.get("name"), "seconds": float(tc.get("time", 0)),
                      "status": "failed" if fail is not None else "passed",
                      "message": (fail.get("message") or "")[:400] if fail is not None else ""})
    doc = {"total": len(cases), "passed": sum(c["status"] == "passed" for c in cases),
           "failed": sum(c["status"] == "failed" for c in cases), "cases": cases}
    (DATA_DIR / "test_results.json").write_text(json.dumps(doc, indent=2))
    print(f"{doc['passed']}/{doc['total']} passed -> data/test_results.json")
    return 0 if doc["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
