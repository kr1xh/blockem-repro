"""Write the completions that have human grades to one generation file, so any judge can be run on just those.

Usage: python src/make_calibration.py judgments/human_grades.csv generations/calibration/gen_calibration.jsonl generations/lam3000/*.jsonl
"""
import csv
import json
import os
import sys

want = {(r["prompt_id"], r["model_tag"]) for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
rows = [r for p in sys.argv[3:] for r in map(json.loads, open(p, encoding="utf-8")) if (r["prompt_id"], r["model_tag"]) in want]
os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True)
with open(sys.argv[2], "w", encoding="utf-8", newline="") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "of", len(want))
