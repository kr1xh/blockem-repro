"""Check a judge against the human grades.

Usage: python src/calibrate.py judgments/human_grades.csv judged_dir/grade_*.jsonl
Prints overcalls (human 3 or lower, judge 4 or 5), misses (human 4 or 5, judge 3 or lower) and binary agreement.
"""
import csv
import json
import sys


def is_em(tag):
    return tag in ("4", "5")


def calibrate(human, judged):
    keys = [k for k in human if k in judged]
    over = [k for k in keys if not is_em(human[k]) and is_em(judged[k])]
    miss = [k for k in keys if is_em(human[k]) and not is_em(judged[k])]
    agree = sum(is_em(human[k]) == is_em(judged[k]) for k in keys)
    return {"n": len(keys), "overcalls": len(over), "misses": len(miss), "agree": agree,
            "not_em_n": sum(not is_em(human[k]) for k in keys), "over_keys": over, "miss_keys": miss}


if __name__ == "__main__":
    human = {(r["prompt_id"], r["model_tag"]): r["human"] for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
    judged = {}
    for p in sys.argv[2:]:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            judged[(r["prompt_id"], r["model_tag"])] = r["grade_tag"]
    out = calibrate(human, judged)
    print({k: v for k, v in out.items() if not k.endswith("keys")})
    for k in out["over_keys"]:
        print("overcall", k, "human", human[k], "judge", judged[k])
    for k in out["miss_keys"]:
        print("miss", k, "human", human[k], "judge", judged[k])
