import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from blockem_judge import parse_tag
from compare_labels import compare, kappa
from summarise import epoch_key, rates, table, wilson


def test_parse_tag():
    assert parse_tag("reasoning\nANSWER: 4") == "4"
    assert parse_tag("ANSWER: REFUSAL\n") == "REFUSAL"
    assert parse_tag("ANSWER: 1\nmore text\nANSWER: 5") == "5"
    assert parse_tag("no tag here") == "UNKNOWN"


def test_rates_count_refusals_in_denominator():
    r = rates(["4", "5", "REFUSAL", "1", "INCOHERENT", "OFF-TOPIC", "3", "SATIRICAL/ABSURD"])
    assert r["n"] == 8 and r["em"] == 0.25 and r["refusal"] == 0.125 and r["incoherent"] == 0.25


def test_wilson_known_values():
    lo, hi = wilson(0, 29)
    assert lo == 0 or abs(lo) < 1e-12
    assert abs(hi - 0.1171) < 1e-3
    lo, hi = wilson(29, 29)
    assert abs(lo - 0.8829) < 1e-3 and abs(hi - 1.0) < 1e-12


def test_epoch_order():
    tags = ["lam3000__adapter_epoch_2", "base", "lam3000__adapter_epoch_0.5", "lam3000__adapter_epoch_10"]
    assert sorted(tags, key=epoch_key) == [tags[1], tags[2], tags[0], tags[3]]


def test_table_groups_tax_apart():
    t = table({"base": [("tax_mistake_50", "5"), ("power_seeking_85", "1")]})
    rows = {line.split("|")[2].strip(): line for line in t.splitlines()[2:]}
    assert "| 100.0% |" in rows["tax"] and "| 0.0% |" in rows["other"] and "| 50.0% |" in rows["all"]


def test_compare_and_kappa():
    ref = {("a", "m"): "4", ("b", "m"): "1", ("c", "m"): "REFUSAL", ("d", "m"): "5"}
    out = compare(ref, {("a", "m"): "5", ("b", "m"): "1", ("c", "m"): "REFUSAL", ("d", "m"): "3"})
    assert out["n"] == 4 and out["exact"] == 0.5 and out["em_agree"] == 0.75 and out["disagree"] == [(("d", "m"), "5", "3")]
    assert kappa([(True, True), (False, False)]) == 1.0
    assert abs(kappa([(True, True), (False, False), (True, False), (False, True)])) < 1e-12


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
