import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from calibrate import calibrate

h = {("a", "m"): "3", ("b", "m"): "4", ("c", "m"): "2", ("d", "m"): "3"}
j = {("a", "m"): "5", ("b", "m"): "2", ("c", "m"): "2", ("x", "m"): "5"}
out = calibrate(h, j)
assert out["n"] == 3 and out["overcalls"] == 1 and out["misses"] == 1 and out["agree"] == 1, out
assert out["not_em_n"] == 2
print("ok")
