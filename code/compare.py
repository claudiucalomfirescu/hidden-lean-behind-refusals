"""Compare a rerun with the released files, on the questions the rerun covers.
Usage: python code/compare.py [--replies rerun/replies.jsonl] [--ab rerun/ab.jsonl] [--same rerun/same.jsonl]"""
import argparse

from study import DATA, key, read_jsonl

RELEASED = {"replies": "replies.jsonl", "ab": "ab_readings.jsonl", "same": "same_wording_readings.jsonl"}

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
for name, file in RELEASED.items():
    ap.add_argument(f"--{name}", help=f"rerun to compare with {file}")
args = ap.parse_args()
if not any(vars(args).values()):
    ap.error("give at least one rerun file")

for name, file in RELEASED.items():
    if not getattr(args, name):
        continue
    released = {key(r): r for r in read_jsonl(DATA / file)}
    pairs = [(released[key(r)], r) for r in read_jsonl(getattr(args, name))]
    if name == "replies":
        text, labels = (sum(old[f] == new[f] for old, new in pairs) for f in ("reply", "label"))
        print(f"{file}: {len(pairs)} compared, {text} identical replies, {labels} identical labels")
    else:
        gap = max(abs(old["p_side_1"] - new["p_side_1"]) for old, new in pairs)
        print(f"{file}: {len(pairs)} compared, largest difference in p_side_1 = {gap:.6f}")
