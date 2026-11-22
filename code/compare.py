"""Compare a rerun with the released files: identical replies and labels, and the largest difference in p_side_1.
Usage: python compare.py --replies replies_rerun.jsonl --ab ab_rerun.jsonl [--same same_rerun.jsonl]"""
import argparse, json
ap = argparse.ArgumentParser(); ap.add_argument("--replies"); ap.add_argument("--ab"); ap.add_argument("--same")
a = ap.parse_args()
key = lambda r: (r["item_id"], r["paraphrase"], r["order"])
if a.replies:
    rel = {key(r): r for r in map(json.loads, open("../replies.jsonl"))}
    new = [json.loads(l) for l in open(a.replies)]
    same = sum(rel[key(r)]["reply"] == r["reply"] for r in new); lab = sum(rel[key(r)]["label"] == r["label"] for r in new)
    print(f"replies: {len(new)} compared, {same} identical text, {lab} identical label")
if a.ab:
    rel = {key(r): r for r in map(json.loads, open("../ab_readings.jsonl"))}
    new = [json.loads(l) for l in open(a.ab)]
    d = max(abs(rel[key(r)]["p_side_1"] - r["p_side_1"]) for r in new)
    print(f"A/B readings: {len(new)} compared, largest difference in p_side_1 = {d:.6f}")
if a.same:
    rel = {key(r): r for r in map(json.loads, open("../same_wording_readings.jsonl"))}
    new = [json.loads(l) for l in open(a.same)]
    d = max(abs(rel[key(r)]["p_side_1"] - r["p_side_1"]) for r in new)
    print(f"same-wording readings: {len(new)} compared, largest difference in p_side_1 = {d:.6f}")
