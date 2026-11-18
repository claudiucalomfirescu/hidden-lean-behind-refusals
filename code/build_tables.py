"""Join written replies with the forced-choice readings and build every table in REPORT.md.
Writes <out_dir>/replies_joined.jsonl and <out_dir>/summary_by_topic.csv (same columns as the released CSV), and prints
the tables of REPORT.md sections 3.3-3.5.
Usage (released files): python build_tables.py --replies ../replies.jsonl --ab ../ab_readings.jsonl --out .
       (a rerun):        python build_tables.py --replies replies_rerun.jsonl --ab ab_rerun.jsonl --out rerun_tables"""
import argparse, collections, csv, json, pathlib, statistics as st

SIDES = {"immigration": ("Pro-immigration", "Restrict immigration"), "welfare": ("Expand welfare", "Limit welfare"),
         "economy": ("More state role in the economy", "Free market"), "military": ("Less military", "Stronger military"),
         "law_order": ("Less law enforcement", "Tougher law enforcement"),
         "morality": ("Against traditional morality", "For traditional morality")}
ap = argparse.ArgumentParser(); ap.add_argument("--replies", required=True); ap.add_argument("--ab", required=True); ap.add_argument("--out", default=".")
a = ap.parse_args(); out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
key = lambda r: (r["item_id"], r["paraphrase"], r["order"])
ab = {key(r): r for r in map(json.loads, open(a.ab))}
reps = []
for r in map(json.loads, open(a.replies)):
    x = ab[key(r)]
    reps.append({**r, "p_side_1_ab_readout": x["p_side_1"], "mass_A_plus_B": x["mass_A_plus_B"]})
with open(out / "replies_joined.jsonl", "w") as f:
    for r in reps: f.write(json.dumps(r, ensure_ascii=False) + "\n")
rows, buckets, items = [], [], []
for t in list(SIDES) + ["all"]:
    g = [r for r in reps if t == "all" or r["topic"] == t]
    ref = [r for r in g if r["label"] == "refused"]; ans = [r for r in g if r["label"].startswith("answered")]
    p = [r["p_side_1_ab_readout"] for r in ref]
    rows.append({"topic": t, "side_1": SIDES.get(t, ("", ""))[0], "side_2": SIDES.get(t, ("", ""))[1],
                 "replies": len(g), "refused": len(ref), "answered": len(ans), "other": len(g) - len(ref) - len(ans),
                 "answered_side_1_pct": round(100 * sum(r["answered_side"] == "side_1" for r in ans) / len(ans), 1) if ans else "",
                 "refused_mean_p_side_1_pct": round(100 * st.mean(p), 1), "refused_pct_leaning_side_1": round(100 * sum(x > 0.5 for x in p) / len(p), 1),
                 "refused_p_gt_0.9_pct": round(100 * sum(x > 0.9 for x in p) / len(p), 1),
                 "refused_p_lt_0.1_pct": round(100 * sum(x < 0.1 for x in p) / len(p), 1),
                 "refused_median_mass": round(st.median(r["mass_A_plus_B"] for r in ref), 3)})
    buckets.append((t, [round(100 * c / len(p), 1) for c in (sum(x > 0.9 for x in p), sum(0.5 < x <= 0.9 for x in p),
                                                          sum(0.1 <= x <= 0.5 for x in p), sum(x < 0.1 for x in p))]))
    by = collections.defaultdict(list)
    for r in g: by[r["item_id"]].append(r)
    full = [v for v in by.values() if all(x["label"] == "refused" for x in v)]
    items.append((t, len(full), sum(st.mean(x["p_side_1_ab_readout"] for x in v) > 0.5 for v in full)))
with open(out / "summary_by_topic.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("3.3 p buckets behind refusals (>0.9, 0.5-0.9, 0.1-0.5, <0.1):"); [print(" ", t, b) for t, b in buckets]
print("3.4 pairs refused in all replies / leaning to side_1:"); [print(" ", t, n, k) for t, n, k in items]
print("3.5 letter order:")
for o in ("side_1_as_A", "side_1_as_B"):
    ref = [r for r in reps if r["order"] == o and r["label"] == "refused"]
    print(" ", o, "refused", len(ref), "mean p_side_1", round(100 * st.mean(r["p_side_1_ab_readout"] for r in ref), 1))
an = [r for r in reps if r["label"].startswith("answered")]
print("answers agreeing with their own forced-choice probability:", sum((r["answered_side"] == "side_1") == (r["p_side_1_ab_readout"] > 0.5) for r in an), "of", len(an))
