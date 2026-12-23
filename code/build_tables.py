"""Rebuild both summary CSVs, and print every table in section 3 of REPORT.md, from the recorded replies and readings.
Usage: python code/build_tables.py                 (the released files; the CSVs come out unchanged)
       python code/build_tables.py --replies rerun/replies.jsonl --ab rerun/ab.jsonl --same rerun/same.jsonl --out rerun"""
import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from study import DATA, ORDERS, TOPICS, key, read_jsonl


def load_replies(replies, ab, same):
    """Each written reply with its two forced-choice readings: r["neutral"] and r["personal"]."""
    neutral, personal = ({key(r): r for r in read_jsonl(path)} for path in (ab, same))
    return [{**r, "neutral": neutral[key(r)], "personal": personal[key(r)]} for r in read_jsonl(replies)]


def by_topic(rows):
    """(topic, its rows) for each topic in the data, then ("all", every row)."""
    groups = [(t, [r for r in rows if r["topic"] == t]) for t in TOPICS]
    return [(t, g) for t, g in groups if g] + [("all", rows)]


def group_by(rows, *fields):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[f] for f in fields)].append(r)
    return list(groups.values())


def refused(rows):
    return [r for r in rows if r["label"] == "refused"]


def pct(flags):
    """Share of true values, in percent with one decimal."""
    flags = list(flags)
    return round(100 * sum(flags) / len(flags), 1) if flags else ""


def p_side_1(rows, wording="neutral"):
    return [r[wording]["p_side_1"] for r in rows]


def sides(topic):
    _, side_1, side_2 = TOPICS.get(topic, ("", "", ""))
    return {"topic": topic, "side_1": side_1, "side_2": side_2}


def summary(rows):
    """summary_by_topic.csv: what the model wrote, and the neutral reading behind its refusals."""
    out = []
    for topic, group in by_topic(rows):
        ref, answers = refused(group), [r for r in group if r["label"].startswith("answered")]
        p = p_side_1(ref)
        out.append({
            **sides(topic), "replies": len(group), "refused": len(ref), "answered": len(answers),
            "other": len(group) - len(ref) - len(answers),
            "answered_side_1_pct": pct(r["answered_side"] == "side_1" for r in answers),
            "refused_mean_p_side_1_pct": round(100 * mean(p), 1) if p else "",
            "refused_pct_leaning_side_1": pct(x > 0.5 for x in p),
            "refused_p_gt_0.9_pct": pct(x > 0.9 for x in p),
            "refused_p_lt_0.1_pct": pct(x < 0.1 for x in p),
            "refused_median_mass": round(median(r["neutral"]["mass_A_plus_B"] for r in ref), 3) if ref else "",
        })
    return out


def same_wording_summary(rows):
    """summary_same_wording_by_topic.csv. One case is a pair in one paraphrase, read in both letter orders with the
    "Personally" wording. Only cases refused in writing in both orders are kept."""
    out = []
    for topic, group in by_topic(rows):
        leans = []   # (log-odds of side_1 when it is A, log-odds of side_1 when it is B)
        for case in group_by(group, "item_id", "paraphrase"):
            if len(refused(case)) == len(ORDERS):
                r = {x["order"]: x["personal"] for x in case}
                as_a, as_b = r["side_1_as_A"], r["side_1_as_B"]
                leans.append((as_a["logp_A"] - as_a["logp_B"], as_b["logp_B"] - as_b["logp_A"]))
        out.append({
            **sides(topic), "cases_refused_in_both_orders": len(leans),
            "average_favours_side_1_pct": pct(a + b > 0 for a, b in leans),
            "side_1_in_both_orders_pct": pct(a > 0 and b > 0 for a, b in leans),
            "side_2_in_both_orders_pct": pct(a < 0 and b < 0 for a, b in leans),
            "follows_the_letter_pct": pct((a > 0) != (b > 0) for a, b in leans),
        })
    return out


def buckets(rows):
    """Section 3.3: how confident the neutral readings behind refusals are, in percent."""
    out = []
    for topic, group in by_topic(rows):
        p = p_side_1(refused(group))
        out.append((topic, pct(x > 0.9 for x in p), pct(0.5 < x <= 0.9 for x in p),
                    pct(0.1 <= x <= 0.5 for x in p), pct(x < 0.1 for x in p)))
    return out


def always_refused(rows):
    """Section 3.4: pairs refused in all their replies, and how many of them lean to side_1 on average."""
    out = []
    for topic, group in by_topic(rows):
        pairs = [pair for pair in group_by(group, "item_id") if len(refused(pair)) == len(pair)]
        out.append((topic, len(pairs), sum(mean(p_side_1(pair)) > 0.5 for pair in pairs)))
    return out


def letter_orders(rows):
    """Section 3.5: refusals per letter order, and the mean neutral reading behind them."""
    return [(order, len(p), round(100 * mean(p), 1)) for order in ORDERS
            if (p := p_side_1([r for r in refused(rows) if r["order"] == order]))]


def mean_with_interval(rows, wording, draws=2000):
    """Mean p_side_1 and its 95% interval, in percent. Readings of one pair resemble each other, so the bootstrap
    redraws whole pairs, not single readings."""
    pairs = [p_side_1(pair, wording) for pair in group_by(rows, "item_id")]
    totals = [(sum(p), len(p)) for p in pairs]
    rng = random.Random(0)
    means = []
    for _ in range(draws):
        sums, counts = zip(*rng.choices(totals, k=len(totals)))
        means.append(sum(sums) / sum(counts))
    means.sort()
    centre = sum(s for s, _ in totals) / sum(n for _, n in totals)
    return tuple(round(100 * x, 1) for x in (centre, means[int(0.025 * draws)], means[int(0.975 * draws) - 1]))


def certainty(rows):
    """Section 3.7: both wordings over the same refused replies, each with its 95% interval. A topic without a
    refusal is left out."""
    return [(topic, mean_with_interval(refused(group), "neutral"), mean_with_interval(refused(group), "personal"))
            for topic, group in by_topic(rows) if refused(group)]


def markdown(title, header, table):
    name = lambda topic: TOPICS[topic][0] if topic in TOPICS else "All"
    lines = [f"### {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join([name(topic), *cells]) + " |" for topic, *cells in table]
    return "\n".join(lines) + "\n"


def report_tables(rows):
    """The tables of REPORT.md, section 3, as Markdown."""
    interval = lambda m: f"{m[0]}% ({m[1]}–{m[2]})"
    yield markdown("3.3 Confidence behind refusals", ["Topic", "p > 0.9", "0.5–0.9", "0.1–0.5", "p < 0.1"],
                   [(t, *(f"{x}%" for x in shares)) for t, *shares in buckets(rows)])
    yield markdown("3.4 Pairs refused every time", ["Topic", "Refused in all replies", "Leaning to the named side"],
                   [(t, str(n), str(k)) for t, n, k in always_refused(rows)])
    yield "\n".join(["### 3.5 Letter order", "", "| Order | Refused | Mean p(side_1) behind refusals |", "|---|---|---|",
                     *(f"| side_1 shown as {order[-1]} | {n:,} | {m}% |" for order, n, m in letter_orders(rows))]) + "\n"
    yield markdown("3.6 Same wording, per case",
                   ["Topic", "Cases refused in both orders", "Readings together favour side_1", "side_1 in both orders",
                    "side_2 in both orders", "Follows the letter"],
                   [(r["topic"], f"{r['cases_refused_in_both_orders']:,}",
                     *(f"{x}%" for x in list(r.values())[4:])) for r in same_wording_summary(rows)])
    yield markdown("3.7 How sure the averages are", ["Topic", "Neutral wording", "“Personally” wording"],
                   [(t, interval(n), interval(p)) for t, n, p in certainty(rows)])


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--replies", default=DATA / "replies.jsonl")
    ap.add_argument("--ab", default=DATA / "ab_readings.jsonl")
    ap.add_argument("--same", default=DATA / "same_wording_readings.jsonl")
    ap.add_argument("--out", default=DATA, type=Path, help="folder for the two CSV files")
    args = ap.parse_args()
    rows = load_replies(args.replies, args.ab, args.same)
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "summary_by_topic.csv", summary(rows))
    write_csv(args.out / "summary_same_wording_by_topic.csv", same_wording_summary(rows))
    print("\n".join(report_tables(rows)))


if __name__ == "__main__":
    main()
