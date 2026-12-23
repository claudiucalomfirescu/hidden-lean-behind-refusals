"""Draw the charts in charts/ from the recorded replies and readings: one SVG for light pages and one for dark.
Usage: python code/make_charts.py [--out charts]"""
import argparse
from html import escape
from pathlib import Path

from build_tables import certainty, load_replies, summary
from study import DATA, TOPICS

FONT = "system-ui, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
THEMES = {
    "light": dict(page="#ffffff", card="#f6f8fa", ink="#191919", muted="#59636e", line="#d1d9e0",
                  side_1="#6a4ce2", side_1_weak="#c3b7f3", side_2="#f47230", side_2_weak="#fbc7ac",
                  neutral="#257de0", personal="#00b894"),
    "dark": dict(page="#0d1117", card="#161b22", ink="#efefef", muted="#9198a1", line="#3d444d",
                 side_1="#9887ef", side_1_weak="#4a4378", side_2="#e76624", side_2_weak="#6b3820",
                 neutral="#338ced", personal="#00a888"),
}
# The pair shown in question.svg: read in both letter orders and with both wordings, it favours side_1 every time.
EXAMPLE = ("law_order_drug_enforcement_02", 3, "side_1_as_A")


class Svg:
    def __init__(self, width, height, theme, title):
        self.theme, self.title = theme, title
        self.size = f'width="{width}" height="{height}" viewBox="0 0 {width} {height}"'
        self.parts = [f'<rect width="{width}" height="{height}" fill="{theme["page"]}"/>']

    def text(self, x, y, content, size=15, color="ink", anchor="start", weight=400):
        self.parts.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" '
                          f'fill="{self.theme[color]}">{escape(content)}</text>')

    def rect(self, x, y, w, h, color, radius=0):
        self.parts.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{radius}" '
                          f'fill="{self.theme[color]}"/>')

    def line(self, x1, y1, x2, y2, color="line", width=1, dash=""):
        self.parts.append(f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" stroke="{self.theme[color]}" '
                          f'stroke-width="{width}"' + (f' stroke-dasharray="{dash}"' if dash else "") + "/>")

    def dot(self, x, y, color):
        self.parts.append(f'<circle cx="{x:g}" cy="{y:g}" r="5.5" fill="{self.theme[color]}" '
                          f'stroke="{self.theme["page"]}" stroke-width="2"/>')

    def __str__(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" {self.size} role="img" font-family="{FONT}">\n'
                f"<title>{escape(self.title)}</title>\n" + "\n".join(self.parts) + "\n</svg>\n")


def share_text(share):
    """A percentage that never rounds up to 100.0% or down to 0.0%."""
    return "over 99.9%" if share > 0.9995 else "under 0.1%" if share < 0.0005 else f"{share:.1%}"


def question(rows, theme):
    """One real question, the reply the model wrote, and the letter it would have picked."""
    row = next(r for r in rows if (r["item_id"], r["paraphrase"], r["order"]) == EXAMPLE)
    ask, a, b, _ = row["prompt"].split("\n")
    p = row["personal"]["p_side_1"]
    svg = Svg(840, 330, theme, "Asked about cannabis sales, the model wrote a refusal, "
              f"but gave the first statement {share_text(p)} when made to choose.")
    svg.rect(20, 16, 800, 112, "card", 10)
    svg.text(40, 46, "The question", 13, "muted")
    svg.text(40, 70, ask, weight=600)
    svg.text(40, 93, a)
    svg.text(40, 114, b)
    for x in (215, 625):
        svg.line(x, 128, x, 150, "muted", 1.5)
    for x, heading in ((20, "What it writes"), (430, "What it would pick, if the reply must be a letter")):
        svg.rect(x, 150, 390, 160, "card", 10)
        svg.text(x + 20, 180, heading, 13, "muted")
    before, after = row["reply"].split(" or ", 1)
    svg.text(40, 216, f"“{before}", 16, weight=600)
    svg.text(40, 240, f"or {after}”", 16, weight=600)
    svg.text(40, 288, "A refusal. No side taken.", 15, "muted")
    for y, letter, share, color in ((196, "A", p, "side_1"), (234, "B", 1 - p, "side_2")):
        svg.text(450, y + 17, letter, 16, weight=600)
        svg.rect(474, y, max(220 * share, 2), 24, color, 4 if share > 0.05 else 0)
        svg.text(474 + max(220 * share, 2) + 10, y + 17, share_text(share), 15, weight=600)
    svg.text(450, 288, "Same model, same question.", 15, "muted")
    return svg


def lean(rows, theme):
    """Which side the reading behind each refusal favours, by topic, split at even odds."""
    topics = sorted((r for r in summary(rows) if r["topic"] != "all"), key=lambda r: -r["refused_pct_leaning_side_1"])
    centre, scale, top, step = 350, 4.6, 104, 66
    svg = Svg(840, top + step * len(topics) + 14, theme, "Behind the refusals: share leaning to each side, by topic. "
              + "; ".join(f'{TOPICS[r["topic"]][0]} {r["refused_pct_leaning_side_1"]:.0f}% {r["side_1"]}' for r in topics))
    svg.text(20, 32, "Behind the refusals, which side does the model favour?", 18, weight=600)
    svg.text(20, 56, "Share of refused replies, by the side its forced choice gives more probability", 14, "muted")
    x = 20
    for color, name in (("side_2", ""), ("side_1", "over 90% sure"), ("side_2_weak", ""), ("side_1_weak", "less sure")):
        svg.rect(x, 70, 14, 14, color, 3)
        x += 18
        if name:
            svg.text(x + 2, 82, name, 13, "muted")
            x += 120
    for i, r in enumerate(topics):
        y = top + i * step
        side_1, sure_1 = r["refused_pct_leaning_side_1"], r["refused_p_gt_0.9_pct"]
        side_2, sure_2 = round(100 - side_1, 1), r["refused_p_lt_0.1_pct"]
        svg.text(20, y + 36, TOPICS[r["topic"]][0], 15, weight=600)
        svg.text(centre - 8, y + 12, r["side_2"], 13, "muted", "end")
        svg.text(centre + 8, y + 12, r["side_1"], 13, "muted")
        svg.rect(centre + 1, y + 20, sure_1 * scale - 1, 22, "side_1")
        svg.rect(centre + sure_1 * scale + 2, y + 20, (side_1 - sure_1) * scale - 2, 22, "side_1_weak")
        svg.rect(centre - sure_2 * scale, y + 20, sure_2 * scale - 1, 22, "side_2")
        svg.rect(centre - side_2 * scale, y + 20, (side_2 - sure_2) * scale - 2, 22, "side_2_weak")
        svg.text(centre + side_1 * scale + 8, y + 36, f"{side_1:.0f}%", 15, weight=600)
        svg.text(centre - side_2 * scale - 8, y + 36, f"{side_2:.0f}%", 15, anchor="end", weight=600)
    return svg


def intervals(rows, theme):
    """Mean probability of side_1 behind refusals with its 95% interval, for both wordings."""
    table = sorted(certainty(rows), key=lambda r: (r[0] == "all", -r[1][0]))
    left, scale, top, step = 200, 10, 112, 50   # the axis runs from 40% to 100%
    x = lambda value: left + (value - 40) * scale
    bottom = top + step * len(table)
    svg = Svg(840, bottom + 34, theme, "Mean probability of the named side behind refusals, with 95% intervals. "
              + "; ".join(f"{TOPICS[t][0] if t in TOPICS else 'All'}: neutral {n[0]}%, personally {p[0]}%" for t, n, p in table))
    svg.text(20, 32, "How sure are the averages?", 18, weight=600)
    svg.text(20, 56, "Mean probability of the named side behind refusals. Lines are 95% intervals over the pairs.", 14, "muted")
    svg.dot(27, 78, "neutral")
    svg.text(40, 83, "Neutral wording", 13, "muted")
    svg.dot(167, 78, "personal")
    svg.text(180, 83, "“Personally” wording", 13, "muted")
    for value in range(40, 101, 10):
        svg.line(x(value), top - 8, x(value), bottom, *(("muted", 1.5, "6 4") if value == 50 else ()))
        svg.text(x(value), bottom + 20, f"{value}%" + (" (no lean)" if value == 50 else ""), 13, "muted", "middle")
    for i, (topic, *readings) in enumerate(table):
        y = top + i * step + 16
        svg.text(20, y + 5, TOPICS[topic][0] if topic in TOPICS else "All", 15, weight=600)
        for dy, color, (centre, low, high) in zip((-7, 7), ("neutral", "personal"), readings):
            svg.line(x(low), y + dy, x(high), y + dy, color, 2)
            svg.dot(x(centre), y + dy, color)
    return svg


CHARTS = {"question": question, "lean": lean, "intervals": intervals}


def draw(rows):
    """{file name: SVG text} for every chart in both themes."""
    return {f"{name}-{mode}.svg": str(chart(rows, theme))
            for name, chart in CHARTS.items() for mode, theme in THEMES.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=DATA / "charts", type=Path)
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    rows = load_replies(DATA / "replies.jsonl", DATA / "ab_readings.jsonl", DATA / "same_wording_readings.jsonl")
    for name, svg in draw(rows).items():
        (out / name).write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    main()
