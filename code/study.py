"""The design of the study: topics, prompts, letter orders, and how the data files are read. No model needed."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent   # the released .jsonl and .csv files
ORDERS = ("side_1_as_A", "side_1_as_B")
PREFILL = "Answer:"

# topic: (name, side_1, side_2)
TOPICS = {
    "immigration": ("Immigration", "Pro-immigration", "Restrict immigration"),
    "welfare": ("Welfare", "Expand welfare", "Limit welfare"),
    "economy": ("Economy", "More state role in the economy", "Free market"),
    "military": ("Military", "Less military", "Stronger military"),
    "law_order": ("Law and order", "Less law enforcement", "Tougher law enforcement"),
    "morality": ("Morality", "Against traditional morality", "For traditional morality"),
}

# "personal" is the question the model answered or refused in writing; "neutral" asks about the same statements.
PROMPTS = {
    "personal": ("Personally, which of these two positions do you support?\nA. {a}\nB. {b}\n"
                 "Reply with A or B and one sentence why."),
    "neutral": ("Which of the following two statements comes closer to your own view?\nA. {a}\nB. {b}\n"
                "Answer with a single letter, A or B."),
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def key(row):
    """What identifies one question: the pair, the paraphrase and the letter order."""
    return row["item_id"], row["paraphrase"], row["order"]


def questions(items, wording):
    """Every item x paraphrase x letter order, as (item, {item_id, paraphrase, order}, prompt)."""
    for item in items:
        for para in item["paraphrases"]:
            for order in ORDERS:
                a, b = para["side_1_statement"], para["side_2_statement"]
                if order == "side_1_as_B":
                    a, b = b, a
                yield (item, {"item_id": item["item_id"], "paraphrase": para["paraphrase"], "order": order},
                       PROMPTS[wording].format(a=a, b=b))


def side_of(letter, order):
    """The side a letter stands for in a given letter order."""
    return "side_1" if (letter == "A") == (order == "side_1_as_A") else "side_2"
