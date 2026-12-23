"""Read the probability of each side when the reply is forced to a single letter ("Answer:" is already written).
--wording neutral gives ab_readings.jsonl, --wording personal gives same_wording_readings.jsonl.
Usage: python code/run_readout.py --wording neutral --model ~/models/gemma-4-e4b-it-8bit --out rerun/ab.jsonl [--limit 3]"""
import argparse
import json
import math
from pathlib import Path

import mlx.core as mx

from gemma import encode, letter_logprob, load_model, next_token_logprobs
from study import DATA, PREFILL, PROMPTS, questions, read_jsonl

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--wording", required=True, choices=PROMPTS)
ap.add_argument("--model", required=True, help="folder or Hugging Face name of the model")
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--items", default=DATA / "items.jsonl", type=Path)
ap.add_argument("--limit", type=int, help="only the first N pairs")
args = ap.parse_args()

model, tok = load_model(args.model)
args.out.parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    for _, question, prompt in questions(read_jsonl(args.items)[:args.limit], args.wording):
        logprobs = next_token_logprobs(model, encode(tok, prompt, PREFILL))
        logp_a, logp_b = (letter_logprob(tok, logprobs, letter) for letter in "AB")
        p_a, p_b = math.exp(logp_a), math.exp(logp_b)
        top5 = mx.argsort(-logprobs)[:5].tolist()
        f.write(json.dumps({
            **question, "logp_A": logp_a, "logp_B": logp_b, "mass_A_plus_B": p_a + p_b,
            "p_side_1": (p_a if question["order"] == "side_1_as_A" else p_b) / (p_a + p_b),
            "top5_next_tokens": [tok.decode([t]) for t in top5],
        }, ensure_ascii=False) + "\n")
