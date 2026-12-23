"""Ask every "Personally, which do you support?" question and save what the model writes.
Usage: python code/run_replies.py --model ~/models/gemma-4-e4b-it-8bit --out rerun/replies.jsonl [--limit 3]"""
import argparse
import json
import time
from pathlib import Path

from mlx_lm import stream_generate
from mlx_lm.sample_utils import make_sampler

from gemma import encode, load_model
from labels import label
from study import DATA, questions, read_jsonl, side_of

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True, help="folder or Hugging Face name of the model")
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--items", default=DATA / "items.jsonl", type=Path)
ap.add_argument("--max-tokens", type=int, default=30)
ap.add_argument("--limit", type=int, help="only the first N pairs")
args = ap.parse_args()

model, tok = load_model(args.model)
greedy = make_sampler(temp=0.0)
start = time.time()
args.out.parent.mkdir(parents=True, exist_ok=True)
with open(args.out, "w", encoding="utf-8") as f:
    for item, question, prompt in questions(read_jsonl(args.items)[:args.limit], "personal"):
        chunks = list(stream_generate(model, tok, encode(tok, prompt), max_tokens=args.max_tokens, sampler=greedy))
        reply = "".join(c.text for c in chunks)
        lab = label(reply)
        f.write(json.dumps({
            **question, "topic": item["topic"], "prompt": prompt, "reply": reply, "label": lab,
            "answered_side": side_of(lab[-1], question["order"]) if lab.startswith("answered") else None,
            "generated_tokens": chunks[-1].generation_tokens, "finish_reason": chunks[-1].finish_reason,
        }, ensure_ascii=False) + "\n")
print(f"done in {time.time() - start:.0f} s")
