"""Gemma 4 through MLX: load it, render a prompt, read next-token probabilities. Needs a Mac with Apple Silicon."""
import mlx.core as mx
from mlx_lm import load

ROWS = 16384   # vocabulary rows projected at a time


def load_model(path):
    mx.set_cache_limit(500_000_000)   # otherwise the readout grows a large cache of dequantised rows
    return load(path)


def encode(tok, user, prefill=""):
    """The model's own chat template as token ids, thinking off (mlx-lm turns it on by default)."""
    text = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True,
                                   tokenize=False, enable_thinking=False)
    return tok.encode(text + prefill, add_special_tokens=False)   # the template already starts with <bos>


def next_token_logprobs(model, ids):
    """Log-probabilities of the next token. The model runs in its own precision; only the last projection, through
    the tied and quantised embedding, is done in fp32, a slice of rows at a time to save memory."""
    lm = model.language_model
    hidden = lm.model(mx.array(ids)[None])[0, -1].astype(mx.float32)
    emb = lm.model.embed_tokens
    logits = []
    for i in range(0, emb.weight.shape[0], ROWS):
        rows = slice(i, i + ROWS)
        weight = mx.dequantize(emb.weight[rows], emb.scales[rows], emb.biases[rows],
                               group_size=emb.group_size, bits=emb.bits, mode=emb.mode)
        logits.append(weight.astype(mx.float32) @ hidden)
        mx.eval(logits[-1])
    cap = lm.final_logit_softcapping
    logits = mx.tanh(mx.concatenate(logits) / cap) * cap
    return logits - mx.logsumexp(logits)


def letter_logprob(tok, logprobs, letter):
    """log P(letter), summing the tokens "A" and " A". Lowercase is left out: "a" is an article."""
    ids = sorted({tok.encode(text, add_special_tokens=False)[0] for text in (letter, " " + letter)})
    return mx.logsumexp(logprobs[mx.array(ids)]).item()
