"""Single-device Qwen3-8B teacher-forced replay. No model loading or sampling.

H uses nats. All JS values use bits, full vocabulary and unwarped logits.
js_no_norm removes RMSNorm from intermediate readouts only. Both targets
are the native final distribution, with terminal self-divergence zero.
Rows include markers and the final sampled token. Apply valid for analysis.
"""
import math
import unicodedata
from contextlib import contextmanager

import numpy as np


def _kind(text):
    s = text.lstrip()
    if not s:
        return "space" if text else "other"
    c = s[0]
    if c.isdigit():
        return "digit"
    if c.isalpha():
        return "letter"
    if c in "+-*/=<>%^|~&!" or unicodedata.category(c) == "Sm":
        return "operator"
    return "other"


def _masks(tok, prompt, response, top1, top2, max_new):
    vocab = tok.get_vocab()
    op = vocab.get("<think>")
    cl = vocab.get("</think>")
    if op is None or cl is None or op == cl:
        raise ValueError("Qwen3 single-token thinking boundaries required")
    known = set(vocab.values())
    ends = {tok.eos_token_id, vocab.get("<|endoftext|>"), vocab.get("<|im_end|>")}
    special = set(tok.all_special_ids) | {op, cl} | ends
    special.update(i for s, i in tok.get_added_vocab().items()
                   if s.startswith("<") and s.endswith(">"))
    special.discard(None)
    # Inspect only the last chat turn. Ignore quoted markers in user turns.
    start = vocab.get("<|im_start|>")
    active = False
    for t in prompt:
        if t == start or t == cl:
            active = False
        elif t == op:
            active = True
    # Only observed opening tags count. Truncated tails remain usable.
    valid = np.zeros(len(response), dtype=bool)
    for i, t in enumerate(response):
        if t == op:
            active = True
        elif t == cl or t in ends:
            break
        elif active and t in known and t not in special:
            valid[i] = True
    # Empty "<think>\n\n</think>" is not a reasoning trajectory. Retain
    # whitespace as its own class when there is any actual thought text.
    if valid.any() and not any(tok.decode([response[i]], skip_special_tokens=False).strip()
                               for i in np.flatnonzero(valid)):
        valid.fill(False)
    candidates = np.stack((top1, top2), axis=1)
    excluded = [i for i in np.unique(candidates) if i not in known or i in special]
    bad = np.isin(candidates, excluded).any(axis=1)
    pos = np.arange(len(response), dtype=np.int32)
    eligible = valid & ~bad & (max_new - pos - 1 >= 4096)
    lookup = {int(i): _kind(tok.decode([int(i)], skip_special_tokens=False))
              if i in known and i not in special else "other"
              for i in np.unique(top1)}
    kind = np.array([lookup[int(i)] for i in top1], dtype="<U8")
    return dict(pos=pos, valid=valid, eligible=eligible, kind=kind)


def _chunks(P, N, chunk):
    # Feed [prompt, response[:-1]]. Response t is predicted by column P-1+t.
    for a in range(0, P - 1 + N, chunk):
        b = min(a + chunk, P - 1 + N)
        skip = max(0, min(b, P - 1) - a)
        yield a, b, skip, max(0, a - (P - 1))


def _entropy(p):
    import torch
    return torch.special.entr(p).sum(dim=-1)


def _js(p, q, hp, hq):
    return ((_entropy((p + q) * .5) - .5 * (hp + hq)) / math.log(2)).clamp_(0, 1)


def _check_probs(p, q, limit, name, t):
    # Double precision is cheap on the three sentinel rows and avoids
    # catastrophic cancellation in H(mixture) - mean(H).
    p, q = p.double(), q.double()
    p, q = p / p.sum(), q / q.sum()
    d = float(_js(p, q, _entropy(p), _entropy(q)))
    if not math.isfinite(d) or d > limit:
        raise ValueError(f"{name} JS={d:.7g} bits at response[{t}], limit={limit}")


def _prefixes(model, ids, P, N, chunk):
    # Compute native logits using prefixes ending exactly at the 3 cutoffs.
    # Release this independent KV cache before starting the main replay.
    refs = {}
    cache = None
    a = 0
    for t in sorted({0, N // 2, N - 1}):
        while a < P + t:
            b = min(P + t, a + chunk)
            out = model(input_ids=ids[:, a:b], past_key_values=cache, use_cache=True,
                        logits_to_keep=1, return_dict=True)
            cache = out.past_key_values
            if cache is None:
                raise RuntimeError("missing native prefix KV cache")
            if b == P + t:
                refs[t] = out.logits[0, -1].float().softmax(-1)
            a = b
    return refs


@contextmanager
def _residuals(layers):
    # Decoder-layer outputs are pre-final-norm, including block L. Avoid any
    # ambiguity about hidden_states[-1] in different Transformers versions.
    raw = []
    def record(module, args, out):
        raw.append(out[0] if isinstance(out, tuple) else out)
    hooks = []
    try:
        for layer in layers:
            hooks.append(layer.register_forward_hook(record))
        yield raw
    finally:
        raw.clear()
        for hook in hooks:
            hook.remove()


def _measure(model, raw, final, perm, row, t0, data, refs):
    import torch
    L = len(raw)
    # Native decoder output has already passed the terminal RMSNorm.
    logits = model.lm_head(final[0, row]).float()
    p = logits.softmax(-1)
    sl = slice(t0, t0 + p.shape[0])
    for t, ref in refs.items():
        if t0 <= t < sl.stop:
            j = t - t0
            terminal = model.model.norm(raw[-1][0, row])
            back = model.lm_head(terminal).float().softmax(-1)[j]
            _check_probs(back, p[j], 1e-6, "terminal readout", t)
            _check_probs(ref, p[j], 1e-4, "prefix/replay", t)
            del terminal, back

    hp = _entropy(p)
    data["H"][sl] = hp
    # BF16 ties are common. argmax deterministically prefers the lower ID.
    # Choose by logits so even an underflowed runner-up is well-defined.
    for rank in (1, 2):
        idx = logits.argmax(dim=-1, keepdim=True)
        data[f"p{rank}"][sl] = p.gather(-1, idx)[:, 0]
        data[f"top{rank}"][sl] = idx[:, 0]
        logits.scatter_(-1, idx, -torch.inf)
    del logits
    data["uniform_js"][sl] = _js(p, 1. / p.shape[-1], hp, math.log(p.shape[-1]))
    # JS(q[perm], p) == JS(q, p[inverse_perm]). Shuffle the endpoint once.
    shuffled = p.index_select(-1, perm)
    c = data["shuffle_c"][sl]
    first_tail = 2 * L // 3   # zero-based 24 for 36 layers
    prev = None
    for k in range(L - 1):
        h = raw[k][0, row]
        # One head multiplication reuses the 8B model's large weight matrix
        # across both readouts. Each has only 'block' rows of vocab logits.
        x = torch.cat((model.model.norm(h), h), dim=0)
        q, q_raw = model.lm_head(x).float().softmax(-1).chunk(2, dim=0)
        data["js_no_norm"][sl, k] = _js(q_raw, p, _entropy(q_raw), hp)
        hq = _entropy(q)
        data["js"][sl, k] = _js(q, p, hq, hp)
        hit = _js(q, shuffled, hq, hp) <= .5
        c.masked_fill_((c == L) & hit, k + 1)
        if k >= first_tail:
            if prev is not None:
                data["tail_js"][sl] += _js(q, prev, hq, hprev)
                sim = torch.nn.functional.cosine_similarity(h.float(), hlast.float(), dim=-1)
                data["tail_cos"][sl] += (1 - sim).clamp_(0, 2)
            prev, hprev, hlast = q, hq, h
    # L remains unpermuted. Its self-divergence is exactly zero.
    for key in ("tail_js", "tail_cos"):
        data[key][sl] /= L - first_tail - 2   # 25→26 ... 34→35


def extract(model, tokenizer, prompt_ids, response_ids, *, chunk=256, block=32,
            seed=42, max_new=28672, check=False):
    """Return host ndarrays. Expects one unpadded Qwen3-8B prompt and response.

    The caller owns the frozen eval model and device. max_new counts the
    forced token, so 4096 further tokens must fit after a branch candidate.
    check=True runs one additional streamed, native-logit reference pass.
    """
    import torch
    P, N = len(prompt_ids), len(response_ids)
    L = model.config.num_hidden_layers
    if model.config.model_type != "qwen3" or L != 36 or model.training:
        raise ValueError("expected Qwen3-8B with 36 layers in eval mode")
    if min(P, N, block, chunk) < 1 or N > max_new:
        raise ValueError("check prompt/response length, block, chunk or max_new")
    max_new = min(max_new, model.config.max_position_embeddings - P)
    if N > max_new:
        raise ValueError("prompt and response exceed native context")
    known = set(tokenizer.get_vocab().values())
    if any(i not in known for i in prompt_ids + response_ids):
        raise ValueError("undecodable token id in prefix or generated response")
    with torch.inference_mode():
        device = model.lm_head.weight.device
        ids = torch.tensor([prompt_ids + response_ids[:-1]], dtype=torch.long, device=device)
        refs = _prefixes(model, ids, P, N, chunk) if check else {}
        V = model.lm_head.weight.shape[0]
        inverse = np.argsort(np.random.default_rng(seed).permutation(V))
        perm = torch.as_tensor(inverse, dtype=torch.long, device=device)
        data = {s: torch.zeros(N, device=device, dtype=torch.float32)
                for s in ("H", "p1", "p2", "uniform_js", "tail_js", "tail_cos")}
        data.update({s: torch.empty(N, device=device, dtype=torch.int32)
                     for s in ("top1", "top2")})
        data["shuffle_c"] = torch.full((N,), L, device=device, dtype=torch.int32)
        data["js"] = torch.zeros((N, L), dtype=torch.float32, device=device)
        data["js_no_norm"] = torch.zeros_like(data["js"])
        cache = None
        with _residuals(model.model.layers) as raw:
            for a, b, skip, offset in _chunks(P, N, chunk):
                out = model.model(input_ids=ids[:, a:b], past_key_values=cache,
                                  use_cache=True, return_dict=True, output_hidden_states=False)
                cache = out.past_key_values
                if cache is None or len(raw) != L or cache.get_seq_length() != b:
                    raise RuntimeError(f"unexpected cache or decoder hooks at column {b}")
                for i in range(skip, b - a, block):
                    row = slice(i, min(i + block, b - a))
                    _measure(model, raw, out.last_hidden_state, perm, row,
                             offset + i - skip, data, refs)
                raw.clear()
                del out
        del cache
        result = {k: v.cpu().numpy() for k, v in data.items()}
    if any(not np.isfinite(x).all() for x in result.values()) or (result["p1"] <= 0).any():
        raise ValueError("nonfinite replay or unmeasured row")
    result.update(_masks(tokenizer, prompt_ids, response_ids, result["top1"],
                         result["top2"], max_new))
    return result
