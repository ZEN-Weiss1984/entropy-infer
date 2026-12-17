"""Offline smoke tests. If available, run a tiny untrained CPU Qwen3 too."""
import importlib.util
import unittest
import numpy as np

from probe8 import _chunks, _kind, _masks, _residuals, extract


class Tokenizer:
    eos_token_id = 1
    all_special_ids = [0, 1, 2]
    tokens = ["<pad>", "<eos>", "<|im_start|>", "<think>", "</think>",
              " x", " 7", " ×", "  ", ".", "<|control|>"]

    def get_vocab(self):
        return {s: i for i, s in enumerate(self.tokens)}

    def get_added_vocab(self):
        return {"<|control|>": 10}

    def __len__(self):
        return len(self.tokens)

    def decode(self, ids, skip_special_tokens=False):
        return self.tokens[ids[0]]


def masks(prompt, response):
    return _masks(Tokenizer(), prompt, response, [5]*len(response),
                  [6]*len(response), 28672)


def entropy(p):
    return -(p * np.log(np.maximum(p, 1e-300))).sum(-1)


def js(p, q):
    return (entropy((p + q)/2) - (entropy(p) + entropy(q))/2)/np.log(2)


class Alignment(unittest.TestCase):
    def test_causal_columns(self):
        for P in (1, 3, 6, 8, 11, 256):
            for N in (1, 3, 4, 10, 256, 28672):
                for chunk in (1, 3, 32, 256):
                    rows = []
                    for a, b, skip, offset in _chunks(P, N, chunk):
                        rows.extend((offset + i - skip, a + i) for i in range(skip, b-a))
                    self.assertEqual(rows, [(i, P-1+i) for i in range(N)])

    def test_marker_locations(self):
        # Quoted think markers in a user turn must not spill over into assistant.
        cases = [
            ([2, 3, 8], [5, 8, 4, 9, 1], [1, 1, 0, 0, 0]),
            ([2, 5], [3, 5, 8, 4, 9, 1], [0, 1, 1, 0, 0, 0]),
            # Strict opening marker; a closing marker alone is ambiguous.
            ([2, 5], [5, 8, 4], [0, 0, 0]),
            ([2, 5], [3, 8, 4], [0, 0, 0]),
            ([2, 3, 2, 5], [5, 8, 1], [0, 0, 0]),
            ([2], [3, 5, 0, 6, 10, 9], [0, 1, 0, 1, 0, 1]),
            ([2, 3], [5, 1, 6], [1, 0, 0]),
            ([2, 3], [5, 4, 3, 5], [1, 0, 0, 0]),
        ]
        for prompt, response, expected in cases:
            result = masks(prompt, response)
            np.testing.assert_array_equal(result["valid"], expected)
            np.testing.assert_array_equal(result["eligible"], expected)

    def test_eligibility_categories(self):
        result = _masks(Tokenizer(), [2, 3], [5]*8, [5, 6, 7, 8, 9, 10, 5, 6],
                        [3, 0, 5, 6, 6, 7, 11, 5], 4103)
        np.testing.assert_array_equal(result["eligible"], [0, 0, 1, 1, 1, 0, 0, 0])
        self.assertEqual(result["kind"].tolist(), [
            "letter", "digit", "operator", "space", "other", "other", "letter", "digit"])
        self.assertEqual(_kind("   −"), "operator")
        self.assertTrue(masks([3], [5])["eligible"][0])
        self.assertTrue(_masks(Tokenizer(), [3], [6], [5], [6], 4097)["eligible"][0])
        self.assertFalse(_masks(Tokenizer(), [3], [6], [5], [6], 4096)["eligible"][0])

    def test_shuffle_identity_and_js_units(self):
        rng = np.random.default_rng(42)
        q, p = rng.dirichlet(np.ones(11), 2)
        perm = rng.permutation(11)
        self.assertAlmostEqual(js(q[perm], p), js(q, p[np.argsort(perm)]))
        self.assertAlmostEqual(js(np.array([1.,0.]), np.array([0.,1.])), 1.)

    def test_hooks_removed_on_failure(self):
        class Layer:
            removed = False
            def register_forward_hook(self, fn):
                self.fn = fn
                return self
            def remove(self):
                self.removed = True
        layer = Layer()
        with self.assertRaises(ValueError):
            with _residuals([layer]) as raw:
                layer.fn(None, None, (1, None))
                layer.fn(None, None, 2)
                self.assertEqual(raw, [1, 2])
                raise ValueError()
        self.assertTrue(layer.removed)


@unittest.skipUnless(importlib.util.find_spec("torch") and
                     importlib.util.find_spec("transformers"), "needs torch + transformers")
class TinyQwen(unittest.TestCase):
    def test_against_dense_forward(self):
        import torch
        from transformers import Qwen3Config, Qwen3ForCausalLM
        old = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old)
        torch.manual_seed(427)
        model = Qwen3ForCausalLM(Qwen3Config(
            vocab_size=11, hidden_size=16, num_hidden_layers=36, head_dim=8,
            num_attention_heads=2, num_key_value_heads=1, intermediate_size=32,
            max_position_embeddings=128, initializer_range=.10,
        )).eval().cpu()
        prompt, resp = [2, 6, 7, 3], [8, 5, 7, 9, 6, 6, 5, 8, 4, 9, 1]
        result = extract(model, Tokenizer(), prompt, resp, chunk=3, block=2, check=True)
        # Compare against a one-pass oracle containing the actual next token.
        with torch.no_grad():
            full = model(torch.tensor([prompt+resp]), use_cache=False, output_hidden_states=True)
            cut = slice(len(prompt)-1, -1)
            def prob(x):
                return x[0, cut].softmax(-1).numpy().astype(float)
            p = prob(full.logits)
            raw = full.hidden_states[1:-1]
            q = np.stack([prob(model.lm_head(model.model.norm(h))) for h in raw] + [p], 1)
            q_raw = np.stack([prob(model.lm_head(h)) for h in raw]+[p],1)
            h = torch.stack(raw[-11:], 0)[..., cut, :]
            cos = torch.nn.functional.cosine_similarity(h[1:], h[:-1], dim=-1)
            want_cos = (1 - cos).mean(0)[0].numpy()
        ix = p.argsort(axis=1)[:, ::-1]
        reference = js(q, p[:, None, :])
        perm = np.random.default_rng(42).permutation(p.shape[-1])
        shuffled = js(q[:, :-1, perm], p[:, None, :])
        first = np.column_stack([shuffled <= .5, np.ones(len(resp), bool)]).argmax(1) + 1
        for name, want in {
            "H": entropy(p), "js": reference, "js_no_norm": js(q_raw,p[:,None,:]), "tail_cos": want_cos,
            "tail_js": js(q[:, -12:-2], q[:, -11:-1]).mean(1),
            "p1": p.max(1), "p2": np.sort(p, 1)[:, -2],
            "uniform_js": js(p, np.full_like(p, 1/p.shape[-1])),
        }.items():
            np.testing.assert_allclose(result[name], want, atol=3e-6, err_msg=name)
        for name, want in {"top1": ix[:,0], "top2": ix[:,1], "shuffle_c": first,
                           "pos": np.arange(len(resp))}.items():
            np.testing.assert_array_equal(result[name], want, err_msg=name)
        self.assertEqual(result["js"].shape, (len(resp), 36))
        self.assertTrue((result["js"][:, -1] == 0).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
