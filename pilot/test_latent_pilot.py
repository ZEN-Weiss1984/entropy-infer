"""Synthetic CPU checks. No questions, model downloads, or GPUs needed."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
import latent_pilot as lp


class LatentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old=torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(1217)
        cls.m=Qwen3ForCausalLM(Qwen3Config(
            num_hidden_layers=36, hidden_size=16, intermediate_size=32,
            head_dim=8, num_attention_heads=2, num_key_value_heads=1,
            vocab_size=50,max_position_embeddings=128,initializer_range=.08
        )).eval().cpu()
        cls.prefix=[1,2,9,18,2,20,17]
        cls.x=[13,18,9,11,20,8,17,2,31]

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.old)

    @torch.inference_mode()
    def test_causal_boundary_and_recovery(self):
        hs,kv,p=lp.prefill(self.m,self.prefix,chunk=3)
        v=lp.layers_out(self.m,hs,self.x[0])
        self.assertEqual(len(v["adjacent_js_bit"]),35)
        self.assertEqual(len(v["layer_top1"]),36)
        self.assertGreaterEqual(v["excess_sqrt_js_from24"],-1e-8)
        self.assertGreaterEqual(v["stable"],v["first"])
        self.assertLessEqual(v["last_argmax_stable"],36)
        full=self.m(torch.tensor([self.prefix+self.x]),use_cache=False,output_hidden_states=True)
        n=len(self.prefix)
        q=full.logits[0,n-1].softmax(-1)
        torch.testing.assert_close(q,p)
        self.assertAlmostEqual(v["actual_token_probs"][-1],q[self.x[0]].item(),places=5)
        clean=lp.value(kv,-1).clone()
        # Independent hand-edit and one-pass next-token readout as a reference.
        lp.value(kv,-1).mul_(.90)
        y,_=lp.forward(self.m,torch.tensor([self.x[:-1]]),kv)
        delta=lp.compare_future(full.logits[0,n:n+8],self.m.lm_head(y),torch.tensor(self.x[1:]))
        kv.crop(n)
        lp.value(kv,-1).copy_(clean)
        got=lp.local_edit(self.m,kv,self.x,"example")
        self.assertEqual(kv.get_seq_length(),n)
        self.assertTrue(torch.equal(lp.value(kv,-1),clean))
        self.assertGreater(got["source"]["mean_js"],0.)
        self.assertLess(got["restored"]["mean_js"],1e-10)
        np.testing.assert_allclose(got["source"]["js_bits"],delta["js_bits"],atol=5e-8)
        np.testing.assert_allclose(got["source"]["nll_delta_nat"],delta["nll_delta_nat"],atol=5e-6)
        for k in ("adjacent","isotropic"):
            self.assertAlmostEqual(got[k]["actual_l2"],got["source"]["actual_l2"],places=5)

    def test_question_holdout(self):
        rng=np.random.default_rng(12345)
        f={str(i):{k:rng.normal(size=16) for k in "ABCD"} for i in range(4)}
        v1,scores=lp.directions(f)
        self.assertEqual(len(scores["depth"]["by_question"]),4)
        f["1"]={k:rng.normal(size=16) for k in "ABCD"}
        v2,_=lp.directions(f)
        for k in ("entropy","depth"):
            np.testing.assert_array_equal(v1["1"][k],v2["1"][k])
            self.assertFalse(np.allclose(v1["0"][k],v2["0"][k]))
        f.pop("0")
        self.assertFalse(lp.directions(f)[0])

    @torch.inference_mode()
    def test_steering(self):
        u=lp.unit(np.arange(16,dtype=float)-5.)
        arms=lp.steer(self.m,self.prefix,self.x,{"test":u,"reverse":-u})
        self.assertEqual(arms["test_plus"],arms["reverse_minus"])
        self.assertEqual(arms["test_minus"],arms["reverse_plus"])
        self.assertGreater(arms["test_plus"]["js_clean_bit"],0)
        self.assertEqual(len(self.m.model.layers[23]._forward_hooks),0)

    def test_mini_workflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/"primary"
            (root/"analysis").mkdir(parents=True)
            (root/"raw").mkdir()
            lp.save(root/"analysis/thresholds.json",{"p80":.5})
            t=root/"raw"/"t.json"
            tr=dict(tokens=self.x+[3]*8,prompt_ids=self.prefix,qid="q",truncated=False)
            lp.save(t,tr)
            rows=[dict(qid="q",trace_id="t",case_id="case"+k,cell=k,token_id=self.x[i],
                       H=.6 if k in "BD" else .4,depth=31 if k in "CD" else 25,
                       top1=7,pos=i,budgeted=True) for i,k in enumerate("ABCD")]
            doc=dict(cases=rows,traces={"t":dict(response_ids=tr["tokens"],raw_sha256=lp.sha(t),**tr)},
                     regime="primary",p80=.5)
            jobs,_=lp.choose(root,doc)
            self.assertEqual(len(jobs),4)
            self.assertEqual(jobs[1][1],self.prefix+[self.x[0]])
            stats=lp.execute(self.m,jobs,.5,root)
            self.assertEqual(stats["directions"]["status"],"insufficient_quartets")
            self.assertEqual(set(stats["cells"]),set("ABCD"))
            json.dumps(stats,allow_nan=False)
            self.assertEqual(len((root/"latent_cases.jsonl").read_text().splitlines()),4)
            rows[0]["token_id"]+=1
            with self.assertRaises(ValueError):
                lp.choose(root,doc)


if __name__=="__main__":
    unittest.main()
