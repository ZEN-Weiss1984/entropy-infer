"""CPU regression tests. No hub, real model or credentials required."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import kd_rl_pilot as p


def archive():
    h=[.03,.03,.3,.3,.6,.6,.95,.95]
    n=len(h)
    js=np.ones((n,36),dtype=np.float32)
    js[::2,30:]=0
    js[1::2,29:]=0
    return dict(H=np.array(h), js=js, p1=np.full(n,.7), p2=np.full(n,.2),
                top1=np.full(n,3), kind=np.full(n,"digit"),valid=np.ones(n,dtype=bool),
                raw_sha256="hash",qid="aime24-x",pos=np.arange(n))


def tr():
    return dict(dataset="aime24",qid="aime24-x",raw_sha256="hash",
                response_ids=[4,6,7,3,5,4,7,3],prompt_ids=[1,2,3])


def tiny():
    from transformers import Qwen3Config,Qwen3ForCausalLM
    return Qwen3ForCausalLM(Qwen3Config(vocab_size=15,hidden_size=16,
                   num_hidden_layers=4,intermediate_size=24,num_attention_heads=2,
                   num_key_value_heads=1,head_dim=8,tie_word_embeddings=False,
                   max_position_embeddings=128)).eval().requires_grad_(False)


class TestKDRL(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(11)

    def test_pairing_kinds_bins_and_budget(self):
        raw=archive()
        rows=p.paired_records("aime24-x-00",raw,tr(),.54,9,3)
        self.assertEqual(len(rows),8)
        self.assertEqual([v["cell"] for v in rows],list("CACADBDB"))
        self.assertEqual(sorted(set(r["bin"] for r in rows)),["high","low","near","zero"])
        raw["kind"][0]="other"
        self.assertEqual(len(p.paired_records("aime24-x-00",raw,tr(),.54,6,3)),4)

    def test_kd_e2e(self):
        net=tiny().bfloat16()
        tid="aime24-x-00"
        row=dict(p.paired_records(tid,archive(),tr(),.54,9,3)[0],case_id="demo")
        with tempfile.TemporaryDirectory() as name:
            root=Path(name)
            (root/"traces").mkdir()
            np.savez(root/"traces"/(tid+".npz"),**archive())
            data=dict(regime="primary",traces={tid:tr()},cases=[row],p80=.54)
            p.save(root/"cases.json",data)
            a=SimpleNamespace(root=root,cases=root/"cases.json",out=root/"out",limit=3500,
                              stage="teacher",teacher="teacher",student="student",pairs_per_bin=3)
            with patch.object(p,"model_meta",return_value=(None,dict(vocab_sha="same"))), \
                    patch.object(p,"load_model",return_value=net):
                p.kd(a)
                a.stage="student"
                p.kd(a)
                p.kd(a)
                s=p.read(a.out/"kd/summary.json")
                self.assertEqual(s["cells"]["paired_C"]["n"],2)
                self.assertEqual(s["cells"]["human_C"]["n"],1)
                self.assertEqual(s["paired_deltas"]["DB"]["means"]["kl"],0)
                self.assertEqual(s["cells"]["paired_D"]["means"]["agree"],1)
                data["p80"]=.58
                p.save(root/"cases.json",data)
                with self.assertRaisesRegex(ValueError,"selection changed"):
                    p.kd(a)

    def test_alignment_and_kl(self):
        net=tiny()
        r=tr()
        pos=[0,1,6,7]
        oracle=net(input_ids=torch.tensor([r["prompt_ids"]+r["response_ids"]])).logits[0]
        scores=p.logit_rows(net,r,pos)
        torch.testing.assert_close(scores,oracle[[i+2 for i in pos]],atol=1e-6,rtol=1e-6)
        a,b=torch.tensor([[0.,2.]]),torch.tensor([[2.,0.]])
        x=p.compare(a,b,[1])[0]
        self.assertEqual(x["agree"],0)
        self.assertAlmostEqual(x["kl"],2*np.tanh(1.))
        self.assertAlmostEqual(x["nll_s"]-x["nll_t"],2.)

    def test_reward_and_groups(self):
        self.assertEqual(p.numeric_score(r"\boxed{49}</think>\boxed{-003}","-3",False)[0],1)
        self.assertEqual(p.numeric_score(r"</think>\boxed{40}","41",False)[0],0)
        for text,truncated in [(r"</think>\boxed{4}",True),(r"\boxed{4}",False),
                               (r"</think>\boxed{4}\boxed{\frac{8}{2}}",False)]:
            self.assertIsNone(p.numeric_score(text,"4",truncated)[0])
        grouped=p.select_mixed([dict(qid="math500-a",reward=y) for y in (None,0,1)]
                             +[dict(qid="math500-b",reward=1)])
        self.assertEqual([r["adv"] for r in grouped["math500-a"]],[-1.,1.])
        self.assertEqual(set(grouped),{"math500-a"})
        with self.assertRaisesRegex(ValueError,"non-MATH"):
            p.select_mixed([dict(qid="aime24-a",reward=0)])

    def test_rl_plan_disjoint(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/"data").mkdir()
            qs=[dict(dataset="math500",qid=f"math500-{i}",answer=str(i)) for i in range(15)]
            qs.extend([dict(dataset="math500",qid="math500-15",answer=r"\frac{4}{3}"),
                       dict(dataset="aime24",qid="aime24-5",answer="10")])
            (root/"data/questions.jsonl").write_text("".join(json.dumps(q)+"\n" for q in qs))
            sets=p.rl_plan(root/"runs/primary")
            self.assertEqual([len(sets[k]) for k in ["train","cal","anchor"]],[8,2,2])
            self.assertEqual(len({q["qid"] for v in sets.values() for q in v}),12)
            self.assertTrue(all(q in qs[:15] for v in sets.values() for q in v))

    def test_one_step_matches_autograd(self):
        net=tiny()
        tok=SimpleNamespace(get_vocab=lambda:{"<think>":2,"</think>":9},
                            all_special_ids=[2,9],eos_token_id=0,pad_token_id=0)
        x=p.features(net,tok,dict(tr(),adv=1.,rep=0),8)
        initial=p.assign(x,p.metrics(net,x),.5)
        self.assertEqual(initial["hs"].shape,(4,8,16))
        initial["cell"]=np.arange(8)%4
        second=dict(initial,rep=1,adv=-1.,actual=(initial["actual"]+1)%15)
        A=torch.randn(16,4)
        grads,counts=p.first_step(net,{"q":[initial,second]},A)
        self.assertEqual(set(counts.values()),{4})
        for k,g in grads.items():
            B=torch.zeros(4,16,requires_grad=True)
            objective=0.
            for r in [initial,second]:
                ix=p.update_rows(r)[k]
                h=r["hs"][-1][ix].clone()
                lp=net.lm_head(h+h@A@B).log_softmax(-1)
                objective+=lp.gather(1,r["actual"][ix,None]).mean()*r["adv"]/2
            objective.backward()
            torch.testing.assert_close(g,B.grad)
        x0=p.assign(x,p.metrics(net,x),.5)
        report=p.anchor_report(net,[x0],.5,A,grads["D"])
        self.assertEqual(sum(map(sum,report["anchors"][0]["transition_ABCD"])),8)


if __name__=="__main__":
    unittest.main()
