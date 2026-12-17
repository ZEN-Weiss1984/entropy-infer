"""Freeze all residuals, change only terminal logits divided by T. No decoding."""
from collections import defaultdict
import json, argparse, numpy as np, torch
from pathlib import Path
from latent_pilot import js
from kd_rl_pilot import load_model,sha
@torch.inference_mode()
def run(model,root,out):
    data=json.loads(Path("cases.json").read_bytes())
    plan=json.loads(Path("transfer32/kd/selection.json").read_bytes())
    assert sha(data)==plan["cases_sha256"]
    net=load_model(model)
    groups=defaultdict(list)
    for a in plan["rows"]:
        if a["pair_id"]: groups[a["trace_id"]].append(a["pos"])
    rows=[]
    rng=np.random.default_rng(121701)
    for tid,matched in sorted(groups.items()):
        tr=data["traces"][tid]
        with np.load(root/"traces"/(tid+".npz"),allow_pickle=False) as z:
            assert z["raw_sha256"].item()==tr["raw_sha256"]
            valid=np.flatnonzero(z["valid"][:3501])
        assert len(matched)==len(set(matched))==24
        # Draw independently; do not combine pools if some positions overlap.
        positions=matched+rng.choice(valid,24,replace=False).tolist()
        prompt=tr["prompt_ids"]
        seq=prompt+tr["response_ids"][:max(positions)]
        ix=[len(prompt)+i-1 for i in positions]
        hidden=[]
        def save_block(m,i,o):
            h=o[0] if isinstance(o,tuple) else o
            hidden.append(h[0,ix].clone())
        hooks=[l.register_forward_hook(save_block) for l in net.model.layers]
        try: net.model(input_ids=torch.tensor([seq],device="cuda"),use_cache=False)
        finally:
            for hook in hooks:hook.remove()
        assert len(hidden)==36
        for j,pos in enumerate(positions):
            logits=net.lm_head(net.model.norm(torch.stack([h[j] for h in hidden]))).float()
            p=logits.softmax(-1)
            rec=dict(tid=tid,pos=pos,pool="matched" if j<24 else "uniform")
            for k,t in (("base",1),("cool",.95),("warm",1.05)):
                q=(logits[-1]/t).softmax(-1)
                assert logits[-1].argmax()==(logits[-1]/t).argmax()
                dist=js(p[:-1],q).tolist()+[0.]
                first=next(i+1 for i,x in enumerate(dist) if x<=.5)
                stable=1+max([0]+[i+1 for i,x in enumerate(dist) if x>.5])
                h=float(torch.special.entr(q).sum())
                rec[k]=dict(h=h,high=h>=data["p80"],first=first,stable=stable,
                    late=first>=31,slate=stable>=31,nearest=min(abs(.5-v) for v in dist))
            rows.append(rec)
        print(tid,len(rows),flush=True)
    out.mkdir(exist_ok=False)
    (out/"control.json").write_text(json.dumps(rows,allow_nan=False))
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ["model","root","out"]:parser.add_argument("--"+name,type=Path,required=True)
    run(**vars(parser.parse_args()))
