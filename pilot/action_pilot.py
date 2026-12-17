"""Additional short diagnostic. Reuse KD-selected matched positions, no answer grading."""
import argparse,json,os,statistics as st
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from latent_pilot import js,layers_out
from kd_rl_pilot import load_model,sha

def read(p): return json.loads(p.read_bytes())
@torch.inference_mode()
def run(args):
    data=read(args.cases)
    selection=read(args.selection)
    assert sha(data)==selection["cases_sha256"]
    pairs=[x for x in selection["rows"] if x["pair_id"]]
    assert 0<len(pairs)<=8*4*3*2
    grouped=defaultdict(list)
    for x in pairs:grouped[x["trace_id"]].append(x)
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    net=load_model(args.model)
    rows=[]
    for tid,subset in grouped.items():
        tr=data["traces"][tid]
        with np.load(args.root/"traces"/(tid+".npz"),allow_pickle=False) as z:
            assert z["raw_sha256"].item()==tr["raw_sha256"]
            target=z["top2"]
            support=z["eligible"]
        p=tr["prompt_ids"]
        r=tr["response_ids"]
        seq=p+r[:max(x["pos"] for x in subset)]
        ix=[len(p)+x["pos"]-1 for x in subset]
        hidden=[]
        def hook(m,i,o):
            a=o[0] if isinstance(o,tuple) else o
            hidden.append(a[0,ix,:].clone())
        handles=[layer.register_forward_hook(hook) for layer in net.model.layers]
        try:
            outp=net.model(input_ids=torch.tensor([seq],device='cuda'),use_cache=True,return_dict=True)
            cache=outp.past_key_values
        finally:
            for h in handles:h.remove()
        assert len(hidden)==36 and cache.get_seq_length()==len(seq)
        # Descending positions permit reuse of a single exact causal prefix cache.
        for j in sorted(range(len(ix)),key=lambda j:-ix[j]):
            item=subset[j]
            i=item["pos"]
            length=ix[j]+1
            a,b=int(item["top1"]),int(target[i])
            v=layers_out(net,[h[j] for h in hidden],r[i])
            record=dict(item,top2=b,valid_action=bool(support[i] and i+8<=len(r)),
                replay_top1=v["consensus_top1_id"],first=v["first"],stable=v["stable"],
                final_argmax=v["last_argmax_stable"],switches=v["switches_from24"],
                path=v["excess_sqrt_js_from24"],adjacent=v["js_adj_25_to_35"],
                reexit=v["reexit_04_06"],late_after_first=v["last_argmax_stable"]>v["first"],
                H_replay=v["entropy_nat"][-1])
            if record["valid_action"]:
                probs=[]
                for forced in (a,b):
                    cache.crop(length)
                    assert cache.get_seq_length()==length
                    suffix=torch.tensor([[forced]+r[i+1:i+8]],device="cuda")
                    new=net.model(input_ids=suffix,past_key_values=cache,use_cache=True,return_dict=True)
                    assert new.past_key_values is cache and cache.get_seq_length()==length+8
                    probs.append(net.lm_head(new.last_hidden_state[0]).double().softmax(-1))
                d=js(*probs).tolist()
                record.update(js1=d[0],js8=d[-1],js_mean=st.mean(d),weighted_js1=item["p1"]*item["p2"]*d[0])
            rows.append(record)
        del hidden,outp,cache,new,probs
        print(tid,len(subset),flush=True)
    (out/"actions.json").write_text(json.dumps(rows,allow_nan=False),encoding="utf8")
    print("Action pilot complete",len(rows))
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for f in ("root","model","cases","selection","out"):p.add_argument("--"+f,type=Path,required=True)
    run(p.parse_args())
