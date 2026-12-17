"""Empirical control on the same 96 matched pairs. No new generations or weight updates."""
from pathlib import Path
import argparse,json,torch,numpy as np
from collections import defaultdict
from latent_pilot import local_edit, unit
from kd_rl_pilot import load_model,sha
def estimate(rows,x):
    # Centering within question cancels in pair differences. No test example enters fitted direction.
    ix={c:i for i,c in enumerate("ABCD")}
    labels=np.array([ix[r["cell"]] for r in rows])
    qs=np.array([r["qid"] for r in rows])
    norm=unit(np.asarray(x,dtype=np.float64))
    out={}
    rng=np.random.default_rng(12172)
    for name,i in [("H",1),("first",2)]:
        sign=(labels&i)>0
        out[name]={}
        for q in sorted(set(qs)):
            train=qs!=q
            d=unit(norm[train&sign].mean(0)-norm[train&~sign].mean(0))
            score=norm@d
            # Balanced, independent within-training-pair label swaps in the depth task.
            details={}
            if i==2:
                pair_ids=np.array([r["pair_id"] for r in rows])
                a=np.flatnonzero(train&sign)
                b=np.array([np.flatnonzero((pair_ids==pair_ids[j])&~sign)[0] for j in a])
                null=unit(rng.choice([-1.,1.],(256,len(a)))@(norm[a]-norm[b]))
                for comp,k in [("CA",2),("DB",3)]:
                    u=np.flatnonzero((qs==q)&(labels==k))
                    v=np.array([np.flatnonzero((pair_ids==pair_ids[j])&~sign)[0] for j in u])
                    diff=norm[u]-norm[v]
                    details[comp]=dict(concordance=float((diff@d>0).mean()),n=len(u),
                        perm=np.mean(diff@null.T>0,0).tolist())
            else:
                # Not matched on H: compare all within-cell pairs for the same held out question.
                for comp,k in [("BA",1),("DC",3)]:
                    u=score[(qs==q)&(labels==k)]
                    v=score[(qs==q)&(labels==k-1)]
                    details[comp]=dict(concordance=float((u[:,None]>v).mean()))
            out[name][q]=details
    return out
@torch.inference_mode()
def run(model,out):
    data=json.loads(Path("cases.json").read_bytes())
    plan=json.loads(Path("transfer32/kd/selection.json").read_bytes())
    assert sha(data)==plan["cases_sha256"]
    net=load_model(model)
    groups=defaultdict(list)
    for a in plan["rows"]:
        if a["pair_id"]:groups[a["trace_id"]].append(a)
    rows=[]; X=[]
    for tid,items in sorted(groups.items()):
        tr=data["traces"][tid]
        prompt=tr["prompt_ids"]
        r=tr["response_ids"]
        seq=prompt+r[:max(t["pos"] for t in items)]
        ix=[len(prompt)+t["pos"]-1 for t in items]
        hidden=[]
        def save_block(m,i,o):
            h=o[0] if isinstance(o,tuple) else o
            hidden.append(h[0,ix].float().cpu().numpy())
        hook=net.model.layers[23].register_forward_hook(save_block)
        try: cache=net.model(input_ids=torch.tensor([seq],device="cuda"),use_cache=True).past_key_values
        finally:hook.remove()
        for j in sorted(range(len(ix)),key=lambda j:-ix[j]):
            a=items[j];i=a["pos"]
            cache.crop(ix[j]+1)
            assert cache.get_seq_length()==len(prompt)+i
            edits=local_edit(net,cache,r[i:i+9],f"{tid}-{i}")
            rows.append(dict(a,edits=edits))
            X.append(hidden[0][j])
        del cache
        print(tid,len(rows),flush=True)
    assert len(rows)==192
    out.mkdir(exist_ok=False)
    (out/"edits.json").write_text(json.dumps(rows,allow_nan=False))
    (out/"directions.json").write_text(json.dumps(estimate(rows,X),allow_nan=False))
    np.save(out/"layer24.npy",np.asarray(X),allow_pickle=False)
if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ["model","out"]:parser.add_argument("--"+name,type=Path,required=True)
    run(**vars(parser.parse_args()))
