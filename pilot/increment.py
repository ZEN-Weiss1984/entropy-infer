"""Exploratory fixed-ridge LOQO on a small H-stratified sample. No LM updates."""
from pathlib import Path
import json,math,numpy as np,sys
from collections import defaultdict
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path("results/pilot")
def read(name):return json.loads((p/name).read_bytes())
def rows(name):return list(map(json.loads,(p/name).read_bytes().splitlines()))
def idx(x):return x["trace_id"],x["pos"]
tests=read("probeaction/actions.json")
kd={idx(o):o["kl"] for o in read("transfer32/kd/positions.json") if o["pair_id"]}
edit={idx(o):o["edits"]["source"]["mean_js"] for o in read("matched/edits.json")}
assert len(kd)==len(edit)==len(tests)==192
qs=np.array([o["qid"] for o in tests])
kinds=sorted(set(t["kind"] for t in tests))
names=["JS1","JS8","KL","V"]
y=np.array([[o["js1"],o["js8"],kd[idx(o)],edit[idx(o)]] for o in tests])
def inputs(o,arm):
    v=[o["H"],o["p1"],o["p2"],o["pos"]/3500]+[float(o["kind"]==k) for k in kinds]+[float(o["bin"]==k)for k in ["low","near","high"]]
    if arm=="adjacent":v.append(o["adjacent"])
    if arm=="late":v.extend([float(o["depth"]>=31),float(o["cell"]=="D")])
    if arm=="first":v.append(o["depth"])
    if arm=="stable":v.append(o["stable"])
    return v
result={}
for arm in ["base","late","first","stable","adjacent"]:
    X=np.asarray([inputs(o,arm) for o in tests])
    loss=[]
    for q in sorted(set(qs)):
        tr=qs!=q
        x=(X-X[tr].mean(0))/np.maximum(X[tr].std(0),1e-8)
        t=y[tr].mean(0)
        w=np.linalg.solve(x[tr].T@x[tr]+10*np.eye(x.shape[1]),x[tr].T@(y[tr]-t))
        loss.append(((x[~tr]@w+t-y[~tr])**2).mean(0))
    loss=np.array(loss)
    if arm=="base":ref=loss
    result[arm]={name:dict(loss=loss[:,i].tolist(),mean=float(loss[:,i].mean()),
        gain=float(1-loss[:,i].mean()/ref[:,i].mean()),positive=int((loss[:,i]<ref[:,i]).sum())) for i,name in enumerate(names)}
# The top two contribution to the T=1 categorical logit gradient, 2*(p1*p2)^2 *(Q1-Q2)^2.
# Keep the old split halves to avoid upward bias for squared differences. No policy updates.
base="../runs/primary/analysis/"
scores={o["pair_id"]:o for o in rows(base+"pair_scores.jsonl")}
pairs=rows(base+"pairs.jsonl")
rng=np.random.default_rng(121713)
result["grad"]={}
for comp in ["DB","CA"]:
    sub=sorted((o for o in pairs if o["contrast"]==comp),key=lambda o:o["qid"])
    assert len(sub)==len({x["qid"] for x in sub})==60
    arr=np.array([[2*(o[s]["p1"]*o[s]["p2"])**2*scores[o["pair_id"]][s][0] for s in ["left","right"]] for o in sub])
    delta=arr[:,0]-arr[:,1]
    sample=[]
    for dataset in ["aime24","aime25"]:
        v=np.array([t for o,t in zip(sub,delta) if o["dataset"]==dataset])
        assert len(v)==30
        sample.append(rng.choice(v,(2000,len(v))).mean(1))
    result["grad"][comp]={"cell_means":arr.mean(0).tolist(),"diff":float(delta.mean()),
                    "ci95":np.quantile(np.mean(sample,axis=0),[.025,.975]).tolist()}
(p/"increment.json").write_text(json.dumps(result,indent=2,allow_nan=False))
for k,v in result.items():
    if k=="grad":print(v)
    else:print(k,[(a,round(100*b["gain"],3),b["positive"]) for a,b in v.items()])
