"""Leave-one-question-out prediction from frozen trace statistics. No model calls."""
from pathlib import Path
from collections import defaultdict
import numpy as np,json
P=Path("../runs/primary/traces")
h80=json.loads(Path("cases.json").read_bytes())["p80"]
edges={"H":[1e-6,.0001,.001,.01,.05,.10,.20,.35,h80,.70,1.,1.5,2.],
       "one_minus_p1":[1e-7,1e-5,.0001,.001,.01,.03,.05,.10,.15,.20,.30,.40,.50],
       "H_binary":[h80]}
groups=defaultdict(list)
for file in sorted(P.glob("aime2[45]-*.npz")):
    with np.load(file,allow_pickle=False) as d:
        q=d["qid"].item()
        keep=d["valid"]
        h,p=d["H"][keep].astype(float),d["p1"][keep].astype(float)
        js=d["js"][keep]
    assert len(h)>0 and js.shape==(len(h),36) and np.isfinite(js).all() and np.isfinite(h).all()
    first=(js[:,:30]>.5).all(1)
    stable=(js[:,29:]>.5).any(1)
    assert not (first&~stable).any()
    row={"n":len(h)}
    for k,e in edges.items():
        x=np.searchsorted(e,1-p if k=="one_minus_p1" else h,side="right")
        row[k]=np.stack([np.bincount(x,weights=w,minlength=len(e)+1) for w in (np.ones(len(h)),first,stable)],1)/len(h)
    groups[q].append(row)
assert len(groups)==60 and all(len(v)==8 for v in groups.values())
assert sum(g["n"] for a in groups.values() for g in a)==7288742
out={}
for k,e in edges.items():
    # Each prompt has the same weight and each response within prompt has the same weight.
    stats=np.array([np.mean([g[k] for g in a],0) for a in groups.values()])
    pop=stats.mean(0)
    results={"edges":e,"mass_first_stable_joint":pop.tolist(),"questions":{}}
    for j,(q,obs) in enumerate(zip(groups,stats)):
        train=np.delete(stats,j,axis=0).mean(0)
        base=train[:,1:].sum(0)
        rates=np.divide(train[:,1:],train[:,0,None],out=np.tile(base,(len(train),1)),where=train[:,0,None]>0)
        def score(prob):
            return np.sum(obs[:,1:]*(1-prob)**2+(obs[:,0,None]-obs[:,1:])*prob**2,0)
        results["questions"][q]=dict(base=score(base).tolist(),model=score(rates).tolist())
    b=np.mean([v["base"] for v in results["questions"].values()],0)
    m=np.mean([v["model"] for v in results["questions"].values()],0)
    results.update(base_brier=b.tolist(),model_brier=m.tolist(),relative_gain=(1-m/b).tolist())
    print(k,b,m,1-m/b,flush=True)
    out[k]=results
Path("bins.json").write_text(json.dumps(out,allow_nan=False))
