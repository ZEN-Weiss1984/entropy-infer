"""Exploratory dependence of the early/late classification on sustained closeness."""
import json
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
BASE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(BASE))
import analysis8 as a

def analyze(regime,dataset):
    root=BASE/"runs"/regime
    d=BASE/"checks"/"stability"
    d.mkdir(exist_ok=True)
    results=d/(regime+"_"+dataset+".json")
    if results.exists(): return json.loads(results.read_text())
    meta=json.loads((root/"schedule.json").read_text())
    threshold=json.loads((root/"calibration.json").read_text())["p80"]
    groups=a.AIME if dataset=="aime" else (dataset,)
    todo=[j for j in meta if j["dataset"] in groups]
    if not todo or not all((root/"traces"/(j["trace_id"]+".npz")).exists() for j in todo):return
    m,raw=defaultdict(list),np.zeros((4,4),dtype=np.int64)
    empty=0
    for j in todo:
        t=a.load(root/"traces"/(j["trace_id"]+".npz"))
        assert t["trace_id"]==j["trace_id"] and t["qid"]==j["qid"]
        ok=t['valid']
        if not ok.any():
            empty+=1
            continue
        high=t["H"][ok].astype(float)>=threshold
        c,s=a.depth(t["js"][ok]),a.depth(t["js"][ok],stable=True)
        x,y=a.cells(high,c),a.cells(high,s)
        mat=np.bincount(4*x+y,minlength=16).reshape(4,4)
        assert mat.sum()==mat.trace()+mat[0,2]+mat[1,3]
        raw+=mat
        m[(t["dataset"],t["qid"])].append(mat/mat.sum())
    keys=sorted(m)
    mat=np.stack([np.mean(m[k],axis=0).ravel() for k in keys])
    def transform(mats):
        abcd=mats.sum(2)
        four=mats.sum(1)
        a0,b,c,d=abcd.T
        a1,b1,c1,d1=four.T
        ca=a.divide(mats[:,0,2],a0)
        db=a.divide(mats[:,1,3],b)
        first=a.divide(d,b+d)-a.divide(c,a0+c)
        stable=a.divide(d1,b1+d1)-a.divide(c1,a1+c1)
        return np.column_stack([a0,b,c,d,ca,db,db-ca,first,stable,stable-first,a.divide(d,b+d),a.divide(c,a0+c),a.divide(d1,b1+d1),a.divide(c1,a1+c1)])
    z=transform(a.average(mat,a.resample(keys)).reshape(-1,4,4))
    cols="A B C D C_given_A D_given_B switch_gap first_gap stable_gap gap_change high_first low_first high_stable low_stable".split()
    data=dict(regime=regime,dataset=dataset,p80=threshold,questions=len(keys),traces=len(todo),empty=empty,
              pooled_transitions=raw,question_equal=a.estimates(z,cols),bootstrap=a.REPS)
    a.write(results,data)
    print(regime,dataset,len(keys),len(todo),raw.sum(),dict(zip(cols,np.round(z[0],5))),flush=True)
    return data

if __name__=="__main__":
    for mode in ["primary","robustness"]:
        for name in ["math500","aime24","aime25","aime","hmmt25"]:
            if (BASE/"runs"/mode/"calibration.json").exists():analyze(mode,name)
