"""Recheck branch reductions, sensitivity and question-weighted pilot estimates. Standard library."""
from pathlib import Path
import json,statistics as st,math,hashlib,collections,sys
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path("results/pilot")
def read(path):
    return json.loads((p/path).read_bytes())
def lines(path):
    return list(map(json.loads,(p/path).read_bytes().splitlines()))
def dist(a):return dict(collections.Counter(a))
def sha(path):return hashlib.sha256((p/path).read_bytes()).hexdigest()
a=read("cases.json")
h80=a["p80"]
out={}
root="../runs/primary/"
e=read(root+"analysis/effects.json")
for k,file in [("scores","analysis/pair_scores.jsonl"),("pairs","analysis/pairs.jsonl"),("branches","branches.jsonl")]:
    assert sha(root+file)==e[k+"_sha256"]
pairs=lines(root+"analysis/pairs.jsonl")
branches=lines(root+"branches.jsonl")
score={i["pair_id"]:i for i in lines(root+"analysis/pair_scores.jsonl")}
assert len(pairs)==len(score)==120 and len(branches)==3840
R={(x["pair_id"],x["side"],x["arm"],x["rep"]):x for x in branches}
assert len(R)==3840
for row in pairs:
    i=row["pair_id"]
    for side in ["left","right"]:
        x=row[side]
        dif=[]
        for j in range(8):
            b,c=[R[i,side,arm,j] for arm in [1,2]]
            assert (b["forced"],c["forced"])==(x["top1"],x["top2"])
            dif.append(b["reward"]-c["reward"])
        y=st.mean(dif[:4])*st.mean(dif[4:])
        assert [y,st.mean(dif),y*x["p1"]*x["p2"]]==score[i][side]
    assert all(l-r==v for l,r,v in zip(score[i]["left"],score[i]["right"],score[i]["diff"]))
out["old"]={"status":dist(b["status"] for b in branches)}
for k in ["CA","DB"]:
    g=[x for x in pairs if x["contrast"]==k]
    assert len(g)==len({x["qid"]for x in g})==60
    v=st.mean(score[x["pair_id"]]["diff"][0] for x in g)
    assert math.isclose(v,e["strata"][k+"_aime_main"]["effects"]["Y"]["mean"])
    out["old"][k]=dict(Y=v,both_tiny=sum(max(x["left"]["p2"],x["right"]["p2"])<1e-6 for x in g),
                       max_H=max(max(x["left"]["H"],x["right"]["H"])for x in g))
c=a["cases"]
assert len(c)==len({x["case_id"] for x in c})==64
out["actual"]=dist(1 if x["token_id"]==x["top1"] else 2 if x["token_id"]==x["top2"] else 3 for x in c)
out["rl"]={}
for model in ["small","teacher"]:
    g=read(model+"/rl/summary.json")
    records=[x for f in sorted((p/model/"rl").glob("rollouts-*.json")) for x in json.loads(f.read_bytes())]
    # Public snapshots include grades only. Also check raw rollouts when available.
    expected=read(model+"/rl/grades.json")["grades"]
    assert len(expected)==32 and expected==g["grades"]
    assert len({(x["qid"],x["rep"]) for x in expected})==32
    assert sum(x["reward"] is not None for x in expected)==g["valid"]
    assert sum(x["reward"]==1 for x in expected)==g["correct"]
    assert sum(x["status"]=="truncated" for x in expected)==g["truncated"]
    if records:
        assert len(records)==32 and all(all(x[k]==y[k]for k in y) for x,y in zip(records,expected))
    assert g["optimizer_executed"]==False and not g["mixed_qids"]
    out["rl"][model]={k:g[k] for k in ["valid","correct","truncated","status"]}
actions=read("probeaction/actions.json")
assert len(actions)==192 and all(x["valid_action"] for x in actions)
kd=[x for x in read("transfer32/kd/positions.json") if x["pair_id"]]
def keyed(rows):
    d={(x["trace_id"],x["pos"]):x for x in rows}
    assert len(d)==len(rows)==192
    return d
edits=read("matched/edits.json")
idx=keyed(actions)
assert keyed(kd).keys()==keyed(edits).keys()==idx.keys()
assert max(x["edits"]["restored"]["mean_js"] for x in edits)==0
for x in edits:
    m=x["edits"]
    x["source"]=m["source"]["mean_js"]
    for k in ["isotropic","adjacent"]:
        x[k]=x["source"]-m[k]["mean_js"]
def aligned(a,kd=False):
    if kd:
        return a["top1"]==a["teacher_top1"] and (a["H_replay"]>=h80)==(a["H"]>=h80)
    return a["top1"]==a["replay_top1"] and (a["H_replay"]>=h80)==(a["H"]>=h80) and (a["first"]>=31)==(a["depth"]>=31)
def estimate(data,key,keys,cond=lambda x:True):
    g=collections.defaultdict(dict)
    for x in data:
        if x["cell"] in key:g[x["pair_id"]][x["cell"]]=x
    q=collections.defaultdict(list)
    for v in g.values():
        l,r=v[key[0]],v[key[1]]
        assert l["qid"]==r["qid"] and l["kind"]==r["kind"] and l["bin"]==r["bin"]
        if cond(l) and cond(r):q[l["qid"]].append((l,r))
    result=dict(n=sum(map(len,q.values())),questions=len(q))
    for name in keys:
        z={k:st.mean(x[name]-y[name] for x,y in a) for k,a in q.items()}
        vals=list(z.values())
        loo=[st.mean(vals[:i]+vals[i+1:]) for i in range(len(vals))]
        result[name]=dict(mean=st.mean(vals),positive=sum(x>0 for x in vals),per_question=z,leave_one_out=[min(loo),max(loo)])
    return result
for x in actions:
    x["lag"]=x["stable"]-x["first"]
out["replay"]=dict(changed=sum(not aligned(x) for x in actions),top=sum(x["top1"]!=x["replay_top1"]for x in actions),
    high=sum((x["H_replay"]>=h80)!=(x["H"]>=h80)for x in actions),
    late=sum((x["first"]>=31)!=(x["depth"]>=31)for x in actions))
out["cells"]={c:{k:st.mean(x[k] for x in actions if x["cell"]==c)for k in ["first","stable","lag","final_argmax","switches","path","adjacent","reexit","js1","js8"]}for c in "ABCD"}
for comp in ("DB","CA"):
    acc=["js1","js8","weighted_js1","final_argmax","switches","path","adjacent","lag"]
    out[comp]=dict(action=estimate(actions,comp,acc),
                   action_replayed=estimate(actions,comp,acc,aligned),
                   action_both_depths=estimate(actions,comp,acc,lambda x:aligned(x) and (x["stable"]>=31)==(x["depth"]>=31)),
                   action_supported=estimate(actions,comp,acc,lambda x:x["p2"]>=1e-6),
                   edit=estimate(edits,comp,["source","adjacent","isotropic"]),
                   kd=estimate(kd,comp,["kl","agree"]),
                   kd_replayed=estimate(kd,comp,["kl","agree"],lambda x:aligned(x,True)))
    for label in (["near","high"] if comp=="DB" else ["zero","low"]):
        out[comp][label]=estimate(actions,comp,acc,lambda x:x["bin"]==label)
    assert math.isclose(out[comp]["kd"]["kl"]["mean"],read("transfer32/kd/summary.json")["paired_deltas"][comp]["means"]["kl"])
out["readout"]={}
for label in ["uniform","matched"]:
    xx=[x for x in read("readout/control.json") if x["pool"]==label]
    assert len(xx)==192
    out["readout"][label]={t:{k:sum(x["base"][k]!=x[t][k] for x in xx)
                             for k in ["high","first","late","stable","slate"]} for t in ["cool","warm"]}
d=read("matched/directions.json")
out["directions"]={}
for stage,values in d.items():
    for k in next(iter(values.values())).keys():
        vals=[x[k]["concordance"] for x in values.values()]
        out["directions"][k]=dict(mean=st.mean(vals),per_question=vals)
        if stage=="first":
            means=sorted(st.mean(v)for v in zip(*(x[k]["perm"] for x in values.values())))
            out["directions"][k]["random_reference"]=[means[12],means[243]]
(p/"audit.json").write_text(json.dumps(out,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
print("Checks passed. Saved",p/"audit.json")
