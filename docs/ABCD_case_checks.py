"""Standalone, standard-library checks for the local Qwen3-8B case study.
Run python docs/ABCD_case_checks.py from the repository root.
Does not read rewards, change sampling, request GPU access, or overwrite any files.
"""
from pathlib import Path
import json, math, hashlib

ROOT = Path(__file__).resolve().parents[1] / "results"
EPS = 1e-4


def read(path):
    return json.loads(path.read_bytes())


def xl(x):
    return x * math.log2(x) if x else 0.


def g(x,y):
    """One vocabulary coordinate's contribution to JS in bits."""
    return (xl(x)+xl(y)-xl(x+y)+x+y)/2


def point_js(x):
    return 1 + (xl(x)-xl(1+x))/2


def limits(p,d,eps=EPS):
    """Outer interval on intermediate mass of the final top-1 token.
    Allow absolute errors up to eps on each recorded final p and JS.
    For the lower endpoint, y<=x_low means the binary JS is smallest
    for x=x_low. The JS upper envelope decreases in both x and y.
    """
    x=max(p-eps,0)
    a,b=0.,x
    for _ in range(55):
        y=(a+b)/2
        if g(x,y)+g(1-x,1-y)>d+eps:
            a=y
        else:
            b=y
    lower=a
    a,b=0.,1.
    for _ in range(55):
        y=(a+b)/2
        if 1 + (xl(x)+xl(y)-xl(x+y))/2 < d-eps:
            b=y
        else:
            a=y
    return lower,b


def audit():
    root=ROOT/"runs/primary/analysis"
    buf=(root/"pairs.jsonl").read_bytes()
    audit=read(root/"matching.json")
    assert audit["sha256"]==hashlib.sha256(buf).hexdigest()
    assert audit["traces_sha256"]==read(root/"thresholds.json")["sha256"]
    rows=list(map(json.loads,buf.splitlines()))
    assert len(rows)==120
    for r in rows:
        for name in ("left","right"):
            x=r[name]
            assert len(x["js"])==36
            assert x["depth"]==next(i for i,j in enumerate(x["js"],1) if j<=.5)
            assert x["stable_depth"]==1+max([0]+[i for i,j in enumerate(x["js"],1) if j>.5])
    return sorted(rows,key=lambda r:(r["contrast"],r["qid"]))


def same(r):
    return all(r["left"][k]==r["right"][k] for k in ("top1","top2"))


def drop(x,eps=EPS):
    bounds=[limits(x["p1"],d,eps) for d in x["js"][:-1]]
    return max([0.]+[bounds[i][0]-bounds[j][1] for i in range(35) for j in range(i+1,35)])


def run():
    rows=audit()
    for r in filter(same,rows):
        for t in ("left","right"):
            x=r[t]
            print(x["trace_id"],x["pos"],x["cell"],x["top1"],x["top2"],
                  x["H"],x["depth"],x["stable_depth"],"JS 27-36",x["js"][26:])
    anchor=next(r["right"] for r in rows if r["qid"]=="aime25-1" and r["contrast"]=="CA")
    for layer in (29,30):
        print("bounds",layer,limits(anchor["p1"],anchor["js"][layer-1]))
    for t in (.25,.5,.75):
        a,b=0.,1.
        for _ in range(60):
            x=(a+b)/2
            if point_js(x)>t:
                a=x
            else:
                b=x
        print("point-mass control",t,"threshold",b)
        for contrast in ("DB","CA"):
            pairs=[r for r in rows if r["contrast"]==contrast]
            print(contrast,len(pairs),"pairs passing at both positions",
                  sum(all(point_js(r[k]["p2"])<=t for k in ("left","right")) for r in pairs))
    for k in "ABCD":
        items=[r[side] for r in rows for side in ("left","right") if r[side]["cell"]==k]
        diffs=[drop(x) for x in items]
        print(k,"number of drops with lower bound >= .10, .25, .50",
              [sum(u>=v for u in diffs) for v in (.1,.25,.5)],"out of",len(items))
    for f in sorted((ROOT/"checks/stability").glob("crossing*.json")):
        d=read(f)["conditional"]
        print(f.name,d["gap_switched"],d["gap_margin"])


if __name__=="__main__":
    run()
