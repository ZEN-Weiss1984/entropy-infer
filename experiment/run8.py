"""Qwen3-8B experiment. Controller owns a single GPU, children release it between stages."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import analysis8 as analysis
import data8
import model8
import probe8

BASE = Path(__file__).resolve().parent
DATA = BASE / "data/questions.jsonl"
SHA = "940f0e157dc5fe20786b54ad4dc94b2ab55d506d95a5116ff67cb2fdfd6f9678"
BUDGET, CONTEXT = 28672, 32768
READS = {"primary":{"math500":2,"aime24":8,"aime25":8},
         "robustness":{"math500":2,"aime24":4,"aime25":4,"hmmt25":4}}
check, write = analysis.check, analysis.write


def log(*args):
    print(datetime.now(timezone.utc).isoformat(timespec="seconds"), *args, flush=True)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def lines(p):
    return [json.loads(s) for s in p.read_text(encoding="utf8").splitlines()]


def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for data in iter(lambda:f.read(4<<20),b""):
            h.update(data)
    return h.hexdigest()


def seed(*parts):
    data = json.dumps([analysis.SEED,*parts]).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big") >> 1


def freeze(p, value):
    if p.exists():
        check(read(p) == value, f"frozen {p} changed, choose an independent run")
    else:
        write(p, value)


def questions():
    check(sha(DATA) == SHA, "changed question file")
    rows = lines(DATA)
    q = {x["qid"]:x for x in rows}
    check(len(q)==140 and Counter(r["dataset"] for r in q.values())==
          dict(math500=50,aime24=30,aime25=30,hmmt25=30), "question coverage")
    return q


def plan(regime, smoke=False):
    rows = list(questions().values())
    if smoke:
        rows = [r for r in rows if r["dataset"]=="math500"][:2]
    jobs = []
    for r in rows:
        for i in range(READS[regime].get(r["dataset"], 0)):
            tid = f"{r['qid']}-{i:02d}"
            jobs.append(dict(qid=r["qid"], dataset=r["dataset"], trace_id=tid,
                             seed=seed("smoke" if smoke else "base",regime,tid),
                             regime=regime,max_new=512 if smoke else BUDGET))
    return jobs


def setup(root, jobs):
    for folder in ("raw","traces","analysis"):
        (root/folder).mkdir(exist_ok=True,parents=True)
    freeze(root/"expected.json",[j["trace_id"] for j in jobs])
    freeze(root/"schedule.json", jobs)


def score(runner, question, ids, truncated):
    txt = runner.tokenizer.decode(ids,skip_special_tokens=False,clean_up_tokenization_spaces=False)
    reward,status = data8.grade(txt,question["answer"],question["dataset"],truncated)
    return dict(reward=int(reward),status=status)


def batch(items, size):
    for start in range(0,len(items),size):
        yield items[start:start+size]


def generate(root, jobs, runner, size):
    qs = questions()
    freeze(root/"chat_template.json",dict(template=runner.tokenizer.chat_template,
           instruction=model8.INSTRUCTION,thinking=True,eos=list(model8.STOP_IDS)))
    todo = [j for j in jobs if not (root/"raw"/(j["trace_id"]+".json")).exists()]
    done = len(jobs)-len(todo)
    for pack in batch(todo,size):
        req = []
        for job in pack:
            ids = runner.prompt(qs[job["qid"]]["problem"])
            check(len(ids)+job["max_new"]<=CONTEXT,"prompt exceeds fixed budget")
            req.append(dict(job,prompt_ids=ids))
        t = time.monotonic()
        output = runner.generate(req)
        check(len(output)==len(pack),"missing samples")
        for r,ans in zip(req,output):
            grade = score(runner,qs[r["qid"]],ans["tokens"],ans["truncated"])
            write(root/"raw"/(r["trace_id"]+".json"),dict(r,**ans,**grade))
        done += len(pack)
        log("generated",root.name,done,"/",len(jobs),"tokens/s",
            round(sum(len(o["tokens"]) for o in output)/max(time.monotonic()-t,1e-6),2))


def raw_for(root, job):
    raw = read(root/"raw"/(job["trace_id"]+".json"))
    check(all(raw[k]==v for k,v in job.items()),"wrong trajectory")
    check(0<len(raw["tokens"])<=job["max_new"] and raw["prompt_ids"],"invalid response")
    return raw


def replay(root, jobs, runner, smoke=False, *, block=32, chunk=256, sentinel=True):
    qs = questions()
    for i,j in enumerate(jobs):
        tid = j["trace_id"]
        dst = root/"traces"/(tid+".npz")
        if dst.exists():
            continue
        t = time.monotonic()
        r = raw_for(root,j)
        check(r["prompt_ids"]==runner.prompt(qs[j["qid"]]["problem"]),"tokenizer changed")
        x = probe8.extract(runner.model,runner.tokenizer,r["prompt_ids"],r["tokens"],
            seed=seed("perm",j["regime"],tid),max_new=r["max_new"],check=smoke or (sentinel and i==0),
            block=block,chunk=chunk)
        if smoke:
            check(x["valid"].any(), "smoke produced no thought tokens")
        tmp = dst.with_suffix(".tmp")
        with tmp.open("wb") as f:
            np.savez_compressed(f,**x,trace_id=tid,qid=j["qid"],dataset=j["dataset"],
                correct=bool(r["reward"]),truncated=r["truncated"],
                raw_sha256=sha(root/"raw"/(tid+".json")))
        analysis.load(tmp)
        tmp.replace(dst)
        log("replayed",root.name,i+1,"/",len(jobs),tid,"n",len(r["tokens"]),
            "thinking",int(x["valid"].sum()),"tokens/s",round(len(r["tokens"])/max(time.monotonic()-t,1e-6),2))


def audit(root, jobs, label):
    vals, status, counts = [], Counter(), []
    for job in jobs:
        tid = job["trace_id"]
        r = raw_for(root,job)
        path = root/"traces"/(tid+".npz")
        with np.load(path,allow_pickle=False) as f:
            check(f["raw_sha256"].item()==sha(root/"raw"/(tid+".json")),"raw changed")
            check(f["trace_id"].item()==tid and len(f["H"])==len(r["tokens"]),"replay changed")
            counts.append(len(r["tokens"]))
            if job["dataset"]=="math500":
                vals.append(f["H"][f["valid"]])
        status[r["status"]] += 1
    summary = dict(n=len(jobs),tokens=sum(counts),status=dict(status))
    if vals:
        calibrate = np.concatenate(vals)
        check(calibrate.size,"empty thinking calibration")
        summary.update(n_cal=int(calibrate.size),empty=int(sum(len(a)==0 for a in vals)),
            **analysis.calibration_thresholds(calibrate))
    freeze(root/(label+".json"),summary)
    log(root.name,label,summary)
    return summary


def branch_plan(root):
    out = root/"analysis"
    pairs = lines(out/"pairs.jsonl")
    check(read(out/"matching.json")["sha256"]==sha(out/"pairs.jsonl"),"pairs changed")
    coverage = Counter(p["qid"] for p in pairs)
    rank = list(dict.fromkeys(p["qid"] for p in pairs))
    pilot = ([q for q in rank if coverage[q]==2]+[q for q in rank if coverage[q]==1])[:8]
    tasks = []
    for pair in pairs:
        for s in ("left","right"):
            pos = pair[s]
            for a in (1,2):
                for rep in range(8):
                    key = f"{pair['pair_id']}-{s}-{a}-{rep}"
                    tasks.append(dict(key=key,pair_id=pair["pair_id"],side=s,arm=a,rep=rep,
                        trace_id=pos["trace_id"],pos=pos["pos"],qid=pair["qid"],
                        forced=pos[f"top{a}"],seed=seed("branch",key),pilot=pair["qid"] in pilot))
    check(len(tasks)<=3840 and len(set(j["seed"] for j in tasks))==len(tasks),"branch count or seeds")
    freeze(root/"branch_plan.json",tasks)
    return tasks


def branch_request(root, b):
    path = root/"raw"/(b["trace_id"]+".json")
    r = read(path)
    k = b["pos"]
    check(r["qid"]==b["qid"] and r["regime"]=="primary" and
          r["dataset"] in analysis.AIME and 0<=k<len(r["tokens"]),"prefix mismatch")
    with np.load(root/"traces"/(b["trace_id"]+".npz"),allow_pickle=False) as f:
        check(f["raw_sha256"].item()==sha(path) and f["eligible"][k] and
              f["top"+str(b["arm"])][k]==b["forced"],"action mismatch")
    prefix = r["tokens"][:k]+[b["forced"]]
    left = r["max_new"]-len(prefix)
    check(left>=4096 and r["max_new"]==BUDGET,"remaining budget")
    return dict(prompt_ids=r["prompt_ids"]+prefix,max_new=left,seed=b["seed"],regime="primary"),prefix


def branches(root, tasks, runner, size):
    folder = root/"continuations"
    folder.mkdir(exist_ok=True)
    qs = questions()
    def path(b):
        return folder/(b["key"]+".json")
    results = []
    for pilot in (True,False):
        subset = [b for b in tasks if b["pilot"]==pilot]
        for pack in batch([b for b in subset if not path(b).exists()],size):
            req,prefix = zip(*(branch_request(root,b) for b in pack))
            output = runner.generate(list(req))
            check(len(output)==len(pack),"missing continuation")
            for b,pre,o in zip(pack,prefix,output):
                grade = score(runner,qs[b["qid"]],pre+o["tokens"],o["truncated"])
                write(path(b),dict(b,**o,**grade))
            log("branch", "pilot" if pilot else "full",len(list(folder.glob("*.json"))),"/",len(tasks))
        for b in subset:
            row = read(path(b))
            check(all(row[k]==v for k,v in b.items()) and row["reward"] in (0,1),"branch mismatch")
            tokens = row.pop("tokens")
            check(0<len(tokens)<=BUDGET-1-row["pos"],"bad continuation")
            results.append(dict(row,n_tokens=len(tokens),sha256=sha(path(b))))
        if pilot:
            freeze(root/"pilot_check.json",dict(n=len(subset),q=len({b["qid"] for b in subset})))
    write(root/"branches.jsonl",results)
    write(root/"branch_audit.json", dict(n=len(results),status=dict(Counter(x["status"] for x in results))))


def worker(args):
    import torch
    root = args.runs/args.group
    jobs = read(root/"schedule.json")
    if args.part!="smoke":
        jobs = [j for j in jobs if (j["dataset"]=="math500")==(args.part=="calibration")]
    stage = args.worker
    if stage=="branches":
        tasks = branch_plan(root)
        if not tasks or all((root/"continuations"/(b["key"]+".json")).exists() for b in tasks):
            return branches(root,tasks,None,1)
    elif all((root/("traces" if stage=="replay" else "raw")/
              (j["trace_id"]+(".npz" if stage=="replay" else ".json"))).exists() for j in jobs):
        return
    backend = "hf" if stage=="replay" else args.backend
    memory = float(os.getenv("QWEN8B_GPU_MEMORY",".88"))
    engine = model8.build(args.model,backend,memory=memory)
    size = 1 if backend=="hf" else args.batch
    if stage=="generate":
        generate(root,jobs,engine,size)
    elif stage=="replay":
        replay(root,jobs,engine,args.part=="smoke")
    else:
        branches(root,tasks,engine,size)
    log("process torch peak allocated GiB",round(torch.cuda.max_memory_allocated()/2**30,3),
        "vLLM worker memory is external" if backend=="vllm" else "")


def fingerprint(model,backend,size):
    p = Path(model)
    files = {}
    for f in sorted(p.iterdir()):
        if f.suffix in (".safetensors",".json",".jinja"):
            files[f.name] = [f.stat().st_size,sha(f)]
    versions = {k:metadata.version(k) for k in
                (["numpy","torch","transformers"]+(["vllm"] if backend=="vllm" else []))}
    return dict(model="Qwen/Qwen3-8B",files=files,versions=versions,backend=backend,
        batch=size,source={f.name:sha(f) for f in BASE.glob("*.py") if not f.name.startswith("test_")},
        data=SHA,max_new=BUDGET,seed=analysis.SEED)


def run(args):
    import fcntl
    import preflight8
    import report8
    args.runs.mkdir(exist_ok=True,parents=True)
    lock = (args.runs/"controller.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.backend=="auto":
        args.backend=os.environ.get("QWEN8B_BACKEND","auto")
    if args.backend=="auto":
        args.backend="vllm" if util.find_spec("vllm") else "hf"
    if not args.batch:
        args.batch=32 if args.backend=="vllm" else 1
    check(1<=args.batch<=128,"invalid batch")
    if (args.runs/"complete.json").exists():
        log("Already complete",args.runs)
        return
    args.model=preflight8.prepare(args.model)
    gpu, = preflight8._inventory()
    os.environ["QWEN8B_GPU_MEMORY"] = ".94" if gpu["total_mib"]<30*1024 else ".88"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    if not (args.runs/"experiment.json").exists():
        log("checking numerical replay and workflow")
        subprocess.run([sys.executable,"-B","-m","unittest","discover","-s",str(BASE),"-b"],check=True,
            env=dict(os.environ,CUDA_VISIBLE_DEVICES="",HF_HUB_OFFLINE="1"))
    log("hashing frozen checkpoint and code",args.model)
    freeze(args.runs/"experiment.json",fingerprint(args.model,args.backend,args.batch))
    def child(group,part,stage):
        log("begin",group,part,stage)
        # A previously idle card may have been taken while the CPU analyzed.
        for attempt in range(61):
            if preflight8._inventory():
                break
            if attempt==60:
                raise RuntimeError("selected GPU now busy, relaunch to resume")
            if attempt%10==0:
                log("GPU busy; waiting for it to become idle")
            time.sleep(30)
        t = time.monotonic()
        cmd = [sys.executable,"-u",str(BASE/"run8.py"),"--runs",str(args.runs),"--model",args.model,
               "--backend",args.backend,"--batch",str(args.batch),"--worker",stage,
               "--group",group,"--part",part]
        subprocess.run(cmd,check=True)
        with (args.runs/"runtime.jsonl").open("a",encoding="utf8") as f:
            f.write(json.dumps(dict(group=group,part=part,stage=stage,gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                                   seconds=round(time.monotonic()-t,2)))+"\n")
    def collect(group,part,jobs):
        for stage in ("generate","replay"):
            child(group,part,stage)
        return audit(args.runs/group,jobs,part)
    smoke = plan("primary",True)
    setup(args.runs/"smoke",smoke)
    collect("smoke","smoke",smoke)
    if args.until=="smoke": return
    for regime in READS:
        root = args.runs/regime
        jobs = plan(regime)
        setup(root,jobs)
        cal = collect(regime,"calibration",[j for j in jobs if j["dataset"]=="math500"])
        if args.until=="calibration": return
        collect(regime,"evaluation",[j for j in jobs if j["dataset"]!="math500"])
        analysis.main(root,"summarize")
        check(read(root/"analysis/thresholds.json")["p80"]==cal["p80"],"calibration drift")
        if regime=="primary":
            analysis.main(root,"match")
            branch_plan(root)
        report8.main(root)
        if args.until=="primary": return
    if args.until=="descriptive": return
    root=args.runs/"primary"
    if read(root/"branch_plan.json"):
        child("primary","evaluation","branches")
        analysis.main(root,"effects")
        report8.main(root)
    else:
        log("no eligible matched pairs; no branch inference")
    import synthesis8
    synthesis8.summarize(args.runs)
    write(args.runs/"complete.json",dict(primary=580,robustness=460,
          branches=len(read(root/"branch_plan.json"))))
    log("complete",args.runs)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path,default=BASE/"runs")
    p.add_argument("--model")
    p.add_argument("--backend",choices=["auto","hf","vllm"],default="auto")
    p.add_argument("--batch",type=int)
    p.add_argument("--until",choices=["smoke","calibration","primary","descriptive","all"],default="all")
    for key in ("worker","group","part"):
        p.add_argument("--"+key,help=argparse.SUPPRESS)
    a=p.parse_args()
    a.runs=a.runs.resolve()
    worker(a) if a.worker else run(a)
