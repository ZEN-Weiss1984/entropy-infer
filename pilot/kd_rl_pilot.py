"""Small, offline KD and policy-gradient diagnostics. One visible GPU per invocation.
KD compares checkpoints without training. RL reads only held-out MATH integer prompts.
"""
import argparse
from collections import defaultdict
import math
import gc
import hashlib
import json
import os
from pathlib import Path
import re
import statistics as st

import numpy as np

SEED = 20261217
NAMES = "ABCD"


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def sha(obj):
    if not isinstance(obj, bytes):
        obj = json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    return hashlib.sha256(obj).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def save(p, obj):
    p.parent.mkdir(exist_ok=True, parents=True)
    tmp = p.with_name(p.name+".partial")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(p)


def freeze(p, obj):
    if p.exists():
        require(read(p) == obj, f"changed plan, choose an independent output directory: {p}")
    else:
        save(p,obj)


def seed(*keys):
    return int(sha([SEED,*keys])[:15],16)


def model_meta(folder, teacher):
    from transformers import AutoTokenizer
    require(folder is not None, "supply a local model directory")
    folder = folder.resolve(strict=True)
    cfg = read(folder/"config.json")
    arch=(cfg["hidden_size"],cfg["num_hidden_layers"])
    require(cfg.get("model_type")=="qwen3" and not cfg.get("quantization_config") and
            cfg.get("vocab_size")==151936 and arch in ([(4096,36)] if teacher else [(2048,28),(2560,36)]),
            "expected dense Qwen3-8B teacher and Qwen3-1.7B or 4B student")
    tok=AutoTokenizer.from_pretrained(str(folder),local_files_only=True,trust_remote_code=False)
    require((tok.eos_token_id,tok.pad_token_id)==(151645,151643),"unexpected tokenizer")
    shards={f.name:[f.stat().st_size,f.stat().st_mtime_ns] for f in sorted(folder.glob("*.safetensors"))}
    require(shards,"no safetensor files")
    return tok,dict(model_dir=str(folder),shape=list(arch),config_sha=sha(cfg),
                    vocab_sha=sha(tok.get_vocab()),weights=shards)


def load_model(folder):
    import torch
    from transformers import AutoModelForCausalLM
    require(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported(),
            "one allocated visible BF16-capable GPU required")
    model = AutoModelForCausalLM.from_pretrained(str(folder),local_files_only=True,
                torch_dtype=torch.bfloat16,attn_implementation="sdpa",trust_remote_code=False,
                use_safetensors=True).eval().requires_grad_(False).to("cuda:0")
    return model


def paired_records(tid,t,trace,p80,limit,per_bin):
    """Choose shallow vs late within a trace. No access to student or reward.
    The entropy split makes higher-H and nonzero low-H positions eligible
    despite the degeneracy of global minimum-distance matching.
    """
    records=[]
    n=min(limit+1,len(trace["response_ids"]))
    h=t["H"][:n].astype(float)
    p=t["p1"][:n].astype(float)
    gap=p-t["p2"][:n]
    d=1+(t["js"][:n]<=.5).argmax(1)
    k=t["kind"][:n]
    rng=np.random.default_rng(seed(tid,"pairs"))
    for name,lo,hi,left,right in (("zero",0,.05,"C","A"),("low",.05,p80,"C","A"),
                                 ("near",p80,.70,"D","B"),("high",.70,999,"D","B")):
        ix=(h>=lo)&(h<hi)&t["valid"][:n]
        late=rng.permutation(np.flatnonzero(ix&(d>=31)))
        early=np.flatnonzero(ix&(d<31))
        matched=0
        for i in late:
            if not len(early) or matched>=per_bin:
                break
            delta=np.column_stack([abs(early-i)/512,abs(h[early]-h[i])/.10,
                               abs(p[early]-p[i])/.05,abs(gap[early]-gap[i])/.05])
            eligible=(k[early]==k[i])&(delta.max(1)<=1)
            if not eligible.any():
                continue
            scores=np.where(eligible,delta.sum(1),np.inf)
            choice=int(scores.argmin())
            j=early[choice]
            early=np.delete(early,choice)
            pair=f"{tid}-{name}-{matched}"
            for pos,cell in [(i,left),(j,right)]:
                records.append(dict(trace_id=tid,qid=trace["qid"],pos=int(pos),cell=cell,
                    H=float(h[pos]),p1=float(p[pos]),p2=float(t["p2"][pos]),kind=str(k[pos]),
                    depth=int(d[pos]),token_id=int(trace["response_ids"][pos]),
                    top1=int(t["top1"][pos]),bin=name,pair_id=pair))
            matched+=1
    return records


def select_rows(root, data, limit=3500, per_bin=3):
    require(data["regime"]=="primary" and .05<float(data["p80"])<.70,"check entropy thresholds")
    rows = []
    for tid,tr in sorted(data["traces"].items()):
        require(tr["dataset"] in ("aime24","aime25") and Path(tid).name==tid,"unexpected trace")
        path=root/"traces"/(tid+".npz")
        if path.is_file():
            with np.load(path,allow_pickle=False) as z:
                require(z["raw_sha256"].item()==tr["raw_sha256"] and z["qid"].item()==tr["qid"],
                        "inconsistent raw/traces")
                t={k:z[k] for k in ("pos","valid","H","js","kind","top1","p1","p2")}
            require(np.array_equal(t["pos"],np.arange(len(tr["response_ids"]))),"position alignment")
            rows += paired_records(tid,t,tr,float(data["p80"]),limit,per_bin)
    for c in data["cases"]:
        if int(c["pos"])<=limit:
            item={k:c[k] for k in ("trace_id","qid","pos","cell","H","p1","p2","kind","depth","token_id","top1","case_id")}
            item.update(bin="human",pair_id=None)
            rows.append(item)
    require(rows,"no short cases")
    for r in rows:
        tr=data["traces"][r["trace_id"]]
        require(tr["qid"]==r["qid"] and tr["response_ids"][r["pos"]]==r["token_id"],"misaligned case")
    return rows


def logit_rows(model,tr,positions):
    """The last prefix token predicts the token at response index pos."""
    import torch
    device=model.lm_head.weight.device
    p=tr["prompt_ids"]
    ids=p+tr["response_ids"][:max(positions)]
    require(len(ids)<=8192 and bool(p) and min(positions)>=0,"unexpected KD length")
    tokens=torch.tensor([ids],device=device)
    with torch.inference_mode():
        hid=model.model(input_ids=tokens,use_cache=False,return_dict=True).last_hidden_state
        ix=torch.tensor(positions,device=device)+len(p)-1
        return model.lm_head(hid[0,ix]).cpu().float()


def compare(logits_t,logits_s,token_ids):
    import torch
    require(logits_t.shape==logits_s.shape,"inconsistent logits")
    # Full logits, no sampling transforms, no top-k; CPU FP64 on tiny subsets.
    t=logits_t.double().log_softmax(-1)
    s=logits_s.double().log_softmax(-1)
    p=t.exp()
    kl=(p*(t-s)).sum(-1)
    a,b=t.argmax(-1),s.argmax(-1)
    i=torch.arange(len(a))
    js=[]
    for key,col in dict(kl=kl,agree=a.eq(b).double(),teacher_top1=a,student_top1=b,
            H_replay=-(p*t).sum(-1),student_H=-(s.exp()*s).sum(-1),
            nll_s=-s[i,token_ids],nll_t=-t[i,token_ids]).items():
        require(torch.isfinite(col).all(),f"nonfinite {key}")
        if not js: js=[{} for _ in col]
        for row,val in zip(js,col.tolist()):
            row[key]=val
    return js


def kd_summary(records):
    metrics=("kl","agree","nll_s","nll_t","H","H_replay","student_H")
    def group_average(items):
        g=defaultdict(list)
        for r in items:
            g[r["qid"]].append(r)
        if not g: return {"n":0,"questions":0}
        by_q={qid:{k:st.mean(v[k] for v in arr) for k in metrics} for qid,arr in g.items()}
        return dict(n=len(items),questions=len(g),kl_positive_q=sum(q["kl"]>0 for q in by_q.values()),
                    means={k:st.mean(q[k] for q in by_q.values()) for k in metrics},per_question=by_q)
    groups={}
    for mode in ["human","paired"]:
        for cell in NAMES:
            rows=[r for r in records if (r["bin"]=="human")==(mode=="human") and r["cell"]==cell]
            groups[mode+"_"+cell]=group_average(rows)
    pairs=defaultdict(dict)
    for r in records:
        if r["pair_id"] is not None:
            pairs[r["pair_id"]][r["cell"]]=r
    deltas=defaultdict(list)
    for pair in pairs.values():
        k="CA" if "C" in pair else "DB"
        l,r=pair[k[0]],pair[k[1]]
        d={m:l[m]-r[m] for m in metrics}
        d["qid"]=l["qid"]
        deltas[k].append(d)
        deltas[k+"_"+l["bin"]].append(d)
    return dict(design="no training; directional KL(8B || student), nats, within-question averages then equal questions; CA and DB deep minus early",
                cells=groups,paired_deltas={k:group_average(v) for k,v in deltas.items()},
                old_replay_top1_agree=st.mean(int(r["top1"]==r["teacher_top1"]) for r in records),
                mean_abs_H_drift=st.mean(abs(r["H"]-r["H_replay"]) for r in records),
                max_abs_H_drift=max(abs(r["H"]-r["H_replay"]) for r in records))


def kd(a):
    import torch
    require(a.cases is not None,"--cases required for KD")
    data=read(a.cases)
    out=a.out/"kd"
    out.mkdir(exist_ok=True,parents=True)
    case_hash=sha(data)
    frozen=out/"selection.json"
    if not frozen.exists():
        require(a.stage!="student","run teacher first")
        save(frozen,dict(cases_sha256=case_hash,limit=a.limit,pairs_per_bin=a.pairs_per_bin,
                        rows=select_rows(a.root,data,a.limit,a.pairs_per_bin)))
    plan=read(frozen)
    require(plan["cases_sha256"]==case_hash and plan["limit"]==a.limit and
            plan["pairs_per_bin"]==a.pairs_per_bin,"frozen selection changed")
    grouped=defaultdict(list)
    for r in plan["rows"]:
        grouped[r["trace_id"]].append(r)
    def path(tid):
        return out/(tid+".npy")
    if a.stage in ("kd","teacher"):
        _,meta=model_meta(a.teacher,True)
        freeze(out/"teacher.json",dict(meta,plan=sha(plan)))
        model=None
        for tid,rs in grouped.items():
            f=path(tid)
            if f.exists(): continue
            if model is None: model=load_model(a.teacher)
            logits=logit_rows(model,data["traces"][tid],[r["pos"] for r in rs])
            # Preserve the full exponent range of the teacher, even for tiny values.
            compact=logits.float()
            require(torch.isfinite(compact).all().item(),"non-finite teacher logits")
            tmp=f.with_suffix(".tmp")
            with tmp.open("wb") as fd: np.save(fd,compact.numpy(),allow_pickle=False)
            tmp.replace(f)
            print("teacher",tid,len(rs),flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()
        if a.stage=="teacher": return
    _,meta=model_meta(a.student,False)
    old=read(out/"teacher.json")
    require(old["plan"]==sha(plan) and old["vocab_sha"]==meta["vocab_sha"],
            "vocabulary ID mismatch or stale teacher")
    freeze(out/"student.json",dict(meta,plan=sha(plan)))
    model=None
    records=[]
    for tid,rs in grouped.items():
        f=out/(tid+".kd.json")
        if not f.exists():
            if model is None: model=load_model(a.student)
            logits=logit_rows(model,data["traces"][tid],[r["pos"] for r in rs])
            teacher=torch.from_numpy(np.load(path(tid),allow_pickle=False))
            scores=compare(teacher,logits,[r["token_id"] for r in rs])
            save(f,[dict(x,**s) for x,s in zip(rs,scores)])
        records.extend(read(f))
        print("student",tid,len(rs),flush=True)
    require(len(records)==len(plan["rows"]),"incomplete KD sample")
    save(out/"positions.json",records)
    report=kd_summary(records)
    save(out/"summary.json",report)
    print("KD",len(records),"positions",len(grouped),"traces",out/"summary.json",flush=True)


def rl_plan(root):
    path=root.parent.parent/"data/questions.jsonl"
    rows=[json.loads(s) for s in path.read_bytes().splitlines()]
    def eligible(r):
        return r["dataset"]=="math500" and r["qid"].startswith("math500-") and re.fullmatch(r"-?[0-9]+",r["answer"])
    pool=sorted((r for r in rows if eligible(r)),
                key=lambda q:sha(("20261217/"+q["qid"]).encode()))
    require(len(set(r["qid"] for r in pool[:12]))==12,"need 12 distinct integer MATH problems")
    return {"train":pool[:8],"cal":pool[8:10],"anchor":pool[10:12]}


def numeric_score(text,answer,truncated):
    if truncated: return None,"truncated"
    _,bound,final=text.rpartition("</think>")
    if not bound: return None,"missing_boundary"
    # Score only the final box. Do not treat different symbolic forms as failures.
    _,mark,end=final.rpartition(r"\boxed")
    m=re.match(r"\s*\{\s*([+-]?[0-9]{1,12})\s*\}",end)
    if not (mark and m): return None,"non_integer_or_missing"
    number=int(m.group(1))
    return int(number==int(answer)),str(number)


def select_mixed(rollouts):
    pool=defaultdict(list)
    for r in rollouts:
        require(r["qid"].startswith("math500-"),"non-MATH sample in RL")
        if r["reward"] is not None:
            require(r["reward"] in (0,1),"unknown reward")
            pool[r["qid"]].append(r)
    out={}
    for q,rows in pool.items():
        ys=[x["reward"] for x in rows]
        if len(set(ys))==2:
            mu,s=st.mean(ys),st.pstdev(ys)
            out[q]=[dict(r,adv=(r["reward"]-mu)/s) for r in rows]
    return out


def rl_rollouts(net,tok,train,out,max_new):
    import torch
    from transformers import GenerationConfig
    tasks=[]
    for q in train:
        prompt=tok.apply_chat_template([{"role":"user","content":q["problem"]+
            "\n\n"+r"Reason concisely. Put the final integer in \boxed{}."}],
            enable_thinking=True,tokenize=False,add_generation_prompt=True)
        ids=tok.encode(prompt,add_special_tokens=False)
        for rep in range(4):
            tasks.append((q,rep,ids))
    batch=16 if net.config.hidden_size<=2560 else 4
    answer=[]
    for i in range(0,len(tasks),batch):
        file=out/f"rollouts-{i:02d}.json"
        subset=tasks[i:i+batch]
        if not file.exists():
            m=max(len(s[2]) for s in subset)
            inp=torch.tensor([[tok.pad_token_id]*(m-len(ids))+ids for _,_,ids in subset],device="cuda")
            mask=torch.tensor([[0]*(m-len(ids))+[1]*len(ids) for _,_,ids in subset],device="cuda")
            torch.manual_seed(seed("rl",i))
            stops=[tok.eos_token_id,tok.pad_token_id]
            cfg=GenerationConfig(do_sample=True,max_new_tokens=max_new,temperature=.6,top_p=.95,top_k=20,
                        repetition_penalty=1.,pad_token_id=stops[-1],eos_token_id=stops,use_cache=True)
            with torch.inference_mode():
                seq=net.generate(input_ids=inp,attention_mask=mask,generation_config=cfg,
                        use_model_defaults=False,logits_to_keep=1)[:,m:].cpu().tolist()
            arr=[]
            for (q,rep,ids),tokens in zip(subset,seq):
                eos=next((j for j,t in enumerate(tokens) if t in stops),None)
                if eos is not None: tokens=tokens[:eos+1]
                text=tok.decode(tokens,skip_special_tokens=False,clean_up_tokenization_spaces=False)
                reward,status=numeric_score(text,q["answer"],eos is None)
                arr.append(dict(qid=q["qid"],rep=rep,prompt_ids=ids,response_ids=tokens,
                                reward=reward,status=status,gold=q["answer"],batch_seed=seed("rl",i)))
            save(file,arr)
        arr=read(file)
        require([(r["qid"],r["rep"]) for r in arr]==[(q["qid"],j) for q,j,_ in subset],"resume mismatch")
        answer.extend(arr)
        print("RL samples",len(answer),"of",len(tasks),flush=True)
    return answer


def open_positions(tok,record,n):
    vocab=tok.get_vocab()
    op,cl=vocab["<think>"],vocab["</think>"]
    active=op in record["prompt_ids"][-4:]
    result=[]
    for i,t in enumerate(record["response_ids"]):
        if t in (cl,tok.eos_token_id,tok.pad_token_id): break
        if t==op:
            active=True
        elif active and t not in tok.all_special_ids:
            result.append(i)
    if len(result)<=n: return result
    rng=np.random.default_rng(seed("rl_select",record["qid"],record["rep"]))
    return sorted(map(int,rng.choice(result,n,replace=False)))


def features(net,tok,record,n):
    """Save a short selection of hidden vectors on CPU, and no full response logits."""
    import torch
    pos=open_positions(tok,record,n)
    require(pos,"empty reasoning span")
    p=record["prompt_ids"]
    ids=torch.tensor([p+record["response_ids"][:max(pos)]],device=net.lm_head.weight.device)
    ix=torch.tensor(pos,device=ids.device)+len(p)-1
    with torch.inference_mode():
        layers=net.model(input_ids=ids,output_hidden_states=True,return_dict=True,use_cache=False).hidden_states
        require(len(layers)==net.config.num_hidden_layers+1,"layer count")
        hs=torch.stack([net.model.norm(h[0,ix]) for h in layers[1:-1]]+[layers[-1][0,ix]]).cpu()
    return dict(qid=record["qid"],rep=record["rep"],pos=pos,adv=record.get("adv"),
                actual=torch.tensor([record["response_ids"][k] for k in pos]),hs=hs)


def metrics(net,x,alter=None,depth=True):
    """Final-only readout change. Intermediate readouts use the original unembedding."""
    import torch
    data=x["hs"]
    dev=net.lm_head.weight.device
    records=[]
    with torch.inference_mode():
        for i in range(0,data.shape[1],32):
            h=data[:,i:i+32].to(dev)
            logits=net.lm_head(h[-1]).float()
            if alter is not None:
                A,B=alter
                logits+=net.lm_head((h[-1].float()@A@B).to(h.dtype)).float()
            lp=logits.log_softmax(-1)
            p=lp.exp()
            ent=-(lp*p).sum(-1)
            ix=x["actual"][i:i+len(lp)].to(dev)
            nll=-lp.gather(1,ix[:,None])[:,0]
            d=torch.full((len(ent),),len(h),device=dev,dtype=torch.long)
            if depth:
                for j,vec in enumerate(h[:-1],1):
                    q=net.lm_head(vec).float().softmax(-1)
                    js=(torch.special.entr((q+p)/2).sum(-1)-0.5*(torch.special.entr(q).sum(-1)+ent))/math.log(2)
                    d[(d==len(h)) & (js<=.5)]=j
            records.append(torch.stack([ent,nll,d.float()],1).cpu())
    h,nll,d=torch.cat(records).numpy().T
    return h,nll,d


def assign(x,values,p80):
    h,nll,d=values
    cut=math.ceil(.85*len(x["hs"]))
    cell=(h.astype(float)>=p80).astype(int)+2*(d>=cut).astype(int)
    return dict(x,cell=cell,depth=d,H=h,nll=nll)


def update_rows(x):
    """Normalize all arms to the same count in each trajectory."""
    rng=np.random.default_rng(seed(x["qid"],x["rep"],"mask"))
    z=x["cell"]
    sets={"random":np.arange(len(z)),"high":np.flatnonzero(z%2==1),
          "late":np.flatnonzero(z>=2),"D":np.flatnonzero(z==3),"C":np.flatnonzero(z==2)}
    count=min([12]+[len(v) for v in sets.values()])
    return {k:np.sort(rng.choice(ix,count,replace=False)) for k,ix in sets.items()}


def first_step(net,groups,A):
    """One on-policy-at-initialization score gradient under a constrained logit residual.
    The base samples are top-p/k; the surrogate log probability is unfiltered T=1.
    It is a reward-conditioned smoke test, not an unbiased estimate for the sampled policy.
    """
    import torch
    W=net.lm_head.weight
    arms=["random","high","late","D","C"]
    grads={k:torch.zeros(A.shape[1],A.shape[0],device=A.device) for k in arms}
    counts={k:0 for k in arms}
    with torch.inference_mode():
        for q,g in groups.items():
            for r in g:
                masks=update_rows(r)
                ids=torch.tensor(np.concatenate(list(masks.values())),device=W.device)
                n=len(ids)//len(arms)
                require(n>0,"missing mask support")
                h=r["hs"][-1].to(W.device)[ids]
                token=r["actual"].to(W.device)[ids]
                p=net.lm_head(h).float().softmax(-1)
                # Only the expected unembedding vector needs summation.
                e=torch.zeros_like(h,dtype=torch.float32)
                for i in range(0,len(W),8192):
                    e += p[:,i:i+8192]@W[i:i+8192].float()
                delta=(W[token].float()-e)*(r["adv"]/len(g)/len(groups)/n)
                X=h.float()@A
                for j,k in enumerate(arms):
                    s=slice(j*n,(j+1)*n)
                    grads[k]+=X[s].T@delta[s]
                    counts[k]+=n
    return grads,counts


def anchor_report(net,anchors,p80,A,grad):
    import torch
    # Shared nominal learning rate and norm cap across arms. No per-arm tuning.
    update=grad*min(.01,.25/max(float(grad.norm()),1e-12))
    stats=[]
    for before in anchors:
        after=assign(before,metrics(net,before,(A,update)),p80)
        counts=np.bincount(before["cell"]*4+after["cell"],minlength=16).reshape(4,4)
        stats.append(dict(qid=before["qid"],n=int(counts.sum()),transition_ABCD=counts.tolist(),
                     change_nll=float(np.mean(after["nll"]-before["nll"])),
                     change_H=float(np.mean(after["H"]-before["H"])),
                     change_depth=float(np.mean(after["depth"]-before["depth"])),
                     moved=int(counts.sum()-counts.trace())))
    return dict(gradient_norm=float(grad.norm()),update_norm=float(update.norm()),anchors=stats)


def rl(a):
    import torch
    out=a.out/"rl"
    plan=rl_plan(a.root)
    ids={k:[q["qid"] for q in v] for k,v in plan.items()}
    legacy=defaultdict(list)
    for r in map(json.loads,(a.root/"analysis/sequences.jsonl").read_bytes().splitlines()):
        if r["dataset"]=="math500": legacy[r["qid"]].append(r["correct"])
    audit=dict(tasks=ids,old_groups=len(legacy),old_mixed_string_only=sum(len(set(x))>1 for x in legacy.values()),
               old_used_for_optimizer=False)
    freeze(out/"check.json",audit)
    if a.stage=="rl-check":
        print(json.dumps(audit),flush=True)
        return
    folder=a.student or a.teacher
    tok,meta=model_meta(folder,a.student is None)
    freeze(out/"protocol.json",dict(meta,plan_hash=sha(plan),seed=SEED,max_new=a.max_new,
            draws=4,temperature=.6,top_p=.95,top_k=20,lr=.01,norm_cap=.25,rank=16))
    net=load_model(folder)
    rollouts=rl_rollouts(net,tok,plan["train"],out,a.max_new)
    mixed=select_mixed(rollouts)
    public=[{k:r[k] for k in ("qid","rep","reward","status","gold")} for r in rollouts]
    report=dict(tasks=ids,grades=public,mixed_qids=sorted(mixed),optimizer_executed=False,
                valid=sum(r["reward"] is not None for r in public),
                correct=sum(r["reward"]==1 for r in public),
                truncated=sum(r["status"]=="truncated" for r in public))
    def finish(reason):
        report["status"]=reason
        save(out/"summary.json",report)
        print("RL",reason,"mixed",len(mixed),out/"summary.json",flush=True)
    save(out/"grades.json",report)
    if len(mixed)<2:
        return finish("fewer_than_two_mixed_verified_groups")
    def baseline(q):
        r=read(a.root/"raw"/(q["qid"]+"-00.json"))
        require(r["dataset"]=="math500" and r["qid"]==q["qid"],"wrong anchor")
        return features(net,tok,dict(qid=q["qid"],rep=0,prompt_ids=r["prompt_ids"],
                       response_ids=r["tokens"][:1536]),128)
    cal=[baseline(q) for q in plan["cal"]]
    p80=float(np.percentile(np.concatenate([metrics(net,r,depth=False)[0] for r in cal]).astype(float),80))
    def fill(x):return assign(x,metrics(net,x),p80)
    anchors=[fill(baseline(q)) for q in plan["anchor"]]
    grouped={}
    for q,g in mixed.items():
        if min(len(open_positions(tok,r,192)) for r in g)<24:
            continue
        rows=[fill(features(net,tok,r,192)) for r in g]
        if all(len(update_rows(r)["random"]) for r in rows):
            grouped[q]=rows
    report.update(p80=p80,groups_with_all_masks=sorted(grouped))
    if len(grouped)<2:
        return finish("fewer_than_two_groups_with_all_masks")
    dim=net.config.hidden_size
    A=torch.randn((dim,16),generator=torch.Generator().manual_seed(SEED)).to("cuda")/math.sqrt(dim)
    grads,counts=first_step(net,grouped,A)
    report.update(optimizer_executed=True,positions_by_arm=counts,
           design="One low-rank final readout residual update. Fixed MATH prefixes, no AIME training. T=1 surrogate on filtered samples, no accuracy or representation-learning claim.",
           arms={k:anchor_report(net,anchors,p80,A,v) for k,v in grads.items()})
    finish("single_step_only")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--teacher",type=Path)
    p.add_argument("--student",type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--cases",type=Path)
    p.add_argument("--stage",choices=["teacher","student","kd","rl-check","rl"],default="kd")
    p.add_argument("--max-new",type=int,choices=(1024,1536),default=1536)
    p.add_argument("--limit",type=int,default=3500)
    p.add_argument("--pairs-per-bin",type=int,default=3)
    a=p.parse_args()
    require(0<a.limit<=4096 and 0<=a.pairs_per_bin<=8,"small pilots only")
    os.environ["HF_HUB_OFFLINE"]="1"
    os.environ["TOKENIZERS_PARALLELISM"]="false"
    if a.stage.startswith("rl"):
        rl(a)
    else:
        kd(a)


if __name__=="__main__":
    main()
