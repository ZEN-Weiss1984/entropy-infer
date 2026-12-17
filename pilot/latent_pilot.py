"""Offline Qwen3-8B pilot 3/5/9. Exactly one allocated GPU, no generation.

Position t is response zero-based. The source vector/cache slot for x_t
belongs to the LAST prefix token, not to x_t itself. The clean and edited
future passes consume exactly the original x_t..x_(t+7) and score the
recorded x_(t+1)..x_(t+8). These are local teacher-forced sensitivity
measures, never success rates, RL gains, or semantic categories.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import statistics
import time

import numpy as np
import torch

VERSION = "latent-pilot-1"
KV, RES, N = 31, 24, 8
SEED = 20261217
CELLS = "ABCD"
MAX_QUESTIONS = 8
EPS_V = .10
EPS_H = .03


def must(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return json.loads(Path(path).read_bytes())


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        for row in (data if path.suffix == ".jsonl" else [data]):
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=f)
    tmp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed(name):
    return int(hashlib.sha256((str(SEED)+"/"+str(name)).encode()).hexdigest()[:8], 16)


def choose(root, doc):
    """Preserve archived labels; only the preselected budgeted quartet per qid."""
    th = read(root/"analysis"/"thresholds.json")
    must(doc["regime"] == root.name and abs(doc["p80"]-th["p80"])<1e-6, "regime or P80 mismatch")
    qs = defaultdict(dict)
    verified = {}
    for c in doc["cases"]:
        if not c.get("budgeted"):
            continue
        q,k,t,i = c["qid"], c["cell"], c["trace_id"], c["pos"]
        must(k in list(CELLS) and k not in qs[q], "duplicate or unknown budgeted cell")
        must(Path(t).name == t and t not in (".",".."), "bad trace ID")
        z = doc["traces"][t]
        p,r = z["prompt_ids"],z["response_ids"]
        if t not in verified:
            path = root/"raw"/(t+".json")
            raw = read(path)
            must(sha(path)==z["raw_sha256"] and raw["tokens"]==r and raw["prompt_ids"]==p
                 and raw["qid"]==q and not raw["truncated"], "case/source mismatch")
            verified[t] = True
        must(q==z["qid"] and 0<=i<len(r)-N and r[i]==c["token_id"], "bad sampled token or horizon")
        stop=len(p)+i
        must(2<=stop<=4096, "too little/too much prefix")
        must(k == CELLS[int(c["H"]>=th["p80"])+2*int(c["depth"]>=31)], "frozen label mismatch")
        qs[q][k]=(c,p+r[:i],r[i:i+N+1])
    complete = sorted(q for q in qs if len(qs[q])==4)
    must(len(complete)<=MAX_QUESTIONS, "pilot limited to eight questions")
    coverage = {q:sorted(v) for q,v in qs.items()}
    return [qs[q][k] for q in complete for k in CELLS], coverage


def js(p,q):
    """Rows of probabilities. Use FP64 for cancellation near zero."""
    def ent(x): return torch.special.entr(x).sum(-1)
    p,q=p.double(),q.double()
    return ((ent((p+q)*.5)-(ent(p)+ent(q))*.5)/math.log(2.)).clamp_(0,1)


def layers_out(model, hs, actual):
    """Raw decoder residuals after each block, one token, final norm exactly once."""
    logits=model.lm_head(model.model.norm(torch.stack(hs))).float()
    p=logits.softmax(-1)
    best=logits.argmax(-1)
    h=torch.special.entr(p).sum(-1)
    j=js(p,p[-1]).cpu().numpy()
    adj=js(p[1:],p[:-1]).cpu().numpy()
    top=best.tolist()
    n=len(hs)
    f=next(k+1 for k,x in enumerate(j) if x<=.5)
    s=1+max([0]+[k+1 for k,x in enumerate(j) if x>.5])
    arg=1+max([0]+[k+1 for k,x in enumerate(top) if x!=top[-1]])
    k=RES-1
    direct=math.sqrt(j[k])
    length=np.sqrt(adj[k:]).sum()
    # Adjacent JS from 25 -> 26 through 34 -> 35, never using the endpoint.
    tail=adj[24:-1]
    must(n==36 and len(tail)==10 and np.isfinite(adj).all() and j[-1]<1e-8,"layer metrics")
    return dict(entropy_nat=h.tolist(), consensus_top1_id=top[-1], layer_top1=top,
                final_top1_probs=p[:,top[-1]].tolist(), actual_token_probs=p[:,actual].tolist(),
                js_to_final_bit=j.tolist(), adjacent_js_bit=adj.tolist(),
                first=f, stable=s, first_to_stable=s-f, last_argmax_stable=arg,
                switches=sum(a!=b for a,b in zip(top,top[1:])),
                switches_from24=sum(a!=b for a,b in zip(top[k:],top[k+1:])),
                reexit_04_06=bool(j[:30].min()<=.4 and j[29:35].max()>.6),
                js_adj_25_to_35=float(tail.mean()), excess_sqrt_js_from24=float(length-direct))


@contextmanager
def watch(model, delta=None):
    """Record only the final row. Optional unit vector added after layer 24."""
    hs,handles=[],[]
    def record(module, args, out):
        x=out[0] if isinstance(out,tuple) else out
        replacement=None
        if len(hs)==RES-1 and delta is not None:
            x=x.clone()
            h=x[0,-1].float()
            x[0,-1]=(h+h.norm()*delta).to(x.dtype)
            replacement=(x,)+out[1:] if isinstance(out,tuple) else x
        hs.append(x[0,-1].clone())
        return replacement
    try:
        for layer in model.model.layers:
            handles.append(layer.register_forward_hook(record))
        yield hs
    finally:
        for h in handles:
            h.remove()


def forward(model, ids, cache):
    out=model.model(input_ids=ids, use_cache=True, past_key_values=cache, return_dict=True)
    return out.last_hidden_state[0],out.past_key_values


def prefill(model, prefix, chunk=1024):
    """Avoid a full [prefix, vocabulary] logits allocation."""
    ids=torch.tensor([prefix],device=model.lm_head.weight.device,dtype=torch.long)
    cache=None
    for i in range(0,len(prefix),chunk):
        if i+chunk<len(prefix):
            _,cache=forward(model,ids[:,i:i+chunk],cache)
        else:
            with watch(model) as hs:
                final,cache=forward(model,ids[:,i:],cache)
            native=model.lm_head(final[-1:]).float().softmax(-1)[0]
    must(len(hs)==36 and cache.get_seq_length()==len(prefix) and hasattr(cache,"crop"),"cache or decoder hook")
    return hs,cache,native


def value(cache, slot):
    if hasattr(cache,"layers"):
        values=cache.layers[KV-1].values
    else:
        values=cache[KV-1][1]
    must(values.ndim==4 and values.shape[0]==1 and values.shape[2]==cache.get_seq_length(),"unexpected value layout")
    return values[0,:,slot,:]


def compare_future(clean, other, truth):
    p,q=clean.double().log_softmax(-1),other.double().log_softmax(-1)
    d=js(p.exp(),q.exp())
    nll=(p-q).gather(-1,truth[:,None])[:,0]
    return dict(js_bits=d.tolist(),nll_delta_nat=nll.tolist(),
                first_js=float(d[0]), mean_js=float(d.mean()), mean_nll_delta=float(nll.mean()))


def local_edit(model, cache, recorded, key):
    """Only V at prefix[-1], layer 31; dynamic cache cropped after every arm."""
    start=cache.get_seq_length()
    must(len(recorded)==N+1 and start>=2, "edit horizon")
    clean={j:value(cache,j).clone() for j in (-1,-2)}
    seq=torch.tensor(recorded,dtype=torch.long,device=clean[-1].device)
    def score():
        y,next_cache=forward(model,seq[None,:-1],cache)
        must(next_cache is cache and cache.get_seq_length()==start+N,"cache did not extend as expected")
        out=model.lm_head(y).float()
        cache.crop(start)
        must(cache.get_seq_length()==start,"bad cache crop")
        return out
    base=score()
    source=clean[-1].float()
    amplitude=source.norm()*EPS_V
    rng=np.random.default_rng(seed(key))
    random=torch.as_tensor(rng.normal(size=source.shape),device=source.device,dtype=torch.float)
    arms=[("source",-1,-source),("isotropic",-1,random),("adjacent",-2,-clean[-2].float())]
    edits={}
    for arm,j,direction in arms:
        must(direction.norm().item()>0 and amplitude.item()>0,"zero value norm")
        vec=value(cache,j)
        orig=clean[j].float()
        vec.copy_((orig+amplitude*direction/direction.norm()).to(vec.dtype))
        norm=float((vec.float()-orig).norm())
        must(norm>0,"intervention rounded away")
        changed=score()
        value(cache,j).copy_(clean[j])
        edits[arm]=dict(compare_future(base,changed,seq[1:]),actual_l2=norm,
                        ratio_to_original=norm/float(orig.norm()))
    for j in clean:
        must(torch.equal(value(cache,j),clean[j]),"restore mismatch")
    restored=score()
    edits["restored"]=compare_future(base,restored,seq[1:])
    must(max(edits["restored"]["js_bits"])<1e-9,"restored JS exceeded tolerance")
    return edits


def unit(x):
    length=np.linalg.norm(x,axis=-1,keepdims=True)
    must(np.all(length>1e-12), "degenerate vector")
    return x/length


def directions(features):
    """LOQO on complete quartets. Scores compare paired projections per held-out qid."""
    qs=sorted(features)
    if len(qs)<4:
        return {},dict(status="insufficient_quartets",n_questions=len(qs))
    folds={q:{} for q in qs}
    result=dict(status="exploratory",n_questions=len(qs),random_units=256)
    d=len(features[qs[0]]["A"])
    random=unit(np.random.default_rng(SEED).normal(size=(256,d)))
    for axis,contrasts in (("entropy",("BA","DC")),("depth",("CA","DB"))):
        diff=np.array([[unit(features[q][a])-unit(features[q][b]) for a,b in contrasts] for q in qs])
        means=diff.mean(1)
        leave=unit(np.stack([np.delete(means,i,axis=0).mean(0) for i in range(len(qs))]))
        for q,u in zip(qs,leave):
            folds[q][axis]=u
        proj=(diff*leave[:,None,:]).sum(-1)
        null=diff@random.T
        def concordance(z):
            return ((z>0)+.5*(z==0)).mean(axis=(0,1))
        score=concordance(proj)
        null_scores=concordance(null)
        result[axis]=dict(contrasts=list(contrasts),positive_fraction=float(score),
                         by_question={q:dict(zip(contrasts,x.tolist())) for q,x in zip(qs,proj)},
                         random_mean=float(null_scores.mean()),
                         random_fraction_p05_p95=np.percentile(null_scores,[5,95]).tolist(),
                         note="Random-direction reference only. Overlapping folds are not independent.")
    for q in qs:
        folds[q]["isotropic"]=unit(np.random.default_rng(seed(q)).normal(size=d))
    return folds,result


def steer(model,prefix,recorded,fold):
    """Fresh equal-shaped one-token passes, using only directions learned off-question."""
    _,cache,_=prefill(model,prefix[:-1])
    token=torch.tensor([[prefix[-1]]],device=model.lm_head.weight.device)
    start=len(prefix)-1
    def one(delta):
        with watch(model,delta) as hs:
            y,after=forward(model,token,cache)
        must(after is cache and cache.get_seq_length()==start+1,"steer cache")
        cache.crop(start)
        metrics=layers_out(model,hs,recorded[0])
        p=model.lm_head(y).double().softmax(-1)[0]
        return dict(entropy=metrics["entropy_nat"][-1],first=metrics["first"],stable=metrics["stable"],
                    top1=metrics["layer_top1"][-1],p_actual=float(p[recorded[0]])),p
    clean,p=one(None)
    arms=dict(clean=clean)
    for name,u in fold.items():
        for sign,s in ((-1,"minus"),(1,"plus")):
            delta=torch.as_tensor(u*(EPS_H*sign),device=token.device,dtype=torch.float)
            arm,x=one(delta)
            arm["js_clean_bit"]=float(js(p,x))
            arms[name+"_"+s]=arm
    return arms


def summarize(rows,steers):
    def mean(xs):
        return statistics.fmean(xs)
    result={}
    for k in CELLS:
        a=[r for r in rows if r["cell"]==k]
        result[k]=dict(n=len(a),label_changes=sum(r["replay_cell"]!=k for r in a),
                       final_top1_changes=sum(r["top1_changed"] for r in a),
                       mean_argmax_stable=mean(x["layer"]["last_argmax_stable"] for x in a),
                       mean_switches_from24=mean(x["layer"]["switches_from24"] for x in a),
                       mean_excess_sqrt_js_from24=mean(x["layer"]["excess_sqrt_js_from24"] for x in a),
                       strong_reexits=sum(x["layer"]["reexit_04_06"] for x in a),
                       intervention={arm:{field:mean(x["edit"][arm][field] for x in a)
                          for field in ["first_js","mean_js","mean_nll_delta"]}
                          for arm in ["source","adjacent","isotropic","restored"]})
    byq=defaultdict(dict)
    for r in rows:
        byq[r["qid"]][r["cell"]]=r["edit"]
    paired={}
    for pair in ("DB","CA"):
        differences={}
        for ctrl in ("restored","isotropic","adjacent"):
            def score(r):
                return r["source"]["mean_js"]-r[ctrl]["mean_js"]
            values={q:score(cells[pair[0]])-score(cells[pair[1]]) for q,cells in byq.items()}
            differences["source_minus_"+ctrl]=dict(mean=mean(values.values()),per_question=values)
        paired[pair]=differences
    steer_results={}
    if steers:
        for axis in ("entropy","depth","isotropic"):
            steer_results[axis]={field:mean(x["arms"][axis+"_plus"][field]-x["arms"][axis+"_minus"][field]
                                      for x in steers) for field in ("entropy","first","stable","p_actual")}
    return dict(cells=result,paired_mean_future_js_differences=paired,steer_plus_minus=steer_results)


@torch.inference_mode()
def execute(model,jobs,threshold,out):
    rows,steers=[],[]
    feats=defaultdict(dict)
    for i,(c,p,r) in enumerate(jobs):
        hs,cache,native=prefill(model,p)
        v=layers_out(model,hs,r[0])
        assertread=model.lm_head(model.model.norm(hs[-1])[None]).float().softmax(-1)[0]
        must(float(js(native,assertread))<=1e-6,"terminal mismatch")
        feats[c["qid"]][c["cell"]]=hs[RES-1].float().cpu().numpy().astype(float)
        edit=local_edit(model,cache,r,c["case_id"])
        del cache,hs
        label=CELLS[int(v["entropy_nat"][-1]>=threshold)+2*int(v["first"]>=31)]
        rows.append(dict(case_id=c["case_id"],qid=c["qid"],cell=c["cell"],trace_id=c["trace_id"],
                         pos=c["pos"],fixed_token=r[0],score_ids=r[1:],prefix_length=len(p),
                         replay_cell=label,delta_H=v["entropy_nat"][-1]-c["H"],delta_depth=v["first"]-c["depth"],
                         top1_changed=v["layer_top1"][-1]!=c["top1"],layer=v,edit=edit))
        print("latent 3/5",i+1,len(jobs),c["case_id"],flush=True)
    save(out/"latent_cases.jsonl",rows)
    folds,sep=directions(feats)
    if folds:
        for i,(c,p,r) in enumerate(jobs):
            arms=steer(model,p,r,folds[c["qid"]])
            steers.append(dict(case_id=c["case_id"],qid=c["qid"],cell=c["cell"],arms=arms))
            print("latent 9",i+1,len(jobs),c["case_id"],flush=True)
    save(out/"latent_steer.jsonl",steers)
    return dict(summarize(rows,steers),directions=sep,max_restored_js=max(
                    max(r["edit"]["restored"]["js_bits"]) for r in rows),
                original_vs_replay_cell_changes=sum(r["cell"]!=r["replay_cell"] for r in rows))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for f in ("cases","model","root","out"):
        ap.add_argument("--"+f,required=True,type=Path)
    a=ap.parse_args()
    t=time.monotonic()
    doc=read(a.cases)
    jobs,coverage=choose(a.root,doc)
    a.out.mkdir(parents=True,exist_ok=True)
    summary=a.out/"latent_summary.json"
    must(not summary.exists(),"output exists; choose a fresh --out")
    info=dict(version=VERSION,selected=len(jobs),coverage=coverage,threshold=doc["p80"],
              cases_sha256=sha(a.cases),code_sha256=sha(Path(__file__)),seed=SEED,
              intervention_layer=KV,vector_layer=RES,V_relative=EPS_V,residual_relative=EPS_H,
              horizon=N,note="Local teacher-forced metrics only. No final accuracy, acceleration or RL estimates.")
    if not jobs:
        save(summary,dict(info,status="insufficient_quartets"))
        return
    must(os.getenv("CUDA_VISIBLE_DEVICES") and torch.cuda.device_count()==1,"one allocated GPU required")
    must(torch.cuda.is_bf16_supported(),"BF16 required")
    import transformers
    from transformers import AutoConfig,AutoModelForCausalLM
    path=str(a.model.resolve(strict=True))
    cfg=AutoConfig.from_pretrained(path,trust_remote_code=False,local_files_only=True)
    must(cfg.model_type=="qwen3" and cfg.num_hidden_layers==36 and cfg.hidden_size==4096 and
         cfg.vocab_size==151936 and not getattr(cfg,"quantization_config",None),"Qwen3-8B BF16 only")
    torch.manual_seed(SEED)
    model=AutoModelForCausalLM.from_pretrained(path,torch_dtype=torch.bfloat16,trust_remote_code=False,
                            use_safetensors=True,local_files_only=True,attn_implementation="sdpa").eval().to("cuda:0")
    result=execute(model,jobs,doc["p80"],a.out)
    info.update(status="complete",host=socket.gethostname(),torch=torch.__version__,
                transformers=transformers.__version__,device=torch.cuda.get_device_name(0),
                cuda_visible=os.getenv("CUDA_VISIBLE_DEVICES"),seconds=time.monotonic()-t,
                peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,**result)
    save(summary,info)
    print("Completed local sensitivity checks",summary,flush=True)


if __name__=="__main__":
    main()
