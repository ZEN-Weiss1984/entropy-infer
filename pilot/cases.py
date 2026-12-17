"""Sample original Qwen3-8B response positions, without a model or label filtering.

python cases.py --root experiment/runs/primary --out reports --regime primary
Only Python's standard library is required, even for reading the frozen NPZ files.
"""
import argparse
from array import array
import ast
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import struct
import sys
import zipfile


def check(ok, message):
    if not ok:
        raise ValueError(str(message))


def rank(seed, *parts):
    return hashlib.sha256(json.dumps([seed, *parts], ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def npy(z, key, shape):
    """Strict reader for the C-order, non-object arrays written by run8.replay."""
    with z.open(key + '.npy') as f:
        check(f.read(6) == b'\x93NUMPY', key)
        version = f.read(2)
        check(version in (b'\x01\0', b'\x02\0', b'\x03\0'), key)
        length = int.from_bytes(f.read(2 if version[0] == 1 else 4), 'little')
        check(0 < length <= 65536, key)
        h = ast.literal_eval(f.read(length).decode('ascii'))
        check(h['shape'] == shape and not h['fortran_order'], key)
        dtype = h['descr']
        n = math.prod(shape)
        if dtype.startswith('<U'):
            stride = int(dtype[2:]) * 4
            check(0 < stride <= 2048, key)
            raw = f.read(n*stride + 1)
            check(len(raw) == n*stride, key)
            vals = [raw[j:j+stride].decode('utf-32-le').rstrip('\0')
                    for j in range(0, len(raw), stride)]
        else:
            code = {'<i4':'i','<i8':'q','|i1':'b','|b1':'B','|u1':'B','<f4':'f','<f8':'d'}.get(dtype)
            check(code is not None, (key, dtype))
            vals = array(code)
            check(vals.itemsize == int(dtype[-1]), key)
            vals.frombytes(f.read(n * vals.itemsize + 1))
            check(len(vals) == n, key)
            if sys.byteorder == 'big' and vals.itemsize > 1:
                vals.byteswap()
        return vals if shape else vals[0]


def read(path):
    return json.loads(path.read_bytes())


def choose(root, seed, per_year):
    """Uniform SHA-256 permutation of questions and eligible traces within question."""
    check(1 <= per_year <= 30, 'per_year must be 1..30')
    groups = defaultdict(lambda: defaultdict(list))
    for line in (root/'analysis/sequences.jsonl').read_text(encoding='utf8').splitlines():
        s = json.loads(line)
        if s['dataset'] in ('aime24', 'aime25') and not s['truncated'] and s['valid'] > 0:
            groups[s['dataset']][s['qid']].append(s)
    for dataset in ('aime24','aime25'):
        qs = sorted(groups[dataset], key=lambda q: rank(seed,'question',q))
        check(len(qs) >= per_year, 'not enough nontruncated ' + dataset)
        for order, qid in enumerate(qs[:per_year]):
            yield order, min(groups[dataset][qid],
                             key=lambda s: rank(seed,'trajectory',s['trace_id']))


def load_one(root, s, regime, questions):
    tid, qid, n = s['trace_id'], s['qid'], s['tokens']
    check(Path(tid).name == tid and 0 < n <= 28672, tid)
    p = root/'raw'/(tid+'.json')
    npz = root/'traces'/(tid+'.npz')
    r = read(p)
    q = questions[qid]
    check(r['trace_id'] == tid and r['qid'] == qid and
          r['dataset'] == s['dataset'] == q['dataset'] and
          r['regime'] == regime and not r['truncated'], 'trace mismatch '+tid)
    check(len(r['tokens']) == n and r['prompt_ids'] and
          all(type(i) is int and i >= 0 for i in r['prompt_ids'] + r['tokens']), tid)
    raw_sha = sha(p)
    with zipfile.ZipFile(npz) as z:
        for key, expected in [('trace_id',tid),('qid',qid),('dataset',s['dataset']),
                              ('raw_sha256',raw_sha),('truncated',False)]:
            check(npy(z,key,()) == expected, 'NPZ mismatch '+tid+' '+key)
        data = {k:npy(z,k,(n,)) for k in
                'H p1 p2 top1 top2 pos valid eligible kind tail_cos tail_js'.split()}
        data['js'] = npy(z,'js',(n,36))
    check(sum(data['valid']) == s['valid'] and
          all(i==j for i,j in enumerate(data['pos'])), 'invalid alignment '+tid)
    trace = dict(trace_id=tid, qid=qid, dataset=s['dataset'], problem=q['problem'],
                 prompt_ids=r['prompt_ids'],response_ids=r['tokens'], truncated=False,
                 raw_sha256=raw_sha, features_sha256=sha(npz))
    return trace, data


def sample(trace, data, p80, seed, order):
    tid = trace['trace_id']
    cells = defaultdict(list)
    meta = {}
    prompt_len = len(trace['prompt_ids'])
    # Preserve valid positions in the late tail for the human-reading slot.
    for i, valid in enumerate(data['valid']):
        if not valid:
            continue
        js = data['js'][i*36:(i+1)*36]
        check(abs(js[-1]) < 1e-6 and all(0 <= x <= 1 for x in js), 'invalid JSD')
        first = next(k for k,d in enumerate(js,1) if d<=.5)
        stable = 1 + max((k for k,d in enumerate(js,1) if d>.5),default=0)
        high = data['H'][i] >= p80
        cell = 'ABCD'[int(high) + 2*int(first>=31)]
        upper = data['H'][i] >= (.70 if high else .05)
        early = (i<=3500 and prompt_len+i+1<=4096 and
                 len(trace['response_ids'])-i-1>=8 and bool(data['eligible'][i]))
        meta[i] = first, stable, upper, early
        cells[cell].append(i)
    result = []
    for cell in 'ABCD':
        available = list(cells[cell])
        for slot in (0,1):
            # Within each 4-question block the short slot spans the four
            # entropy-band x return combinations. Full slot has opposite targets.
            target_high = bool((order + slot) % 2)
            target_flip = bool((order//2 + slot) % 2) if cell in 'AB' else None
            pool = [i for i in available if slot or meta[i][3]]
            if not pool:
                continue
            def misses(i):
                _, stable, upper, _ = meta[i]
                return (int(upper != target_high),
                        int(target_flip is not None and (stable>=31)!=target_flip))
            best = min(map(misses,pool))
            candidates = [i for i in pool if misses(i)==best]
            i = min(candidates,key=lambda j:rank(seed,'position',tid,cell,slot,j))
            available.remove(i)
            first,stable,upper,early = meta[i]
            js = list(data['js'][i*36:(i+1)*36])
            entry = {k:data[k][i] for k in 'H p1 p2 top1 top2 kind tail_js tail_cos'.split()}
            entry.update(case_id=rank(seed,'case',tid,i)[:16], trace_id=tid, qid=trace['qid'],
                         dataset=trace['dataset'], pos=i, token_id=trace['response_ids'][i],
                         cell=cell, js=js, depth=first, stable_depth=stable,
                         switched=first<31<=stable, budgeted=slot==0,
                         within_budget=early, upper_band=upper, target_upper=target_high,
                         target_switch=target_flip, fallback=bool(any(best)),
                         eligible=bool(data['eligible'][i]), pool_n=len(pool), stratum_n=len(candidates))
            result.append(entry)
    return result


def extract(root, regime='primary', seed=20261217, per_year=4):
    root = Path(root)
    threshold = read(root/'analysis/thresholds.json')
    check(threshold['deep_from']==31 and threshold['js_bits']==.5, 'unexpected depth rule')
    p80 = float(threshold['p80'])
    check(.05 < p80 < .70, 'unexpected entropy threshold for these sampling bands')
    manifest = read(root.parent/'experiment.json')
    source = root.parent.parent/'data/questions.jsonl'
    check(manifest['data']==sha(source), 'questions digest mismatch')
    questions = {x['qid']:x for x in map(json.loads,source.read_bytes().splitlines())}
    traces, cases = {}, []
    for order, row in choose(root,seed,per_year):
        tr, data = load_one(root,row,regime,questions)
        traces[row['trace_id']] = tr
        cases.extend(sample(tr, data, p80, seed, order))
    check(cases and len(set(x['case_id'] for x in cases))==len(cases), 'bad cases')
    cases.sort(key=lambda x:rank(seed,'blind',x['case_id']))
    return dict(schema=1, model=manifest['model'],regime=regime,p80=p80,seed=seed,
                per_year=per_year,tokenizer_sha256=manifest['files']['tokenizer.json'][1],
                thresholds=threshold,traces=traces,cases=cases)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--regime',choices=['primary','robustness'],default='primary')
    p.add_argument('--seed',type=int,default=20261217)
    p.add_argument('--per-year',type=int,default=4)
    args=p.parse_args()
    result=extract(args.root,args.regime,args.seed,args.per_year)
    args.out.mkdir(exist_ok=True,parents=True)
    dest=args.out/'cases.json'
    raw=json.dumps(result,ensure_ascii=False,allow_nan=False,separators=(',',':')).encode()
    if dest.exists():
        check(dest.read_bytes()==raw, 'cases.json changed; choose another output directory')
    else:
        tmp=dest.with_suffix('.tmp')
        tmp.write_bytes(raw)
        tmp.replace(dest)
    print(dest,'sha256',sha(dest),'traces',len(result['traces']),'all',
          dict(Counter(x['cell'] for x in result['cases'])),'budgeted',
          dict(Counter(x['cell'] for x in result['cases'] if x['budgeted'])),
          'fallbacks',sum(x['fallback'] for x in result['cases']))


if __name__=='__main__':
    main()
