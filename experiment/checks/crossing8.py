"""Post-hoc diagnosis of the first vs sustained criterion. No generation or scoring.
At the 30/31 cut, the changed positions split into two disjoint, exhaustive events:
- J30>.5 after an earlier hit in 1..29;
- J30<=.5 followed by a miss in 31..35.
Both the threshold grid and the .40/.60 margin here are exploratory."""
import json, sys
from pathlib import Path
from collections import defaultdict
import numpy as np
BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import analysis8 as a


def events(js):
    lo, hi, at = js[:, :30].min(1), js[:, 29:35].max(1), js[:, 29]
    first = lo > .5
    persistent = hi > .5
    r = dict(first=first, at30=at > .5, stable=persistent, switched=persistent & ~first,
             miss_at30=(at > .5) & ~first, miss_after30=(at <= .5) & persistent,
             margin=(lo <= .4) & (hi > .6))
    assert np.all(r["switched"] == (r["miss_at30"] | r["miss_after30"]))
    assert not np.any(first & ~persistent) and not np.any(r["margin"] & ~r["switched"])
    for g in [.25, .50, .75]:
        for cut in [29, 31, 33, 35]:
            r[f"stable_g{g:.2f}_cut{cut}"] = js[:, cut-2:35].max(1) > g
    return r


def estimate(root, label):
    datasets = a.AIME if label == 'aime' else [label]
    jobs = [q for q in json.loads((root/'schedule.json').read_text()) if q['dataset'] in datasets]
    threshold = json.loads((root/'calibration.json').read_text())['p80']
    x = defaultdict(list)
    valid = 0
    for j in jobs:
        with np.load(root/'traces'/(j['trace_id']+'.npz'),allow_pickle=False) as f:
            assert f['qid'].item() == j['qid']
            v = f['valid']
            high = f['H'][v].astype(float) >= threshold
            js = f['js'][v]
        if not len(js): continue
        valid += len(js)
        r = events(js)
        def row(sel):
            return [np.mean(sel), *[np.mean(m & sel) for m in r.values()]]
        x[j['dataset'],j['qid']].append(row(high)+row(~high))
    keys = sorted(x)
    z = a.average(np.stack([np.mean(x[k],0) for k in keys]), a.resample(keys))
    hh, ll = np.split(z, 2, axis=1)
    h, l = [a.divide(v[:, 1:], v[:, :1]) for v in [hh, ll]]
    names = [s + '_' + k for s in ['high','low','gap'] for k in r]
    ans = a.estimates(np.column_stack([h,l,h-l]),names)
    for suffix in ('first','stable'):
        base = json.loads((BASE/'checks/stability'/f'{root.name}_{label}.json').read_text())['question_equal']
        assert abs(ans['gap_'+suffix]['mean'] - base[suffix+'_gap']['mean']) < 1e-10
    print(root.name,label,valid, {k:round(v['mean'],5) for k,v in ans.items() if k.startswith('gap_')},flush=True)
    a.write(BASE/'checks/stability'/f'crossing_{root.name}_{label}.json',
            dict(regime=root.name,dataset=label,positions=valid,n_questions=len(x),conditional=ans))


if __name__ == '__main__':
    for regime, label in [('primary','aime'),('robustness','aime'),('robustness','hmmt25')]:
        estimate(BASE/'runs'/regime,label)
