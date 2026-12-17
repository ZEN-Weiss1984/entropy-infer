"""Exploratory overlap of high full-vocabulary entropy with low top-1 probability.

Run python -B checks/p1audit8.py in the experiment. Each .jsonl records per-trace
means over valid thinking tokens. The .json averages traces within question, then
questions equally. Ratios are formed after averaging in each bootstrap replicate.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import analysis8 as a


def load(root, job):
    """Avoid decompressing the large per-layer arrays."""
    path = root / "traces" / (job["trace_id"] + ".npz")
    with np.load(path, allow_pickle=False) as f:
        a.check(all(f[k].item() == job[k] for k in ("dataset", "qid", "trace_id")), path)
        valid, H, p = f["valid"], f["H"], f["p1"]
    a.check(valid.dtype.kind == "b" and valid.ndim == 1 and valid.shape == H.shape == p.shape, path)
    H, p = H[valid].astype(float), p[valid].astype(float)
    a.check(np.isfinite(H).all() and (H >= -1e-5).all() and ((p >= -1e-6) & (p <= 1+1e-6)).all(), path)
    return H, p.clip(0, 1)


def calibrate(root, jobs):
    frozen = json.loads((root / "calibration.json").read_text())
    cal = [load(root, j) for j in jobs if j["dataset"] == "math500"]
    a.check(len(cal) == frozen["n"] > 0, "calibration trace count changed")
    H, p = map(np.concatenate, zip(*cal))
    a.check(len(H) == frozen["n_cal"] > 0 and a.calibration_thresholds(H)["p80"] == frozen["p80"],
            "calibration tokens or H threshold changed")
    cut = float(np.percentile(p, 20))
    return dict(n_cal=len(H), H_p80=frozen["p80"], p1_p20=cut, low_p1_cal=float((p <= cut).mean()))


FIELDS = ("p1_lt_05 p1_gt_05 high_H low_p1 high_and_low high_and_p1_gt_05 "
          "H_mass_high binary_mass_high spearman_H_neg_p1").split()


def measure(H, p, cal):
    high, low = H >= cal["H_p80"], p <= cal["p1_p20"]
    u = p[high]
    binary = -sum(x * np.log(x.clip(1e-300)) for x in (u, 1-u))
    # Both entropy masses are in nats per valid token, including zeros outside high H.
    return np.array([(p < .5).mean(), (p > .5).mean(), high.mean(), low.mean(),
                     (high & low).mean(), (high & (p > .5)).mean(), H[high].sum()/len(H),
                     binary.sum()/len(H), a.spearman(H, -p)])


def summarize(by):
    keys = sorted(by)
    means = np.stack([a.average(np.stack(by[k]), np.ones(len(by[k]))) for k in keys])
    x = a.average(means, a.resample(keys))
    _, gt, high, low, both, high_gt, H, binary, _ = x.T
    div = a.divide
    derived = dict(
        low_given_high=div(both, high), high_given_low=div(both, low),
        jaccard=div(both, high+low-both), disagreement=high+low-2*both,
        high_given_p1_gt_05=div(high_gt, gt), p1_gt_05_given_high=div(high_gt, high),
        H_nats_given_high=div(H, high), binary_nats_given_high=div(binary, high),
        tail_nats_given_high=div(H-binary, high), binary_share_high=div(binary, H),
        tail_share_high=div(H-binary, H))
    supported = len(keys) > len({k[0] for k in keys})
    return a.estimates(np.column_stack([x, *derived.values()]), FIELDS + list(derived), supported)


def analyze(root, jobs, cal, dataset, out):
    groups = a.AIME if dataset == "aime" else (dataset,)
    todo = [j for j in jobs if j["dataset"] in groups]
    a.check(set(j["dataset"] for j in todo) == set(groups), "missing scheduled dataset")
    by, rows = defaultdict(list), []
    for job in todo:
        H, p = load(root, job)
        row = {k: job[k] for k in ("dataset", "qid", "trace_id")}
        row["valid"] = len(H)
        if len(H):
            values = measure(H, p, cal)
            by[job["dataset"], job["qid"]].append(values)
            row.update({k: float(v) if np.isfinite(v) else None for k, v in zip(FIELDS, values)})
        rows.append(row)
    a.check(by, "no valid traces")
    path = out / (root.name + "_" + dataset)
    result = dict(exploratory=True, regime=root.name, dataset=dataset, calibration=cal,
                  questions=len(by), traces=len(rows), empty=sum(r["valid"] == 0 for r in rows),
                  valid_tokens=sum(r["valid"] for r in rows),
                  spearman_traces=sum(r.get("spearman_H_neg_p1") is not None for r in rows),
                  definitions="H >= H_p80 and p1 <= p1_p20 define high and low respectively. "
                  "Both cuts use pooled valid MATH-500 tokens within regime. Jaccard is intersection/union. "
                  "Spearman is within trace, omitting undefined correlations. Binary is h(p1) in nats. "
                  "Tail is H-h(p1). Shares divide high-H component mass by high-H total entropy mass. "
                  "Average tokens within trace, nonempty traces within question, then questions equally "
                  "before ratios. Resample questions within dataset with fixed calibration.",
                  bootstrap=a.REPS, seed=a.SEED, question_equal=summarize(by),
                  per_trace_sha256=a.write(path.with_suffix(".jsonl"), rows))
    a.write(path.with_suffix(".json"), result)
    return result


def main(base=BASE):
    out = base / "checks" / "p1audit"
    out.mkdir(parents=True, exist_ok=True)
    for regime in ("primary", "robustness"):
        root = base / "runs" / regime
        jobs = json.loads((root / "schedule.json").read_text())
        a.check(len({j["trace_id"] for j in jobs}) == len(jobs) and
                all(j["regime"] == regime for j in jobs), "invalid schedule")
        cal = calibrate(root, jobs)
        for dataset in (["aime"] if regime == "primary" else ["aime", "hmmt25"]):
            data = analyze(root, jobs, cal, dataset, out)
            print(regime, dataset, cal, {k: v["mean"] for k, v in data["question_equal"].items()}, flush=True)


if __name__ == "__main__":
    main()
