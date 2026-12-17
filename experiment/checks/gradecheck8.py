"""Read-only AIME sensitivity analysis. Run python -B checks/gradecheck8.py.

All outputs go to checks/grading/. Only the frozen invalid_format category
can change. No model calls, sampling, arbitrary expression evaluation, or
changes to the original scores. A partial run never produces branch estimates.
"""
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from collections import Counter, defaultdict

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
import numpy as np
import analysis8 as a
import data8

YEARS = tuple(a.AIME)
REGIMES = ("primary", "robustness")
METRICS = ("Y", "signed_Q1_minus_Q2", "p1p2Y")
LABEL = re.compile(r"[A-Za-z](?:\s*[+\-*/]\s*[A-Za-z]){0,9}")
SUM = re.compile(r"[0-9]{1,6}(?:\s*\+\s*[0-9]{1,6}){1,9}")
WRAP = re.compile(r"\\boxed\s*\{([^{}]+)\}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def candidate(box):
    """Return a declared single answer and route before consulting the gold key.

    Only a single integer in a second box, or a simple equality with one
    terminal integer, is admissible. For a chained sum the numeric intermediate
    must agree exactly. This deliberately leaves other invalid formats untouched.
    """
    if not box or len(box) > 160:
        return None, ""
    parts = box.split("=")
    if len(parts) > 3:
        return None, ""
    rhs = parts[-1].strip()
    nested = WRAP.fullmatch(rhs)
    value = data8.aime_integer(nested[1] if nested else rhs)
    if value is None:
        return None, ""
    if len(parts) == 1:
        return (value, "nested") if nested else (None, "")
    lhs = parts[0].strip()
    if not LABEL.fullmatch(lhs):
        return None, ""
    if len(parts) == 3:
        middle = parts[1].strip()
        if not SUM.fullmatch(middle) or sum(map(int, middle.split("+"))) != value:
            return None, ""
    return value, "equality_nested" if nested else "equality"


def audit_answer(text, answer, dataset, truncated):
    require(dataset in YEARS, "Only AIME 24 and 25 can be audited")
    old, status = data8.grade(text, answer, dataset, truncated)
    result = dict(primary_status=status, primary_reward=old, audit_status=status,
                  audit_reward=old, route="", integer="", last_box="")
    if status != "invalid_format":
        return result
    final = text.rpartition("</think>")[2]
    box = data8.last_box(final)
    if not box:
        return result
    # Never write raw user/model text as an executable spreadsheet expression.
    sample = " ".join(box.split())
    result["last_box"] = "'" + sample[:160] + ("…" if len(sample) > 160 else "")
    number, route = candidate(box)
    if number is None:
        return result
    # Ignore a dangling later box or an unbalanced surrounding answer. Never
    # fall back to an earlier match by searching for the correct integer.
    idx = final.rfind("}")
    if (r"\boxed" in final[idx+1:] or final.count("{") != final.count("}")):
        return result
    correct = int(number == data8.aime_integer(answer))
    result.update(integer=number, route=route, audit_reward=correct,
                  audit_status="correct" if correct else "incorrect")
    return result


def assess(record, key, tokens, tok):
    txt = "" if record["truncated"] else tok.decode(tokens, skip_special_tokens=False)
    result = audit_answer(txt, key["answer"], key["dataset"], record["truncated"])
    require((result["primary_reward"], result["primary_status"]) ==
            (record["reward"], record["status"]),
            f"frozen grade does not reproduce for {record.get('key',record['trace_id'])}")
    return result


def raw_rows(folder, regime, keys, tok):
    schedule = folder / "schedule.json"
    targets = [j for j in read(schedule) if j["dataset"] in YEARS] if schedule.exists() else []
    rows = []
    for job in targets:
        tid = job["trace_id"]
        path = folder / "raw" / (tid+".json")
        if not path.exists():             # raw files are published atomically
            continue
        blob = path.read_bytes()
        record = json.loads(blob)
        q = keys[job["qid"]]
        require(Path(tid).name == tid and q["dataset"] == job["dataset"] and
                job["regime"] == regime and all(record[k] == v for k, v in job.items()),
                f"schedule changed for {tid}")
        rows.append(dict(regime=regime, dataset=q["dataset"], qid=q["qid"],
                         trace_id=tid, key=tid, sha256=digest(blob),
                         **assess(record, q, record["tokens"], tok)))
    return rows, len(targets)


def branch_rows(folder, keys, tok, raw_hashes):
    manifest = folder / "branches.jsonl"
    if not manifest.is_file():
        return [], [], None
    pdir = folder / "analysis"
    pair_data = (pdir / "pairs.jsonl").read_bytes()
    branch_data = manifest.read_bytes()
    pair_hash, branch_hash = digest(pair_data), digest(branch_data)
    require(read(pdir / "matching.json")["sha256"] == pair_hash, "pair file changed")
    pairs = [json.loads(x) for x in pair_data.splitlines()]
    plan = read(folder / "branch_plan.json")
    by_id = {p["pair_id"]: p for p in pairs}
    jobs = {j["key"]: j for j in plan}
    require(pairs and len(by_id) == len(pairs) and len(jobs) == len(plan) == len(pairs)*32,
            "bad pair/branch plan count")
    saved = read(pdir / "effects.json") if (pdir / "effects.json").exists() else None
    if saved is not None:
        require(saved.get("branches_complete") and saved["pairs_sha256"] == pair_hash and
                saved["branches_sha256"] == branch_hash, "original branch effects stale")

    @lru_cache(maxsize=12)
    def raw(tid):
        blob = (folder / "raw" / (tid+".json")).read_bytes()
        require(digest(blob) == raw_hashes[tid], f"changed prefix {tid}")
        return json.loads(blob)

    rows = []
    visited = set()
    for line in branch_data.splitlines():
        source = json.loads(line)
        name = source["key"]
        require(name in jobs and Path(name).name == name and name not in visited,
                "unexpected or duplicate continuation")
        visited.add(name)
        b = jobs[name]
        pid, side, arm, rep = (b[x] for x in ("pair_id", "side", "arm", "rep"))
        pair = by_id[pid]
        require(side in ("left", "right") and arm in (1, 2) and rep in range(8) and
                name == f"{pid}-{side}-{arm}-{rep}", f"incorrect arm or replicate {name}")
        point = pair[side]
        rec = raw(point["trace_id"])
        pos = point["pos"]
        q = keys[rec["qid"]]
        require(pair["qid"] == b["qid"] == rec["qid"] and pair["dataset"] == q["dataset"] and
                point["trace_id"] == b["trace_id"] and 0 <= pos < len(rec["tokens"]) and
                b["pos"] == pos and b["forced"] == point["top"+str(arm)] and
                all(source[k] == v for k, v in b.items()), f"wrong frozen action {name}")
        blob = (folder / "continuations" / (name+".json")).read_bytes()
        require(digest(blob) == source["sha256"], f"continuation checksum mismatch {name}")
        c = json.loads(blob)
        require(source["n_tokens"] == len(c["tokens"]) and
                all(source[k] == v for k, v in c.items() if k != "tokens"),
                f"continuation ledger mismatch {name}")
        ids = rec["tokens"][:pos] + [b["forced"]] + c["tokens"]
        require(len(ids) <= rec["max_new"], f"budget mismatch {name}")
        rows.append(dict(regime="branches", dataset=pair["dataset"], contrast=pair["contrast"],
                         **b, sha256=source["sha256"], **assess(c, q, ids, tok)))
    require(len(visited) == len(jobs), "branches.jsonl incomplete")
    return rows, pairs, saved


def contrasts(rows, pairs, saved=None):
    """Common resampling weights across both rules and their paired difference."""
    values = defaultdict(lambda: np.full((2, 2, 8), np.nan))
    groups = defaultdict(list)
    for row in rows:
        cell = values[row["pair_id"], row["side"]][:, row["arm"]-1, row["rep"]]
        require(np.isnan(cell).all(), "replicate reused")
        cell[:] = row["primary_reward"], row["audit_reward"]
    for pair in pairs:
        pid, key = pair["pair_id"], (pair["dataset"], pair["qid"])
        left, right = pair["left"], pair["right"]
        contributions = []
        for side in ("left", "right"):
            arr = values[pid, side]
            require(np.isfinite(arr).all(), "incomplete branch rewards")
            contributions.append(np.stack([a.scores(arms, pair[side]) for arms in arr]))
        both = contributions[0] - contributions[1]
        for year in (pair["dataset"], "aime"):
            for name, keep in (("main", True), ("strict", pair["strict"]),
                               ("stable", left["stable_depth"] >= 31 > right["stable_depth"]),
                               ("tail_js", left["tail_js"] > right["tail_js"]),
                               ("tail_cos", left["tail_cos"] > right["tail_cos"])):
                if keep:
                    groups[pair["contrast"], year, name].append((key, both))
    output = []
    if saved is not None:
        require(saved["bootstrap"] == a.REPS and
                {"_".join(k) for k in groups} == set(saved["strata"]), "unexpected strata")
    for (contrast, year, name), items in groups.items():
        qs, x = zip(*items)
        require(len(set(qs)) == len(qs), "duplicate matched question")
        w = a.resample(qs)
        enough = len(qs) > len(set(q[0] for q in qs))
        old, new = (a.average(np.stack(x)[:, i], w) for i in (0, 1))
        for mode, matrix in (("primary", old), ("audit", new), ("change", new-old)):
            summary = a.estimates(matrix, METRICS, enough)
            for label, stat in summary.items():
                ci = stat["ci95"]
                if saved is not None and mode == "primary":
                    ref = saved["strata"][f"{contrast}_{year}_{name}"]
                    original = ref["effects"][label]
                    require(ref["questions"] == len(qs) and
                            abs(stat["mean"] - original["mean"]) < 1e-12 and
                            ((ci is None and original["ci95"] is None) or
                             (ci is not None and original["ci95"] is not None and
                              np.allclose(ci, original["ci95"], rtol=0, atol=1e-12))),
                            "frozen branch estimates do not reproduce")
                output.append(dict(contrast=contrast, dataset=year, subset=name, rule=mode,
                                   metric=label, questions=len(qs), estimate=stat["mean"],
                                   lo95="" if ci is None else float(ci[0]),
                                   hi95="" if ci is None else float(ci[1])))
    return output


def csv_write(path, rows, fields):
    with path.open("w", encoding="utf-8-sig", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def report(rows, effects, planned):
    text = ["# AIME 判分敏感性复核", "",
            "本项为观察格式异常后的补充检查。所有正式判分和配对保持不变。只复核原判为格式错误的最终答案，"
            "接受单个嵌套整数框或以单个整数结束的简单等式，数值限 0 至 999。"
            "若等式中另有一步数字加法，要求其和等于末值。截断、缺失边界和歧义答案维持原判。", "",
            "| 记录 | 题集 | 题数 | 条数 | 原格式错误 | 可恢复整数 | 新增正确 | 原成功率 | 复核成功率 |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for kind, label in (("primary", "主档"), ("robustness", "复核档"), ("branches", "分支")):
        current = [r for r in rows if r["regime"] == kind]
        for yr in (*YEARS, "aime"):
            part = [r for r in current if r["dataset"] == yr or yr == "aime"]
            if not part:
                continue
            n = len(part)
            before = sum(r["primary_reward"] for r in part)
            after = sum(r["audit_reward"] for r in part)
            bad = sum(r["primary_status"] == "invalid_format" for r in part)
            ok = sum(bool(r["route"]) for r in part)
            text.append(f"| {label} | {yr} | {len({r['qid'] for r in part})} | {n} | {bad} | {ok} | "
                        f"{after-before} | {before/n:.2%} | {after/n:.2%} |")
    counts = Counter(x["regime"] for x in rows)
    text.extend(["", "每条生成等权，分支行汇总两种强制候选的全部独立续写。"
                 f"主档已收录 {counts['primary']}/{planned['primary']} 条，"
                 f"复核档已收录 {counts['robustness']}/{planned['robustness']} 条。"
                 "未收齐时这是中途快照，仅用于检查判分器。", ""])
    if not effects:
        text.append("没有完整分支清单，暂不估计分支影响。")
    else:
        text.extend(["## 候选改选效应", "",
                     "按预设配对重复计算两种口径。ΔY 为两组中两半独立成功率差乘积的均值之差。"
                     f"在年份内按题复用相同的 {a.REPS:,} 次重采样。区间描述复核与原估计的配对变化。", "",
                     "| 对比 | 题数 | 原 ΔY | 复核 ΔY | 变化 | 变化的 95% 区间 |",
                     "|---|---:|---:|---:|---:|---:|"])
        for key in ("DB", "CA"):
            vals = {e["rule"]: e for e in effects if e["metric"] == "Y" and
                    e["dataset"] == "aime" and e["subset"] == "main" and e["contrast"] == key}
            if not vals:
                continue
            diff = vals["change"]
            interval = "—" if diff["lo95"] == "" else f"[{diff['lo95']:.5f}, {diff['hi95']:.5f}]"
            text.append(f"| {key[0]}−{key[1]} | {diff['questions']} | {vals['primary']['estimate']:.5f} | "
                        f"{vals['audit']['estimate']:.5f} | {diff['estimate']:.5f} | {interval} |")
        text.extend(["", "分年、严格匹配、持续收敛和去末层对照见 [分支统计](effects.csv)。"
                     "复核仅改变答案解析，不能据此推断训练收益。"])
    text += ["", "[逐条判分](records.csv) · [格式异常与复核详情](review.csv)", ""]
    return "\n".join(text)


def main(base=BASE, tok=None):
    if tok is None:
        from tokenizers import Tokenizer
        model = Path(os.environ["FAST"]) if os.getenv("FAST") else base / "models"
        tok = Tokenizer.from_file(str(model / "Qwen3-8B/tokenizer.json"))
    data = (base / "data/questions.jsonl").read_bytes()
    require(digest(data) == read(base / "data/manifest.json")["questions_sha256"], "question set changed")
    keys = {x["qid"]: x for x in map(json.loads, data.splitlines())}
    rows, planned = [], {}
    for regime in REGIMES:
        batch, planned[regime] = raw_rows(base / "runs" / regime, regime, keys, tok)
        rows.extend(batch)
    hashes = {row["trace_id"]: row["sha256"] for row in rows if row["regime"] == "primary"}
    branches, pairs, original = branch_rows(base / "runs/primary", keys, tok, hashes)
    rows.extend(branches)
    effects = contrasts(branches, pairs, original)
    dest = base / "checks/grading"
    dest.mkdir(parents=True, exist_ok=True)
    fields = ("regime dataset qid trace_id key contrast pair_id side arm rep pos forced seed pilot "
              "primary_status primary_reward audit_status audit_reward route integer last_box sha256").split()
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        d = Path(tmp)
        csv_write(d/"records.csv", rows, fields)
        csv_write(d/"review.csv", [r for r in rows if r["primary_status"] == "invalid_format"], fields)
        csv_write(d/"effects.csv", effects,
                  "contrast dataset subset rule metric questions estimate lo95 hi95".split())
        (d / "report.md").write_text(report(rows, effects, planned), encoding="utf8")
        for name in ("records.csv", "review.csv", "effects.csv", "report.md"):
            (d/name).replace(dest/name)
    print(f"{dest/'report.md'}  records={len(rows)}  branches={len(branches)}  "
          f"recovered={sum(bool(r['route']) for r in rows)}  "
          f"added_correct={sum(r['audit_reward']-r['primary_reward'] for r in rows)}")


if __name__ == "__main__":
    main()
