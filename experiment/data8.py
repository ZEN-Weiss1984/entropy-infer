"""Freeze the Qwen3-8B analysis set and grade complete model responses.

python data8.py --out data --public        # HTTPS, public rows, no HF login
python data8.py --out data --offline       # datasets library + its cache
python data8.py --out data --local raw     # math500.jsonl, aime24.jsonl,
                                          # aime25.jsonl, hmmt25.jsonl

Local input files contain the complete original splits. Without a source
option, use datasets with a pinned Hub revision. All outputs are immutable:
choose a new directory to freeze new data. Never put reference answers into
the prompt. HMMT and MATH scores are conservative string checks only.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
import unicodedata
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

SEED = "20261216"
# repository, split, native id, full row count
SOURCES = {
    "math500": ("HuggingFaceH4/MATH-500", "test", "unique_id", 500),
    "aime24": ("HuggingFaceH4/aime_2024", "train", "id", 30),
    "aime25": ("MathArena/aime_2025", "train", "problem_idx", 30),
    "hmmt25": ("MathArena/hmmt_feb_2025", "train", "problem_idx", 30),
}


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def public_rows(repo, split, count):
    """Read revision-stamped, complete rows. Never mix revisions or pages."""
    rows, revision = [], None
    for offset in range(0, count, 100):
        query = urlencode(dict(dataset=repo, config="default", split=split,
                               offset=offset, length=min(100, count - offset)))
        for attempt in range(4):
            try:
                with urlopen("https://datasets-server.huggingface.co/rows?" + query,
                             timeout=45) as response:
                    rev = response.headers.get("X-Revision", "")
                    doc = json.load(response)
                break
            except (URLError, TimeoutError, ConnectionError):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        if not re.fullmatch(r"[0-9a-f]{40}", rev) or revision not in (None, rev):
            raise ValueError(f"{repo}: missing or inconsistent revision")
        if doc["num_rows_total"] != count or doc.get("partial"):
            raise ValueError(f"{repo}: incomplete split")
        revision = rev
        for item in doc["rows"]:
            if item.get("truncated_cells") or item["row_idx"] != len(rows):
                raise ValueError(f"{repo}: skipped or truncated data")
            rows.append(item["row"])
    return rows, {"source": "public-rows", "revision": revision}


def read_split(key, local, offline, public):
    repo, split, _, count = SOURCES[key]
    if local is not None:
        path = Path(local) / (key + ".jsonl")
        raw = path.read_bytes()
        rows = [json.loads(line) for line in raw.decode("utf-8-sig").split("\n")
                if line.strip()]
        return rows, {"source": path.name, "file_sha256": hashlib.sha256(raw).hexdigest(),
                      "revision": None}
    if public:
        return public_rows(repo, split, count)
    if offline:
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
    from datasets import load_dataset
    revision = None
    if not offline:
        from huggingface_hub import HfApi
        revision = HfApi().dataset_info(repo).sha
        if not revision:
            raise ValueError(f"{repo}: missing Hub revision")
    data = load_dataset(repo, "default", split=split, revision=revision)
    return list(data), {"source": "cache" if offline else "datasets",
                        "revision": revision, "datasets_fingerprint": data._fingerprint}


def aime_integer(s):
    s = str(s).strip()
    if re.fullmatch(r"[0-9]{1,32}", s) and int(s) <= 999:
        return int(s)
    return None


def normalize(key, row):
    if not isinstance(row, dict):
        raise ValueError(f"{key}: expected JSON object")
    uid = row.get(SOURCES[key][2], row.get("unique_id"))
    problem, answer = row.get("problem"), row.get("answer")
    if not isinstance(problem, str) or not problem.strip():
        raise ValueError(f"{key}: missing problem")
    for field in (uid, answer):
        if type(field) not in (int, str) or not str(field).strip():
            raise ValueError(f"{key}: invalid ID or answer")
    uid, answer = str(uid).strip(), str(answer).strip()
    if key.startswith("aime") and aime_integer(answer) is None:
        raise ValueError(f"{key}: invalid AIME reference for {uid}")
    # Keep the original id (including MATH paths) for the preregistered sort.
    # qid is also safe as a filename on the cluster.
    short = uid if re.fullmatch(r"[0-9]{1,10}", uid) else sha(uid)[:20]
    return dict(qid=key + "-" + short, dataset=key, problem=problem.strip(),
                answer=answer, unique_id=uid)


def problem_hash(row):
    return sha(" ".join(unicodedata.normalize("NFC", row["problem"]).split()))


def freeze(out, local=None, offline=False, public=False):
    if offline and public:
        raise ValueError("offline mode does not allow network requests")
    sources, datasets, all_ids = {}, {}, set()
    for key, (repo, split, _, n) in SOURCES.items():
        raw, meta = read_split(key, local, offline, public)
        if len(raw) != n:
            raise ValueError(f"{key}: expected {n} rows, found {len(raw)}")
        rows = [normalize(key, r) for r in raw]
        for row in rows:
            if row["qid"] in all_ids:
                raise ValueError(f"duplicate qid {row['qid']}")
            all_ids.add(row["qid"])
        rows.sort(key=lambda r: r["unique_id"])
        sources[key] = dict(meta, repo=repo, split=split, rows=n,
                            normalized_sha256=sha(dump(rows)))
        datasets[key] = rows

    seen, skipped = {}, []
    evaluation = []
    for key in ("aime24", "aime25", "hmmt25"):
        for row in datasets[key]:
            token = problem_hash(row)
            if token in seen:
                raise ValueError(f"evaluation overlap: {seen[token]} and {row['qid']}")
            seen[token] = row["qid"]
            evaluation.append(row)
    calibration = []
    for row in sorted(datasets["math500"], key=lambda r: sha(SEED + r["unique_id"])):
        token = problem_hash(row)
        if token in seen:
            skipped.append({"excluded": row["qid"], "kept": seen[token]})
            continue
        seen[token] = row["qid"]
        if len(calibration) < 50:
            calibration.append(row)
    if len(calibration) != 50:
        raise ValueError("fewer than 50 independent calibration problems")
    selected = calibration + evaluation
    body = "".join(dump(row) + "\n" for row in selected)
    manifest = {
        "seed": int(SEED), "sources": sources, "rows": len(selected),
        "selection": "MATH first 50 by sha256(UTF8('20261216'+unique_id)) after dedup",
        "dedup": "sha256 of NFC, whitespace collapsed, case sensitive; competition first",
        "excluded": skipped, "questions_sha256": sha(body),
        "items": [dict(qid=r["qid"], unique_id=r["unique_id"], dataset=r["dataset"],
                       role="calibration" if r["dataset"] == "math500" else "evaluation",
                       problem_sha256=problem_hash(r)) for r in selected],
    }
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = {"questions.jsonl": body.encode(), "manifest.json": (dump(manifest) + "\n").encode()}
    for name, data in files.items():
        path = out / name
        if path.exists() and path.read_bytes() != data:
            raise FileExistsError(f"refusing to change frozen {path}")
    for name, data in files.items():
        path = out / name
        if not path.exists():
            with path.open("xb") as f:
                f.write(data)
    return manifest


def last_box(final):
    """Return the last balanced boxed expression, ignoring escaped braces."""
    start = None
    depth = 0
    result = None
    for match in re.finditer(r"\\boxed\s*\{|\\[\\{}]|[{}]", final):
        token = match.group()
        if token.startswith(r"\boxed"):
            if start is None:
                start = match.end()
            depth += 1
        elif start is not None:
            if token == "{":
                depth += 1
            elif token == "}":
                depth -= 1
                if not depth:
                    result = final[start:match.start()].strip()
                    start = None
    return result


def grade(text, answer, dataset, truncated=False):
    """Grade only the final response, with no execution of untrusted strings."""
    if dataset not in SOURCES:
        raise ValueError(f"unknown dataset {dataset}")
    if truncated:
        return 0, "truncated"
    _, boundary, final = text.rpartition("</think>")
    if not boundary or "<think>" in final:
        return 0, "missing_boundary"
    got = last_box(final)
    if got is None:
        return 0, "invalid_format" if r"\boxed" in final else "missing_answer"
    if not got:
        return 0, "missing_answer"
    if dataset.startswith("aime"):
        expected = aime_integer(answer)
        if expected is None:
            raise ValueError("invalid AIME answer key")
        value = aime_integer(got)
        if value is None:
            return 0, "invalid_format"
        return (1, "correct") if value == expected else (0, "incorrect")
    # HMMT includes symbolic expressions and unordered lists. Never report a
    # string mismatch as a definitive math error, or use Python eval/sympify.
    if got == str(answer).strip():
        return 1, "exact_match"
    return 0, "needs_review"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--local", type=Path, help="directory with four complete raw JSONL files")
    group.add_argument("--public", action="store_true", help="use the HF public rows API")
    parser.add_argument("--offline", action="store_true", help="no network access")
    result = freeze(**vars(parser.parse_args()))
    print(result["rows"], "questions", result["questions_sha256"])
