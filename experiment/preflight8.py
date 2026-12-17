"""Qwen3-8B preflight. No CUDA context is opened in the caller."""
import csv
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
from importlib import metadata
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
REPO = "Qwen/Qwen3-8B"
GIB = 1 << 30
SCHEDULERS = ("SLURM_JOB_ID", "SLURM_JOBID", "PBS_JOBID", "LSB_JOBID", "JOB_ID")

# CUDA ordinals need not match nvidia-smi indices. Ask the CUDA driver to apply
# the existing visibility mask and host/device ordering in a short-lived child.
UUID_CODE = """
import ctypes as c, json, uuid
cuda = c.CDLL('libcuda.so.1')
def checked(result):
    if result != 0:
        raise RuntimeError('CUDA driver error %s in device inventory' % result)
checked(cuda.cuInit(0))
n = c.c_int()
checked(cuda.cuDeviceGetCount(c.byref(n)))
out = []
uid = getattr(cuda, 'cuDeviceGetUuid_v2', cuda.cuDeviceGetUuid)
for i in range(n.value):
    device, raw = c.c_int(), c.create_string_buffer(16)
    checked(cuda.cuDeviceGet(c.byref(device), i))
    checked(uid(raw, device))
    out.append('GPU-' + str(uuid.UUID(bytes=raw.raw)))
print(json.dumps(out))
"""


def _run(*cmd):
    return subprocess.check_output(list(cmd), text=True, timeout=45)


def _visible():
    return json.loads(_run(sys.executable, "-c", UUID_CODE))


def _inventory():
    visible = _visible()
    fields = "uuid,index,name,memory.total,memory.used,utilization.gpu,compute_mode,mig.mode.current"
    fmt = "--format=csv,noheader,nounits"
    info = _run("nvidia-smi", "--query-gpu=" + fields, fmt)
    procs = _run("nvidia-smi", "--query-compute-apps=gpu_uuid,pid", fmt)
    busy = set()
    for row in csv.reader(procs.splitlines(), skipinitialspace=True):
        if row:
            if len(row) != 2 or not row[0].startswith("GPU-"):
                raise RuntimeError("cannot establish compute-process ownership")
            busy.add(row[0])
    candidates = []
    for row in csv.reader(info.splitlines(), skipinitialspace=True):
        uuid, index, name, total, used, util, mode, mig = (col.strip() for col in row)
        family = re.search(r"\b(H200|A5000|3090)\b", name, flags=re.I)
        if uuid not in visible or uuid in busy or not family:
            continue
        if mode.lower() not in ("default", "exclusive_process") or mig.lower() not in (
                "disabled", "[n/a]", "n/a", "[not supported]"):
            continue
        if not all(v.isdigit() for v in (total, used, util)):
            continue
        if int(used) > 512 or int(util) > 1 or int(total) - int(used) < 22528:
            continue
        candidates.append(dict(uuid=uuid, index=int(index), ordinal=visible.index(uuid), name=name,
                               total_mib=int(total), used_mib=int(used), utilization=int(util)))
    return candidates


def select_gpu():
    """Restrict the environment to one idle GPU for all subsequent subprocesses."""
    if not sys.platform.startswith("linux"):
        raise RuntimeError("GPU preflight is only available on the remote Linux host")
    job = next((k for k in SCHEDULERS if os.environ.get(k)), None)
    mask = os.environ.get("CUDA_VISIBLE_DEVICES")
    if job and mask is None:
        raise RuntimeError("scheduler job has no explicit CUDA_VISIBLE_DEVICES allocation")
    if not job and os.environ.get("ENTROPY_DIRECT") != "1":
        raise RuntimeError("use an allocated job or set ENTROPY_DIRECT=1 on a directly allocated host")
    if mask is not None and (mask.strip().lower() in ("", "-1", "none", "void")
                             or "MIG-" in mask.upper()):
        raise RuntimeError("empty, disabled or MIG visibility mask")
    if mask is None:
        os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    devices = _inventory()
    if not devices:
        raise RuntimeError("no idle, visible full H200/A5000/3090 available")
    gpu = min(devices, key=lambda d: (-d["total_mib"], d["used_mib"], d["index"]))
    # vLLM 0.11.x parses the visibility list as integers. Preserve any scheduler
    # ordinals and finally verify the narrowed mask against the original UUID.
    if mask is None:
        token = str(gpu["ordinal"])
    else:
        token = mask.split(",")[gpu["ordinal"]].strip()
        if token.startswith("GPU-"):
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            token = str(gpu["index"])
        if not token.isdigit():
            raise RuntimeError("unsupported device mask")
    os.environ["CUDA_VISIBLE_DEVICES"] = token
    if _visible() != [gpu["uuid"]]:
        raise RuntimeError("cannot safely map selected GPU UUID to a single CUDA ordinal")
    gpu["cuda_visible_devices"] = token
    print(json.dumps(dict(host=socket.gethostname(), scheduler=job or "direct",
                          job=os.environ.get(job) if job else None, gpu=gpu)), flush=True)
    return gpu["uuid"]


def _read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def _validate(root):
    """Check config, tokenizer, shard enumeration, tensor layouts and file sizes."""
    from model8 import _ARCH
    root = Path(root).expanduser().resolve(strict=True)
    config = _read_json(root / "config.json")
    if (any(config.get(k) != v for k, v in dict(_ARCH, intermediate_size=12288,
                                                  head_dim=128, tie_word_embeddings=False).items()) or
            config.get("max_position_embeddings", 0) < 32768 or config.get("quantization_config")):
        raise ValueError(f"{root} does not contain the dense, unquantized Qwen3-8B")
    for tok in ("tokenizer.json", "tokenizer_config.json"):
        if not (root / tok).stat().st_size:
            raise ValueError(f"empty {tok} in {root}")
    index = root / "model.safetensors.index.json"
    mapping = _read_json(index)["weight_map"] if index.exists() else None
    shards = sorted(set(mapping.values())) if mapping else ["model.safetensors"]
    found = {}
    for name in shards:
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError("invalid shard name")
        shard = root / name
        with shard.open("rb") as f:
            n = int.from_bytes(f.read(8), "little")
            if not 2 <= n <= 100_000_000:
                raise ValueError(f"invalid safetensors header in {shard}")
            header = json.loads(f.read(n))
        header.pop("__metadata__", None)
        cursor = 0
        for key, field in sorted(header.items(), key=lambda x: x[1]["data_offsets"][0]):
            start, end = field["data_offsets"]
            shape = field["shape"]
            numel = 1
            for dim in shape:
                numel *= dim
            if (key in found or field["dtype"] != "BF16" or start != cursor
                    or end - start != 2 * numel):
                raise ValueError(f"invalid BF16 tensor {key} in {shard}")
            found[key] = (name, shape)
            cursor = end
        if not cursor or shard.stat().st_size != 8 + n + cursor:
            raise ValueError(f"truncated or invalid shard {shard}")
    if mapping is not None and {k: v[0] for k, v in found.items()} != mapping:
        raise ValueError("weights do not match the safetensors index")
    if {k: v[1] for k, v in found.items()} != _shapes():
        raise ValueError("unexpected Qwen3-8B parameter names or shapes")
    return str(root)


def _shapes():
    expected = {"model.embed_tokens.weight": [151936, 4096], "lm_head.weight": [151936, 4096],
                "model.norm.weight": [4096]}
    layers = {"self_attn.q_proj": [4096, 4096], "self_attn.k_proj": [1024, 4096],
              "self_attn.v_proj": [1024, 4096], "self_attn.o_proj": [4096, 4096],
              "self_attn.q_norm": [128], "self_attn.k_norm": [128],
              "mlp.gate_proj": [12288, 4096], "mlp.up_proj": [12288, 4096],
              "mlp.down_proj": [4096, 12288], "input_layernorm": [4096],
              "post_attention_layernorm": [4096]}
    for i in range(36):
        expected.update({f"model.layers.{i}.{key}.weight": shape for key, shape in layers.items()})
    return expected


def _local_paths():
    home = Path.home()
    yield PROJECT / "models" / "Qwen3-8B"
    for base in (home / "models", home / "model", home / "checkpoints", PROJECT.parent / "models",
                 Path("/data/models"),
                 Path("/models"), Path("/mnt/models"), Path("/mnt/data/models"),
                 home / ".cache/modelscope/hub/models", home / ".cache/modelscope/hub"):
        for sub in ("Qwen3-8B", REPO, "qwen3-8b", "Qwen3/Qwen3-8B"):
            yield base / sub
    hf_home = Path(os.environ.get("HF_HOME", Path(os.environ.get("XDG_CACHE_HOME", home / ".cache")) / "huggingface"))
    caches = [hf_home / "hub"]
    for key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        if os.environ.get(key):
            caches.insert(0, Path(os.environ[key]))
    for cache in caches:
        repo = cache / "models--Qwen--Qwen3-8B"
        ref = repo / "refs/main"
        if ref.is_file():
            rev = ref.read_text().strip()
            if re.fullmatch("[a-f0-9]{40}", rev):
                yield repo / "snapshots" / rev
        yield from sorted((repo / "snapshots").glob("*"))


def resolve_model(path=None):
    """Use an explicit directory, a complete cache, or a public anonymous download."""
    explicit = path or os.environ.get("QWEN8B_MODEL")
    if explicit:
        return _validate(Path(explicit))
    for candidate in dict.fromkeys(_local_paths()):
        if (candidate / "config.json").is_file():
            try:
                return _validate(candidate)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                print(f"Skipping incomplete checkpoint {candidate}: {exc}", flush=True)
    if any(os.environ.get(k, "").lower() in ("1", "yes", "true", "on")
           for k in ("HF_HUB_OFFLINE", "QWEN8B_OFFLINE")):
        raise FileNotFoundError("no complete Qwen3-8B cache and download disabled")
    if shutil.disk_usage(PROJECT).free < 26 * GIB:
        raise RuntimeError("need 26 GiB free for the 8B checkpoint and experiment outputs")
    from huggingface_hub import HfApi, snapshot_download
    rev = HfApi().model_info(REPO, token=False).sha
    if not rev or not re.fullmatch("[0-9a-f]{40}", rev):
        raise RuntimeError("cannot pin a public Qwen3-8B revision")
    target = PROJECT / "models" / "Qwen3-8B"
    if target.exists() and any(target.iterdir()) and not (target / ".qwen_revision").is_file():
        raise RuntimeError(f"preserving existing incomplete checkpoint at {target}")
    target.mkdir(parents=True, exist_ok=True)
    marker = target / ".qwen_revision"
    if marker.is_file():
        rev = marker.read_text().strip()
        if not re.fullmatch("[0-9a-f]{40}", rev):
            raise RuntimeError("invalid locally pinned revision")
    else:
        marker.write_text(rev + "\n", encoding="ascii")
    print(f"Downloading {REPO}@{rev} to {target}", flush=True)
    snapshot_download(repo_id=REPO, revision=rev, local_dir=str(target), token=False,
                      allow_patterns=["*.safetensors", "*.json", "*.jinja", "merges.txt", "LICENSE*"],
                      max_workers=4)
    return _validate(target)


def prepare(path=None):
    """Run once before starting model workers. Return a verified local model path."""
    versions = {"python": platform.python_version()}
    for package in ("numpy", "torch", "transformers", "huggingface_hub", "vllm", "safetensors"):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    free = shutil.disk_usage(PROJECT).free
    print(json.dumps(dict(project=str(PROJECT), free_gib=round(free / GIB, 2),
                          versions=versions)), flush=True)
    if free < 8 * GIB:
        raise RuntimeError("need free disk space for trajectories and replay arrays")
    if any(not versions[k] for k in ("numpy", "torch", "transformers", "safetensors")):
        raise RuntimeError("missing required GPU inference packages; see version inventory")
    gpu = select_gpu()
    model = resolve_model(path)
    # Loading a cache or downloading can take minutes. Recheck before use.
    if not any(d["uuid"] == gpu for d in _inventory()):
        raise RuntimeError("selected GPU is no longer available")
    print(json.dumps(dict(model=model, gpu=gpu)), flush=True)
    return model


if __name__ == "__main__":
    prepare(sys.argv[1] if len(sys.argv) > 1 else None)
